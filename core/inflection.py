"""Pre-speech inflection on the grounded language graph.

The predictor sees only recurrent activity. Teacher annotations supervise it
after the observation, never select a mode during speech. Learned associations
modulate the existing choices. Nothing here invokes a motor action.
"""
import json
import math
import torch
from torch.nn import functional as F

from language_graph import WORDS
from referents import RootStudio
from pair_lesson import ReadingLearner

KINDS=('ask','tell','exclaim')
ENDS=b'.?!'

def frame(state):
    # Early sensory activity, integrated sensation and linguistic state.
    # Keep running sums only. No words, original samples, or lookup memory.
    return torch.cat((state[0][0],state[5],state[1]),1).detach()

@torch.no_grad()
def observe(acc,state,valid):
    x=frame(state)
    if 'sum' not in acc:
        acc.update(sum=torch.zeros_like(x),count=x.new_zeros(len(x),1))
    acc['sum'].add_(x*valid)
    acc['count'].add_(valid)

class Inflection:
    def __init__(self,g,width):
        self.g=g
        self.d=3*width
        if 'inflection' not in g.state:
            z=lambda *s:torch.zeros(*s,device=g.device)
            g.state['inflection']=dict(count=z(3),mean=z(self.d),scatter=z(self.d,self.d),
                cross=z(self.d,3),projection=z(self.d,3),onset=z(3,256),end=z(3,3),
                words={},encounter={},draft=None)
        self.s=g.state['inflection']
        if self.s['projection'].shape!=(self.d,3):raise ValueError('Incompatible inflection store')
        self.cache=None

    @torch.no_grad()
    def before(self,acc,state):
        # An observation can span many pulses. Retain its average while
        # waiting. A spontaneous expression can start in quiet as well.
        now=frame(state)
        if 'sum' not in acc:return now
        return (acc['sum']+now)/(acc['count']+1)

    def predict(self,x):
        s=self.s
        # Each regression target is one unit away from its competitors.
        # Recover soft support, including a neutral prediction at the mean.
        return (((x-s['mean'])@s['projection'])*math.log(1+len(KINDS)**2)).softmax(1)

    @torch.no_grad()
    def learn(self,x,labels,answers):
        # Online multivariate ridge regression with pooled, centered moments.
        # A page contributes only after its own pre-speech prediction is made.
        s=self.s
        y=F.one_hot(torch.tensor(labels,device=x.device),3).to(x.dtype)
        n=s['count'].sum()
        m=len(x)
        mu=x.mean(0)
        u=x-mu
        delta=mu-s['mean']
        dy=y.mean(0)-s['count']/n.clamp_min(1)
        mix=n*m/(n+m)
        s['scatter'].addmm_(u.T,u).add_(mix*torch.outer(delta,delta))
        s['cross'].addmm_(u.T,y).add_(mix*torch.outer(delta,dy))
        s['mean'].add_(delta*(m/(n+m)))
        s['count'].add_(y.sum(0))
        gram=s['scatter'].clone()
        gram.diagonal().add_((gram.trace()/(n+m)).clamp_min(1e-5))
        s['projection']=torch.linalg.solve(gram,s['cross'])
        # Learn associations from the actual examples. No predefined
        # letters, word sets or ending assigned to any dimension.
        for k,answer in zip(labels,answers,strict=True):
            s['onset'][k,answer[0]]+=1
            if answer[-1] in ENDS:s['end'][k,ENDS.index(answer[-1])]+=1
            for w in WORDS.findall(answer.decode()):
                i=self.g.ids.get(w.encode())
                if i in self.g.bound and i>=256:
                    if i not in s['words']:s['words'][i]=x.new_zeros(3)
                    s['words'][i][k]+=1
        self.cache=None

    def color(self,logits,signal,start,temperature):
        # Preserve the network's total probability of ending the sentence.
        # Within this group use the learned mixtures, with one observation
        # of the unconditioned voice as a prior per class. Always reversible.
        s=self.s
        raw=logits/temperature
        idx=list(ENDS)
        signs=raw[:,idx]
        counts=s['end']
        total=counts.sum(1,keepdim=True)
        base=signs.softmax(1)
        mixed=signal@(counts/(total+1))+(signal@(1/(total+1)))*base
        # Uncertain direction must not turn a neutral utterance into a
        # uniformly random choice of signs. Zero effect at equal support.
        confidence=(1.5*signal.max(1,keepdim=True).values-.5).clamp(0,1)
        mixed=base.lerp(mixed,confidence)
        changed=raw.clone()
        changed[:,idx]=signs.logsumexp(1,keepdim=True)+mixed.clamp_min(1e-30).log()
        if start:
            # Evidence for opening sounds relative to the pooled sound.
            counts=s['onset']+1
            association=counts/counts.sum(0,keepdim=True)
            changed=changed+(3*(signal@association)).log()
        return changed*temperature

    def tilt(self,bank,signal):
        # Only grounded whole nodes have votes. Other candidates stay
        # available with neutral odds, including every byte and fragment.
        if self.cache is None or self.cache[0] is not bank:
            zero=signal.new_zeros(3)
            counts=torch.stack([self.s['words'].get(i,zero) for i in bank['ids']],1)+1
            self.cache=bank,counts/counts.sum(0,keepdim=True)
        return (3*(signal@self.cache[1])).log()

    def practice(self,learner,page,j,state,out,b):
        if j<0:
            observe(page.setdefault('sense_path',{}),state,(b>=0)[:,None])
            return
        if j==0:
            x=self.before(page.pop('sense_path',{}),state)
            page['tone']=self.predict(x)
            if 'inflection_targets' in page:
                page['experience']=x
                learner.record('inflection_prediction',predicted=page['tone'].tolist(),
                               target=page['inflection_targets'],support=self.s['count'].tolist())
        out['tone']=page['tone']
        out['say']=self.color(out['say'],out['tone'],j==0,learner.cfg.temperature)

    @torch.no_grad()
    def complete(self,learner,page):
        if 'inflection_targets' in page:
            self.learn(page['experience'],page['inflection_targets'],page['replies'])
            learner.record('inflection_update',whole_targets=page.get('whole_targets',0),support=self.s['count'].tolist(),
                           end=self.s['end'].tolist(),grounded=len(self.s['words']))

class InflectedLearner(ReadingLearner):
    def advance(self,*args,**kwargs):
        out=super().advance(*args,**kwargs)
        for q in self.lesson or ():
            if 'tone_target' in q and q.get('step')==self.steps:
                # The ordinary grounding observer just witnessed this event.
                # Use only the live H/C frame, before private spelling starts.
                q['tone_frame']=frame(self.state)
        return out

    def bind_names(self):
        super().bind_names()
        if 'tone_target' not in self.lesson[0]:return
        ch=self.expression.inflection
        x=torch.cat([q['tone_frame'] for q in self.lesson])
        targets=[q['tone_target'] for q in self.lesson]
        self.record('inflection_ground',points=[q['step'] for q in self.lesson],
                    predicted=ch.predict(x).tolist(),target=targets)
        ch.learn(x,targets,[q['text'] for q in self.lesson])

class InflectedStudio(RootStudio):
    def connect(self):
        super().connect()
        self.channel=Inflection(self.graph,self.l.net.d)
        self.l.expression.inflection=self.channel
        print('Inflection ·',KINDS,'· practice counts',self.channel.s['count'].tolist())

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        if cmd==':help':
            return super().control(line)+'\n:tone [["observation","ask|tell|exclaim","reply"], ...]  Private practice. Labels are training targets only.\n:tone-ground EVENT KIND TEXT | EVENT KIND TEXT   Teach from two actual contacts.'
        if cmd==':tone-ground':
            if self.cfg.preview:raise ValueError('Tone lessons require a learning session')
            parts=[a.split(None,2) for a in arg.split('|')]
            if len(parts)!=2 or not all(len(p)==3 and p[1] in KINDS for p in parts):
                raise ValueError('Give two sensory events with inflections and example lines')
            result=super().control(':ground '+' | '.join(f'{e} name {a}' for e,_,a in parts))
            for q,(_,k,_) in zip(self.l.lesson,parts,strict=True):q['tone_target']=KINDS.index(k)
            return result
        if cmd==':tone':
            if self.cfg.preview:raise ValueError('Tone lessons require a learning session')
            rows=json.loads(arg)
            if not isinstance(rows,list) or not rows or not all(isinstance(r,list) and
                    len(r)==3 and r[1] in KINDS for r in rows):
                raise ValueError('Give observation, inflection and reply per example')
            result=super().control(':pairs '+json.dumps([[a,c] for a,_,c in rows]))
            self.l.pairs['inflection_targets']=[KINDS.index(k) for _,k,_ in rows]
            return result
        result=super().control(line)
        if cmd in (':clear',':guide',':show'):self.channel.s['draft']=None
        return result

    def motor(self,p,receiving):
        ch=self.channel
        s=ch.s
        src,_,first=self.incoming[:3]
        if src in ('outside','offer','file','preview'):
            if first:s['encounter']={}
            observe(s['encounter'],self.l.state,1.)
        free=not receiving and self.s['teaching'] is None and not self.s['guide']
        start=not self.s['draft']
        if free and 'say' in p:
            with torch.no_grad():
                tone=s['draft']
                if tone is None:tone=ch.predict(ch.before(s['encounter'],self.l.state))
                before=p['say']
                colored=ch.color(before,tone,start,self.cfg.temperature)
                # No training on a sampled public utterance. Retain the
                # native gradient path for other live teaching objectives.
                shift=colored-before
                p['tone']=tone
            p['say']=before+shift
        decision=super().motor(p,receiving)
        if free and decision['action']=='compose':
            if start:
                s['draft']=tone
                decision['inflection_start']=dict(mix=tone[0].tolist(),
                    observations=int(s['encounter']['count'][0,0]) if s['encounter'] else 0)
                s['encounter']={}
            b=decision['byte']
            if start or b in ENDS:
                decision['inflection_shift']=float(shift[0,b])
            if b in ENDS:
                idx=list(ENDS)
                decision['ending']=dict(before=((p['say']-shift)[0,idx]/self.cfg.temperature).softmax(0).detach().tolist(),
                    after=(p['say'][0,idx]/self.cfg.temperature).softmax(0).detach().tolist())
        if not self.s['draft']:s['draft']=None
        return decision
