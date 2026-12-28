"""Persistent expectations for the integrated learner.

All live data is in the checkpoint. No access to Books, the lesson bank,
transcripts or a clock. The motor policy still samples all legal actions.
"""
import hashlib
import math

import torch
import torch.nn.functional as F
from mind import ACTIONS, EDITS

# Index the passing byte stream into a fixed sparse associative layer. The
# features have no lexicon, labels or predefined relationship to any action.
BINS=16384
BASIS=2166136261
def fold(h,b):
    return ((h ^ b)*16777619)&0xffffffff

def sense(stream,byte):
    if 65<=byte<=90:byte+=32
    if 97<=byte<=122 or byte>=128 or 48<=byte<=57:
        stream['word']=fold(stream.get('word',BASIS),byte)
    elif 'word' in stream:
        key=stream.pop('word')
        stream['seen'][key%BINS]=True
        if 'previous' in stream:
            stream['seen'][fold(stream['previous'],key)%BINS]=True
        stream['previous']=key

def cue_hash(cue):
    return hashlib.sha256(b''.join(cue[k].detach().cpu().numpy().tobytes()
                                    for k in ('anchor','mix'))).hexdigest()

def index(state):
    return state.get('point') if state else None

class Purpose:
    def __init__(self,life):
        self.life=life
        self.l=life.l
        self.log=life.log
        # No addition to a legacy snapshot before the launcher's parent check.
        self.s=life.s.get('purpose')
        self.active={}
        self.recorded={}
        self.route=None

    def start(self):
        if self.s is None:
            z=self.l.net.table.new_zeros
            self.s=dict(links=z(len(EDITS),BINS),bids=0,answered=0,marks=0,
                        speech={},lesson_count={},open=None,goal=None)
            self.life.s['purpose']=self.s
        self.log('intent_start',**self.status())

    def status(self):
        s=self.s
        goal=s.get('goal') or {}
        return dict(pending=index(s['open']),seeking=goal.get('phase'),
                    result=goal.get('checked'),evidence=goal.get('evidence'),
                    bids=s['bids'],answered=s['answered'],groundings=s['marks'],
                    speech_lessons=dict(s['lesson_count']))

    def point(self,step):
        cue=self.s['open']
        if index(cue)==step:return cue
        return self.active.get(step)

    def release(self):
        self.active.clear()
        self.recorded.clear()

    def displace(self,why):
        s=self.s
        if s['open'] is not None:
            self.log('displaced',point=index(s['open']),reason=why)
            s['open']=None

    def offer(self):
        # An offer is permission to explore. It supplies no instruction
        # about what the resulting page should contain.
        self.displace('new offer')
        s=self.s
        if s['goal']:
            self.log('goal_end',reason='new offer',prior=s['goal']['phase'])
        s['goal']=dict(phase='offered',issued=self.l.steps)
        if 'latest' in s:
            prior=s.pop('latest')
            if not any(x[0]=='outside' for x in self.life.inbox):
                self.bind(prior)
        self.log('expect',effect='file',issued=self.l.steps)

    def withdraw(self):
        self.displace('withdrawn')
        self.s['goal']=None
        self.s.pop('latest',None)
        self.log('goal_end',reason='withdrawn')

    def associations(self,ids):
        """Read global counts and just the revisions evoked by this signal.

        links remains the complete sum so the flat comparison has exactly
        the same learning history. Each local change is accounted for once.
        """
        bank=self.s['links'][:,ids]
        scopes=self.s.get('scopes',[])
        if not scopes or self.life.cfg.flat_credit:return bank,[]
        pos={n:i for i,n in enumerate(ids.tolist())}
        active=[]
        omitted={}
        for k,scope in enumerate(scopes):
            if all(i in pos for i in scope['keys']):
                active.append(k)
                continue
            for n in pos.keys() & scope['weights'].keys():
                row=omitted.setdefault(pos[n],[0.]*len(EDITS))
                for j,v in enumerate(scope['weights'][n]):row[j]+=v
        if omitted:
            bank[:,list(omitted)]-=bank.new_tensor(list(omitted.values())).T
        return bank,active

    def localize(self,g,ids,j,value):
        """Bind corrections at a verified change of operation on the same input.

        A key must occur in both requests and have supported the rejected
        operation AND opposed the successful one before correction. Neither
        common wording nor an input digest alone can retrieve a correction.
        """
        s=self.s
        bank,active=self.associations(ids)
        features=ids.tolist()
        def add(scope,features,op,amount):
            for n in features:
                row=scope['weights'].setdefault(n,[0.]*len(EDITS))
                row[op]+=amount
                if not any(row):del scope['weights'][n]
        pending=s.pop('rejected_edit',None)
        if active:
            # The most specific active conjunction owns the new mark.
            k=max(active,key=lambda n:len(s['scopes'][n]['keys']))
            add(s['scopes'][k],features,j,value)
            return k
        if value<0 and g.get('input_sha'):
            s['rejected_edit']=dict(digest=g['input_sha'],op=j,amount=value,features=features,
                                    before=bank.detach().clone(),step=g['checked'])
        elif (value>0 and pending and pending['op']!=j and
              pending['digest']==g.get('input_sha')):
            prior=pending['before']
            mask=(prior[pending['op']]>0)&(prior[j]<0)
            common=set(features)
            keys=[pending['features'][i] for i in mask.nonzero().flatten().tolist()
                  if pending['features'][i] in common]
            if keys:
                scope=dict(keys=keys,weights={})
                add(scope,pending['features'],pending['op'],pending['amount'])
                add(scope,features,j,value)
                scopes=s.setdefault('scopes',[])
                k=len(scopes)
                scopes.append(scope)
                self.log('revision',scope=k,keys=keys,rejected=pending['step'],accepted=g['checked'])
                return k
        return None

    @torch.no_grad()
    def bind(self,signal):
        s=self.s
        g=s['goal']
        ids=signal['features']
        # A shared cue is weak evidence. Equal support for the two leading
        # effects leaves the alternative unresolved.
        bank,active=self.associations(ids)
        scores=(bank/(1.+bank.abs().sum(0))).sum(1)
        best=scores.topk(2).values
        gap=float(best[0]-best[1])
        if not g.get('signal') or gap>0 or not g.get('margin'):
            g.update(signal=signal,evidence=signal['step'],scores=scores,margin=gap)
        self.log('evidence',issued=g['issued'],end=signal['step'],reply_to=signal['reply_to'],
                 features=len(ids),scores=scores.tolist(),margin=gap,retained=g['evidence'],scopes=active)

    def intent(self,source,returning):
        # Publication creates an address for feedback. It cannot erase
        # the purpose of an ongoing draft or decide who should speak next.
        self.route_gain=None
        # Keep sources distinct only for the opening decision. The actual
        # recurrent update below always receives the original full sum.
        self.returning=returning
        self.cue_read=None
        if source not in ('quiet','pen'):return returning
        g=self.s['goal']
        vec=None
        gain=1.
        if g and g['phase'] in ('offered','opened','staged') and g.get('signal'):
            vec=g['signal']['z']
        elif 'latest' in self.s:
            vec=self.s['latest']['z']
        elif g and g['phase']=='checked' and g.get('signal'):
            vec=g['signal']['z']
        elif self.s['open']:
            vec=self.s['open']['anchor']
        if vec is None:return returning
        if hasattr(self.l,'lexical') and not self.life.s['draft']:
            # Keep an active physical goal at full strength until checked.
            if not g or g['phase'] not in ('offered','opened','staged'):
                gain=self.l.lexical.gain()
        self.route_gain=gain
        read=(.35*gain)*vec.to(self.l.device)
        self.cue_read=read
        return read if returning is None else returning+read

    @torch.no_grad()
    def opening(self,p):
        """A speech-only view of this pulse. Do not modify the C/H input."""
        thought,cue,resume=self.life.cfg.speech_gains
        frame=p['ready_frame']
        def strength(v):
            if v is None:return torch.zeros_like(frame[:,-1:])
            return v.detach().norm(dim=1,keepdim=True)/math.sqrt(self.l.net.d)
        q=strength(self.cue_read)
        r=strength(self.returning)
        x=torch.cat((frame[:,:-1]*thought,q*cue+r*resume),dim=1)
        head=self.l.net.thought
        z=F.linear(x,head.ready,head.rest)
        p['opening']=x
        p['readiness']=z
        # The original joint RMS is independently computed in Thought.
        self.timing=dict(zip(('joint','cue','resume','speech','logit'),
            torch.cat((frame[:,-1:],q,r,x[:,-1:],z),1)[0].tolist(),strict=True))

    def timing_credit(self,step,choice):
        """Teach timing at the decision to begin, without scoring wording."""
        if self.life.cfg.preview or self.life.cfg.speech_gains is None:
            raise ValueError('Timing credit requires a learning visit with speech gains')
        cue=self.point(step)
        if not cue or 'opening' not in cue or cue.get('timed'):
            raise ValueError('Choose an available, unmarked publication from this branch')
        head=self.l.net.thought
        # Recompute only the trainable readout on the detached state from
        # before the first token. No gradient through old recurrent graphs.
        z=F.linear(cue['opening'].to(self.l.device),head.ready,head.rest)
        # A private expression is timely to form. Only a public one is
        # timely to share. Train on two detached, time-specific frames.
        target=choice!='wait'
        if 'release_frame' in cue and 'verbal_frame' in cue:
            gates=self.l.net.expression_control
            self.l.add('verbalize',gates.verbalize.lesson(cue['verbal_frame'],target))
            self.l.add('share',gates.share.lesson(cue['release_frame'],choice=='speak'))
        elif choice=='private':raise ValueError('Use a publication from the two-gate learner')
        self.l.add('express',F.softplus(-z if target else z).mean())
        cue['timed']=True
        self.log('timing_credit',point=step,start=cue['start'],choice=choice,
                 before=float(z.detach().sigmoid()[0,0]))
        return f'Timing credit queued for {step} · {choice}'

    def before(self,source,byte,first,reply_to):
        if source!='outside':return
        s=self.s
        if first:
            s['arriving']=dict(seen={},reply_to=reply_to,first=self.l.steps+1)
        # Forking mid-message must not treat the tail as a complete observation.
        if 'arriving' in s:sense(s['arriving'],byte)

    @torch.no_grad()
    def received(self,source,byte):
        if source!='outside' or byte!=10 or 'arriving' not in self.s:return
        s=self.s
        stream=s.pop('arriving')
        signal=dict(step=self.l.steps,reply_to=stream['reply_to'],z=self.l.state[2].detach().clone(),
                    features=torch.tensor(sorted(stream['seen']),dtype=torch.long,device=self.l.device))
        g=s['goal']
        open_bid=s['open']
        addressed=stream['reply_to']
        matches=bool(open_bid and (addressed is None or addressed==open_bid['point']))
        same_job=addressed is None or matches or (g and (addressed>g['issued'] or stream['first']<=g['issued']+1))
        pending=bool(g and g['phase'] in ('offered','opened') and same_job)
        prev=g.get('margin',0.) if pending else 0.
        # The speaker has already resolved this line against an observed
        # action. Do not also use it to replace an edit or seed the next one.
        focus=self.l.gravity.s.get('attention') or {}
        if (focus.get('start')==stream['first'] and focus.get('axis')=='@deed'
            and focus.get('point') is not None):
            self.log('action_inquiry',point=focus['point'],first=stream['first'],
                     retained=g.get('evidence') if pending else None)
        elif pending:self.bind(signal)
        elif addressed is None or matches or not open_bid:s['latest']=signal
        if matches:
            s['answered']+=1
            s['open']=None
            # An explicitly linked reply that reduced uncertainty can teach
            # how to ask in that state. Mere arrival gives no correctness mark.
            gain=g.get('margin',0.)-prev if pending else 0.
            self.log('heard',point=open_bid['point'],first=stream['first'],addressed=addressed,
                     evidence_gain=gain,still_pending=g['phase'] if pending else None)
            if addressed and gain>0 and open_bid.get('role')=='inquire':
                self.reinforce(open_bid,'information',1.)
        else:
            self.log('heard',point=None,first=stream['first'],addressed=addressed,evidence_gain=0.)

    def role(self):
        g=self.s['goal']
        if g and g['phase']=='opened':return 'inquire'
        if g and g['phase']=='checked' and not g.get('reported') and 'latest' not in self.s:
            return 'report'
        return 'exchange'

    @torch.no_grad()
    def adjust(self,p,legal,temperature):
        """Allocate motor probability to waiting, speaking or acting.

        Repeated speech competes with the value of hearing back. Waiting
        never disables speech, advancement, sensory processing or revision.
        """
        self.route=None
        s=self.s
        g=s['goal']
        pen=ACTIONS.index('compose')
        stage=ACTIONS.index('stage')
        if pen not in legal:return
        if self.life.s['draft']:
            role=s.get('voicing',{}).get('role')
        else:role=self.role()
        if 'say' in p and role in s['speech']:
            # Each current byte distribution is still generated by the network.
            boost=F.linear(F.normalize(self.l.state[1].detach()),s['speech'][role])
            p['say']=p['say']+boost
        if self.life.s['draft'] and stage not in legal:return
        logits=p['motor'].detach().clone()/temperature
        old=logits[0,legal].softmax(0)
        def transfer(a,b,cost):
            if cost<=0:return
            src=logits[0,a].clone()
            logits[0,a]-=cost
            logits[0,b]=torch.logaddexp(logits[0,b],src+math.log(-math.expm1(-cost)))
        if g and stage in legal:
            # Expected loss from guessing between two indistinguishable
            # effects. Evidence trades the chance of inquiry for commitment.
            risk=math.exp(-g.get('margin',0.)*2)
            transfer(stage,pen,risk*self.life.cfg.expect_cost)
        if 'readiness' in p and not self.life.s['draft']:
            if self.life.cfg.speech_gains is not None:self.opening(p)
            # A soft learned decision on every free pulse. No check of a
            # pending answer. Unused speech mass goes to waiting as before.
            transfer(pen,ACTIONS.index('wait'),float(F.softplus(-p['readiness'][0,0])))
        elif s['open'] and not self.life.s['draft']:
            now=torch.tensor(self.current,device=self.l.device)
            change=float((now-s['open']['senses']).abs().mean())
            value=self.life.cfg.expect_cost/(1.+change)
            transfer(pen,ACTIONS.index('wait'),value)
        p['motor']=logits*temperature
        new=logits[0,legal].softmax(0)
        self.route=dict(role=role,pending=index(s['open']),raw_compose=float(old[legal.index(pen)]),
                        compose=float(new[legal.index(pen)]))
        if 'opening' in p:self.route['timing']=self.timing
        if stage in legal:
            self.route.update(raw_stage=float(old[legal.index(stage)]),stage=float(new[legal.index(stage)]))

    def choose_edit(self,p):
        g=self.s['goal']
        before=p['edit'].detach()
        scores=g.get('scores') if g else None
        after=before if scores is None else before+self.life.cfg.expect_cost*scores
        self.log('choice',raw=before[0].tolist(),guided_logits=after[0].tolist(),
                 evidence=g.get('evidence') if g else None)
        return after

    @torch.no_grad()
    def write(self,p,byte):
        # Delayed eligibility for a whole utterance. Accumulate the local
        # next-byte gradient. The graph also needs aligned samples until credit.
        s=self.s
        if 'voicing' not in s:
            s['voicing']=dict(role=self.role(),start=self.l.steps)
            if 'opening' in p:s['voicing']['opening']=p['opening'].cpu().clone()
        if 'credit' not in s['voicing']:
            s['voicing']['credit']=torch.zeros_like(self.l.net.table)
        if self.l.language is not None:
            from language_graph import context
            v=s['voicing']
            v.setdefault('frames',[]).append(context(self.l.state,p)[0].cpu())
            v.setdefault('form_bytes',[]).append(byte)
        err=-p['say'].detach().softmax(-1)
        err[0,byte]+=1.
        s['voicing']['credit'].addr_(err[0],F.normalize(self.l.state[1].detach())[0])

    @torch.no_grad()
    def reinforce(self,cue,why,value):
        if 'credit' not in cue or cue.get('learned'):return
        s=self.s
        role=cue['role']
        grad=cue['credit'].to(self.l.device)
        # A shared utterance keeps its detached credit on the host until
        # marked. The learned projection must live beside the byte table.
        if role not in s['speech']:
            s['speech'][role]=torch.zeros_like(self.l.net.table)
        w=s['speech'][role]
        # Bound each competing byte's row by the norm of the native readout.
        count=s['lesson_count'].get(role,0)
        w.add_(grad,alpha=value/math.sqrt(1.+count))
        w.copy_(F.normalize(w,dim=1)*w.norm(dim=1,keepdim=True).clamp_max(self.l.net.table.detach().norm(dim=1,keepdim=True)))
        s['lesson_count'][role]=count+1
        if self.l.language is not None:
            self.l.language.feedback(cue,cue['point'],value)
            for field in ('frames','form_bytes','used_forms'):cue.pop(field,None)
        cue['learned']=True
        self.log('language_credit',point=cue['point'],role=role,why=why,value=value,norm=float(w.norm()))

    def publish(self,cue,guided):
        s=self.s
        credit=s.pop('voicing',{})
        if guided:
            self.reinforce(dict(credit,point=self.l.steps),'demonstration',1.)
            return
        self.displace('another initiative')
        joined=dict(cue,**credit,point=self.l.steps,senses=torch.tensor(self.current,device=self.l.device))
        s['open']=joined
        if self.life.points is not None:
            if 'credit' in joined:joined['credit']=joined['credit'].cpu()
            self.active[self.l.steps]=joined
        s['bids']+=1
        if s['goal'] and s['goal']['phase']=='checked':s['goal']['reported']=True
        event='publication_anchor' if self.l.thought_group is not None else 'expect'
        self.log(event,effect='address' if event=='publication_anchor' else 'response',role=joined.get('role'),point=self.l.steps,
                 digest=cue_hash(joined),issued=(s['goal'] or {}).get('issued'))

    def result(self,r):
        self.displace('file changed')
        g=self.s['goal']
        if g is None:return
        g['phase']=self.life.s['job']['phase']
        if r['action']=='stage':g['shown']=r['guided']
        if g['phase']=='checked':
            g.update(checked=self.l.steps,edit=r['edit'],input_sha=r['input_sha'])
            if self.life.points is not None:self.recorded[self.l.steps]=g
            if g.get('shown'):self.ground(g,1.,'demonstrated edit')
        self.log('consequence',issued=g['issued'],phase=g['phase'],guided=r['guided'],
                 evidence=g.get('evidence'),effect=r['action'])

    @torch.no_grad()
    def ground(self,g,value,reason):
        if g.get('credited'):raise ValueError('This result was already credited')
        if not g.get('signal') or not len(g['signal']['features']):return False
        ids=g['signal']['features']
        j=EDITS.index(g['edit'])
        w=self.s['links']
        scope=self.localize(g,ids,j,value)
        w[j,ids]+=value
        g['credited']=True
        self.s['marks']+=1
        self.log('ground',checked=g['checked'],evidence=g['evidence'],edit=g['edit'],
                 value=value,reason=reason,features=len(ids),norm=float(w.norm()),scope=scope)
        return True

    def mark(self,step,value):
        g=self.s['goal']
        if not g or g.get('checked')!=step:g=self.recorded.get(step)
        if g:
            if not self.ground(g,value,'operator'):
                raise ValueError('No complete writing was associated with this edit')
        else:
            cue=self.point(step)
            if not cue or 'credit' not in cue or cue.get('learned'):
                raise ValueError('Choose an unmarked publication or checked result')
            self.reinforce(cue,'operator',value)
        return f'Credit applied at {step}'
