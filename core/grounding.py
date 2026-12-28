"""Paired names for actual events, with optional private/public motor practice.

No inference-time vocabulary, added action, or change to sampling. Two private
spellings from each state separate what the names contribute from what was
already there. Only the matching example is a spelling or motor target.
"""
import hashlib
import torch
from torch.nn import functional as F
from learn import Learner, detached
from mind import ACTIONS
from workbench import Studio

KEY_EVENTS=('press','same-key','changed-key','back-key','match','mismatch','move','wrap')
RELATIONS=KEY_EVENTS+('spoken','written','same-line','changed-line','back-line',
                      'longer','shorter')
EVENTS=('outside','file','offer','preview','draft','echo','quiet','checked',
        'warmer','cooler','busier','lighter')+RELATIONS
MODES=('name','private','share')
HELP="""
:ground EVENT MODE TEXT | EVENT MODE TEXT   Name the next two real events once
:ground cancel          Release a pending lesson. Earlier updates remain
Events: """+' '.join(EVENTS)+"""
Press is a completed key echo, spoken a written publication, written an outside line.
Compare consecutive keys or incoming lines during this lesson. Back means A B A.
Match compares the next outside line with a finished key, byte for byte.
Longer and shorter require measured quiet gaps across manual :pace changes.
Move and wrap use the position sensed after a one-switch advance.
Modes: name (no action target), private (set draft aside), share (publish).
Both examples stay in practice. Only the live learner can actually speak."""

class GroundedLearner(Learner):
    def __init__(self,cfg,saved,record):
        super().__init__(cfg,saved,record)
        self.lesson=saved.get('grounding')
        self.previous_sample=None
        self.alignment=None

    def export(self):
        snap=super().export()
        if self.lesson:snap['grounding']=self.lesson
        return snap

    def describe(self):
        if not self.lesson:return None
        return {q['event']:dict(at=q.get('step'),processed=q.get('pos',0),
                               complete='names' in q) for q in self.lesson}

    def needs_keys(self):
        return bool(self.lesson and any(q['event'] in KEY_EVENTS for q in self.lesson))

    def arm(self,text):
        if text=='cancel':
            if not self.lesson:raise ValueError('No pending lesson')
            self.record('release_lesson',pending=self.describe())
            self.lesson=None
            return 'Released the unfinished lesson'
        if self.lesson or self.study:
            raise ValueError('Finish the current practice first')
        pair=[]
        for clause in text.split('|'):
            parts=clause.split(None,2)
            if len(parts)!=3 or parts[0] not in EVENTS or parts[1] not in MODES:
                raise ValueError('Use :ground EVENT MODE TEXT | EVENT MODE TEXT. See :help')
            event,mode,words=parts
            pair.append(dict(event=event,mode=mode,text=words.strip().encode()))
        if len(pair)!=2 or pair[0]['event']==pair[1]['event'] or pair[0]['text']==pair[1]['text']:
            raise ValueError('Choose two different events and two different names')
        if any(q['event'] in KEY_EVENTS for q in pair) and not getattr(self.cfg,'buttons',False):
            raise ValueError('Key contrasts need a button learner')
        if any(q['event'] in ('move','wrap') for q in pair) and not getattr(self.cfg,'scene',False):
            raise ValueError('Movement contrasts need the one-switch row')
        if any(q['event'] in RELATIONS for q in pair):
            pair[0]['observations']={}
        self.lesson=pair
        self.record('arm',events=[q['event'] for q in pair],modes=[q['mode'] for q in pair])
        return 'Listening for '+' and '.join(q['event'] for q in pair)

    def relations(self,features,byte,source,fresh):
        """Training witnesses only. Compare completed events, never parse intent.

        Keep compact fingerprints solely in the active lesson. No event id,
        direction, history or correctness bit enters the sensory vector.
        """
        obs=self.lesson[0].get('observations')
        events={}
        if obs is None:return events
        motion=getattr(self,'motion',None)
        if motion and motion['step']==self.steps-1:
            events['wrap' if motion['to']==0 else 'move']=motion
        def compare(kind,value):
            prev=obs.get(kind)
            if prev:
                same=prev['value']==value
                events[('same-' if same else 'changed-')+kind]=dict(previous=prev['step'])
                earlier=obs.get('previous-'+kind)
                if not same and earlier and earlier['value']==value:
                    events['back-'+kind]=dict(previous=prev['step'],earlier=earlier['step'])
                obs['previous-'+kind]=prev
            obs[kind]=dict(step=self.steps,value=value)

        if source in ('outside','echo'):
            if self.first:obs[source]=dict(start=self.steps,signature=b'')
            line=obs.get(source)
            if line is not None:
                for part in self.unpack(byte):
                    line['signature']=hashlib.sha256(line['signature']+bytes([part])).digest()
                if byte==10:
                    del obs[source]
                    sig=line['signature']
                    if source=='outside':
                        events['written']=dict(start=line['start'])
                        compare('line',sig)
                        key=obs.pop('unanswered',None)
                        if key:
                            tag='match' if sig==key['signature'] else 'mismatch'
                            events[tag]=dict(start=line['start'],press=key['point'])
                    elif self.contact and self.contact['left']==1:
                        events['press']=dict(start=line['start'],press=self.contact['point'])
                        compare('key',self.contact['key'])
                        obs['unanswered']=dict(signature=sig,point=self.contact['point'])
                    elif not self.contact:
                        events['spoken']=dict(start=line['start'])

        # Use the observed duration in the sensory vector. Wait through the
        # transition tick when the old period can still be in force.
        quiet=source=='quiet' and fresh and not self.draft_length and self.manual is not None
        if quiet and obs.get('quiet_period')==self.manual:
            now=dict(step=self.steps,period=self.manual,elapsed=features[7])
            prev=obs.get('gap')
            if not prev or prev['period']==self.manual:
                obs['gap']=now
            else:
                midpoint=(prev['period']+self.manual)/2
                longer=prev['period']<self.manual
                if ((longer and prev['elapsed']<midpoint<now['elapsed']) or
                    (not longer and now['elapsed']<midpoint<prev['elapsed'])):
                    events['longer' if longer else 'shorter']=dict(before=prev,after=now)
                    obs['gap']=now
        obs['quiet_period']=self.manual if quiet else None
        return events

    def advance(self,features,byte,source,fresh,anchor,intent,eligible,gain):
        p=super().advance(features,byte,source,fresh,anchor,intent,eligible,gain)
        events=set()
        if fresh:
            now=features[1:3]
            if self.previous_sample is not None:
                for new,old,up,down in zip(now,self.previous_sample,('warmer','busier'),('cooler','lighter')):
                    if new!=old:events.add(up if new>old else down)
            self.previous_sample=now
        if not self.lesson:return p
        witnesses=self.relations(features,byte,source,fresh)
        events.update(witnesses)
        # The original channel events still fire on the first byte.
        if self.first and source in ('outside','file','offer','preview','echo'):
            events.add(source)
        if source=='pen' and self.draft_length==1:events.add('draft')
        if source=='quiet' and not self.draft_length and fresh:events.add('quiet')
        if self.checked:events.add('checked')
        for i,q in enumerate(self.lesson):
            if 'names' in q:continue
            if 'step' in q:
                self.practice(q,i,features,gain)
            elif q['event'] in events:
                # If one pulse meets both descriptions, wait for a distinct
                # occurrence. The current live state alone predicts byte one.
                q.update(step=self.steps,mix=p['forward_mix'][0].detach().clone(),pos=0,
                         state=tuple(t.detach().expand(-1,2,-1).clone() if k==0 else
                                     t.detach().expand(2,*t.shape[1:]).clone()
                                     for k,t in enumerate(self.state)))
                self.add('naming',self.target(p['say'],q['text'][0]))
                self.add('listening',.45*self.target(p['hear'],q['text'][0]))
                self.record('noticed',channel=q['event'],source=source,mode=q['mode'],fresh=fresh,
                            **({'witness':witnesses[q['event']]} if q['event'] in witnesses else {}))
                print('Named event',q['event'],self.steps)
                events.clear()
        if all('names' in q for q in self.lesson):
            self.bind_names()
            self.lesson=None
        return p

    def practice(self,q,i,features,gain):
        pos=q['pos']
        # Live telemetry, pen proprioception and private recurrent states.
        # Equal starting conditions for the two spellings at each event.
        f=features[:16]+[0.,0.,0.,1.]+[0.]*8+[-.5,1.]+features[30:]
        x=self.net.table.new_tensor([f,f])
        b=torch.tensor([z['text'][pos] if pos<len(z['text']) else -1
                        for z in self.lesson],device=self.device)
        z=x.new_zeros(2,self.net.d)
        state,out=self.net(x,b,q['state'],z,b.new_zeros(2,1,dtype=torch.bool),
                           z,x.new_zeros(2,1),gain)
        q['state']=state
        # Pool the label's C activations, excluding all padding. The
        # contrast is a detached target, so names cannot move to fit a cue.
        if not pos:q['sum']=torch.zeros_like(state[1])
        q['sum'].add_(state[1].detach()*(b>=0)[:,None])
        q['pos']=pos=pos+1
        if pos<len(q['text']):
            self.add('naming',self.target(out['say'][i:i+1],q['text'][pos]))
            self.add('listening',.45*self.target(out['hear'][i:i+1],q['text'][pos]))
        elif pos==len(q['text']) and q['mode']!='name':
            # Teach just the choice between finishing privately and sending.
            # Leave compose, wait, length and the live draft untouched.
            ids=[ACTIONS.index('discard'),ACTIONS.index('publish')]
            logits=out['motor'][i:i+1,ids]
            self.add('writing',self.target(logits,int(q['mode']=='share')))
            self.record('rehearsed',at=q['step'],mode=q['mode'],
                        publish_given_finish=float(logits.detach().softmax(-1)[0,1]))
        lengths=[len(z['text']) for z in self.lesson]
        if pos==max(lengths):
            q['names']=q.pop('sum')/x.new_tensor(lengths)[:,None]
            del q['state']

    def bind_names(self):
        a,b=self.lesson
        # Let A/B be the actual gated coefficients and X/Y the names.
        # (A-B) V dot (X-Y) is the score of the two matching assignments
        # minus the swapped assignments. V is also the reverse graph's key.
        # Center within each context, then average across both encounters.
        dm=a['mix']-b['mix']
        dn=((a['names']+b['names'])/2)
        dc=self.net.regions(dn[0]-dn[1])[0]
        direction=dm.unsqueeze(-1)*dc.unsqueeze(1)
        magnitude=direction.norm()
        points=[q['step'] for q in self.lesson]
        if not float(magnitude):
            self.record('no_contrast',points=points)
            print('Indistinguishable pair. No graph target.')
            return
        direction=direction/magnitude
        score=(self.net.edges[:,:,1,:]*direction).sum()
        loss=F.softplus(-score)
        self.add('grounding',loss)
        self.record('paired',points=points,mix_distance=float(dm.norm()),
                    name_distance=float(dc.norm()),margin=float(score.detach()),
                    graph_gradient_norm=float((-score.detach()).sigmoid()))
        if self.alignment is None:self.alignment=[]
        self.alignment.append((points,direction))
        print('Private practice complete',points)

    def finish(self,force=False):
        super().finish(force)
        if self.count:return
        if self.lesson:
            for q in self.lesson:
                if 'state' in q:q['state']=detached(q['state'])
        if self.alignment:
            for points,direction in self.alignment:
                self.record('pair_step',points=points,update=self.updates,
                            margin=float((self.net.edges.detach()[:,:,1,:]*direction).sum()))
            self.alignment=None

class GroundedStudio(Studio):
    def announce(self):
        super().announce()
        print('Observation and action · :gravity senses')

    def status(self):
        return dict(super().status(),grounding=self.l.describe())

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        if cmd==':help':return super().control(line)+HELP
        if cmd==':ground':return self.l.arm(arg)
        if cmd in (':words',':study') and self.l.lesson:
            raise ValueError('Finish or cancel the sensory lesson first')
        return super().control(line)

    def tick(self):
        self.l.first=bool(self.inbox and self.inbox[0][2])
        self.l.contact=self.s.get('buttons',{}).get('contact')
        self.l.manual=self.s['manual']
        self.l.draft_length=len(self.s['draft'])
        self.l.checked=self.s['outcome']==[1.,1.,1.] and self.s['job'].get('phase')=='checked'
        return super().tick()
