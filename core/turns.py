"""Overlapping action traces in learner state. Only observed returns can train."""
from collections import Counter
import torch
from learn import rms
from purpose import cue_hash


class Turns:
    def __init__(self,life):
        self.life=life
        self.l=life.l
        self.log=life.log
        self.limit=life.cfg.context_pulses
        self.s=life.s.setdefault('turns',dict(active={},counts={}))
        self.active=self.s['active']
        self.pending=[]
        # The hardware clock is restarted on wake, so no interval straddles a save.
        for t,r in list(self.active.items()):
            if r['action']=='pace':self.active.pop(t)
        self.log('turn_start',**self.status())

    def status(self):
        return dict(limit=self.limit,now=self.l.steps,
                    active=dict(Counter(r['action'] for r in self.active.values())),
                    publications=[t for t,r in self.active.items() if r['action']=='publish'],
                    counts=self.s['counts'].copy())

    def count(self,name):
        c=self.s['counts']
        c[name]=c.get(name,0)+1

    def expire(self,step):
        for t in list(self.active):
            if step-t<=self.limit:continue
            r=self.active.pop(t)
            self.count('expired')
            self.log('turn_expired',origin=t,action=r['action'],age=step-t)
        p=self.life.purpose
        if p.s['open'] and step-p.s['open']['point']>self.limit:
            p.displace('context expired')

    def open(self,action,p,**extra):
        if self.life.cfg.preview:return
        step=self.l.steps
        row=dict(action=action,point=step,anchor=self.l.state[2].detach().clone(),
                 mix=p['forward_mix'].detach().clone(),**extra)
        self.l.sample_association(row)  # Freeze the action key before K changes.
        if step in self.active:raise ValueError('Two separate outward actions on one pulse')
        self.active[step]=row
        self.log('turn_open',action=action,origin=step,until=step+self.limit,
                 subject=row.get('subject'),axis=row.get('axis'),value=row.get('value'))

    def address(self,step):
        r=self.active.get(step)
        if r and self.l.steps-step<self.limit:
            return dict(anchor=r['anchor'],mix=r['mix'],digest=cue_hash(r))

    def publication(self,p,focus,words,frame):
        # Save just the links used on this act. Later relabeling should not
        # redirect an older result to a different form.
        values={}
        labels={}
        for word in words:
            for e in self.l.gravity.direct.get(word,()):
                values.setdefault(e['axis'],set()).add(e['value'])
                if e['axis'].startswith('@path_') or e['axis']=='@plan':
                    labels[e['axis']]=(word,e['node'])
        axis=focus['axis']
        valid=values.get(axis)=={focus['value']} and focus['word'] in words
        path={a[1:]:next(iter(v)) for a,v in values.items() if a.startswith('@path_') and len(v)==1}
        if valid:self.l.gravity.concepts.published(focus,words)
        self.open('publish',p,axis=axis,value=focus['value'],subject=focus.get('point'),
                  valid=valid,path=path,labels=labels,release=frame.detach().to(self.l.device).clone())

    def action(self,p,decision,f):
        if decision['guided'] or self.life.cfg.preview or decision['action']=='publish':return
        a=decision['action']
        life=self.life
        if a in ('read','stage','check'):
            self.open(a,p,phase=life.s['job'].get('phase'))
        elif 'plan' in f:
            self.open('plan',p,value=f['plan'])
        elif 'pick' in f:
            self.open('pick',p,value=f['pick'])
        elif 'tone' in f or 'attempt' in f:
            self.open('move',p,mode=life.panel['mode'],move=life.panel['seen'])
        elif 'touch' in f:
            self.open('press' if f['touch'] else 'pass',p,value=life.scene['pointer'])
        elif 'bench_phase' in decision and life.inbox:
            self.open('bench',p,source=life.inbox[0][0])
        elif life.pad and life.pad.get('selected')==self.l.steps:
            self.open('notebook',p,source='offer')
        elif a=='pace' and life.s['manual'] is None:
            for t,r in list(self.active.items()):
                if r['action']=='pace' and not r.get('scheduled'):self.active.pop(t)
            self.open(a,p,interval=life.s['interval'])

    def link(self,row,channel,before,**evidence):
        age=self.l.steps-row['point']
        if self.life.cfg.preview or not 0<age<=self.limit:return
        delta=self.l.sample_association(row)-before
        self.l.returns.append(dict(point=row['point'],mix=row['mix'],channel=channel,change=delta))
        self.count(channel)
        self.log('turn_return',origin=row['point'],action=row['action'],age=age,
                 channel=channel,change=rms(delta),**evidence)

    def useful(self,row,reason):
        # The listener's independent result can train the actual past
        # publication decision once. Neither silence nor a reply is a grade.
        if self.life.cfg.preview or row.get('credited'):return
        if not 0<self.l.steps-row['point']<=self.limit:return
        row['credited']=True
        gate=self.l.net.expression_control.share
        frame=row['release']
        with torch.enable_grad():
            self.l.add('share',gate.lesson(frame,True))
        self.count('share')
        self.log('turn_credit',origin=row['point'],subject=row['subject'],reason=reason,
                 age=self.l.steps-row['point'],prior=float(gate.logit(frame).detach().sigmoid()))

    def before(self,source,first,address,fresh):
        life=self.life
        self.pending=[]
        if life.cfg.preview:return
        for t,r in list(self.active.items()):
            a=r['action']
            if source=='outside' and first and (t==address or
                    (address is None and a=='publish' and r['valid'] and not r.get('heard'))):
                r['incoming']=self.l.sample_association(r)
                r['first']=self.l.steps+1
                r['addressed']=address is not None
            channel=None
            if a in ('read','stage','check') and t==self.l.steps and life.s['outcome'] is not None:
                channel='desk'
            elif a=='pace' and fresh:
                # The scheduling pulse still senses the previous interval.
                if life.s['manual'] is not None:self.active.pop(t)
                elif r.get('scheduled'):channel='cadence'
                elif life.s['interval']==r['interval']:r['scheduled']=True
            elif a=='move' and life.contact is not None and r['mode']==life.panel['mode'] and r['move']==life.panel['seen']:
                channel='board'
            elif a in ('pass','press') and t==self.l.steps and life.scene['pointer']==r['value']:
                channel='switch'
            elif a in ('bench','notebook') and first and source==r['source'] and t==self.l.steps:
                channel='page'
            elif a=='pick' and (life.contact is not None or life.panel['mode'] is None):
                from play import GAMES
                if life.panel['mode']==(None,*GAMES)[r['value']]:channel='choice'
            if channel:
                self.pending.append((r,channel,self.l.sample_association(r)))
        drawing=life.t.get('response',{}).get('trace')
        if drawing and drawing['origin'] in self.active:
            return self.active[drawing['origin']]['anchor']
        if len(self.pending)==1 and source not in ('pen','echo','outside'):
            return self.pending[0][0]['anchor']

    def sensed(self):
        life=self.life
        for r,ch,before in self.pending:
            self.link(r,ch,before,source=life.incoming[0],
                      phase=r.get('phase'),sample=life.measure['raw']['elapsed_s'] if ch=='cadence' else None)
            self.active.pop(r['point'])
        self.pending=[]
        result=self.s.get('release')
        if result and (life.contact is not None or life.panel['mode'] is None):
            self.s.pop('release')
            code=life.l.gravity.s['field']['activity']
            if code!=result['value']:return
            for t,before in result['origins'].items():
                row=self.active.get(t)
                if not row:continue
                self.link(row,'access',before,observed=code,plan=result['plan'])
                if row['action']=='publish' and row.get('acknowledged'):
                    label=row.get('labels',{}).get('@plan')
                    if label:self.l.gravity.concepts.confirm(*label,result['plan'],'listener_and_board',True)
                    self.useful(row,'acknowledged plan carried out')
                if row['action']=='plan':self.active.pop(t)

    def heard(self,keys,start,question):
        # An unaddressed reply must refer unambiguously to a grounded
        # distinction. Proximity alone cannot identify the responsible act.
        values={}
        for word in keys:
            for edge in self.l.gravity.direct.get(word,()):
                values.setdefault(edge['axis'],set()).add(edge['value'])
        matches=[]
        for r in self.active.values():
            if r.get('first')!=start:continue
            before=r.pop('incoming')
            r.pop('first')
            if r.pop('addressed'):
                self.link(r,'address',before)
                r['heard']=True
                if not question and r.get('axis')=='@plan' and values.get('@plan')=={r['value']}:
                    r['acknowledged']=True
                return
            a=r['axis']
            if (a.startswith('@') or a=='activity') and values.get(a)=={r['value']}:
                matches.append((r,before))
        if len(matches)==1:
            r,before=matches[0]
            self.link(r,'reference',before)
            r['heard']=True
            if not question and r['axis']=='@plan':r['acknowledged']=True
        elif len(matches)>1:
            self.log('turn_ambiguous',origins=[r['point'] for r,_ in matches])

    def release(self,held):
        # Same plan identity, not merely the same game on a later occasion.
        plan=held['point']
        rows=[r for r in self.active.values() if r['point']==plan or
              (r.get('axis')=='@plan' and r['valid'] and r['subject']==plan
               and r['value']==held['value'])]
        self.s['release']=dict(plan=plan,value=held['value'],
                              origins={r['point']:self.l.sample_association(r) for r in rows})

    def drawing(self,point,actual):
        rows=[r for r in self.active.values() if r.get('subject')==point and
              r['valid'] and r['axis'].startswith('@path_') and r['path']==actual]
        if len(rows)!=1:return None
        row=rows[0]
        return dict(origin=row['point'],before=self.l.sample_association(row))

    def drawn(self,trace,sensed):
        from concepts import identity
        self.l.gravity.concepts.queue('listener',[identity('@'+k,v) for k,v in sensed.items()])
        if not trace:return
        row=self.active.get(trace['origin'])
        if not row:return
        match=sensed==row['path']
        for name,value in row['path'].items():
            label=row.get('labels',{}).get('@'+name)
            if label:self.l.gravity.concepts.confirm(*label,row['subject'],'listener_drawing',
                                                     sensed.get(name)==value)
        self.link(row,'drawing',trace['before'],match=match,observed=sensed)
        if match:self.useful(row,'listener reproduced observed movement')
