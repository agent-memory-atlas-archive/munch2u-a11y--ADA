"""Pair two actual contacts from one stream. No sentence or event-log retrieval."""
from language_graph import WORDS
from degrees import increment

def winner(counts):
    if not counts:return
    w=max(counts,key=counts.get)
    if counts[w]>=3 and 2*counts[w]>sum(counts.values()):return w

class Moments:
    def __init__(self,contacts):
        self.c=contacts
        self.g=contacts.g
        self.data=contacts.s.setdefault('moments',dict(terms={},need=0,reference=None))
        self.group=None
        self.named_openings={}

    def goal(self,arg):
        if arg:
            if self.g.cfg.preview:raise ValueError('Preview is read only')
            if not arg.isdecimal():raise ValueError('Use :need N, zero to put the goal away')
            if self.g.life.s['job'].get('phase'):raise ValueError('Withdraw the page first')
            n=int(arg)
            if n!=self.data['need']:
                self.data['need']=n
                self.data['reference']=None
                self.c.s['latest'].pop('supply',None)
                self.c.s['latest'].pop('lack',None)
                self.g.log('quantity_goal',need=n)
        return 'Distinct questions needed '+str(self.data['need'])

    def page(self,rows):
        # Count only complete lines as received. Repeated questions cannot
        # extend a practice card. Reference stays fixed throughout a job.
        n=self.data['need']
        if not n:return
        q={x.strip().casefold() for x in rows if x.strip().endswith('?')}
        self.c.frame['available']=len(q)
        self.c.frame['lack']=max(0,n-len(q))
        self.c.frame['supply']=max(-2,min(1,len(q)-n))
        self.g.log('quantity_reading',need=n,distinct=len(q))

    def bind_result(self,frame,count):
        # Two bounded numeric observations. Replace the whole observation
        # on a new check. No source names, text, or lookup of past journals.
        step=self.g.l.steps
        dest=frame['destination']
        values={'available':frame.get('available',count)}
        if 'coverage' in frame:values['coverage']=frame['coverage']
        # Replace, rather than mutate, so a question already in flight
        # keeps the snapshot from its first byte.
        latest=self.c.s['latest']
        paired=dict(latest.get('checked_results',{}))
        paired[dest]={k:dict(value=v,point=step,destination=dest) for k,v in values.items()}
        latest['checked_results']=paired
        self.g.log('result_contact',destination=dest,values=values)

    def bind_attempt(self,instrument,state):
        # Keep the general reading and a numeric trace for each instrument.
        # Replace the map so an incoming question keeps its first-byte view.
        self.c.frame.update(instrument=instrument,outcome=state)
        latest=self.c.s['latest']
        paired=dict(latest.get('attempts',{}))
        paired[instrument]=dict(outcome=dict(point=self.g.l.steps,value=state,
                                             instrument=instrument))
        latest['attempts']=paired

    def pair(self,record,channel):
        # Page-local line index or successive contacts on the same instrument.
        # Exclude continuous telemetry and other simultaneous, unrelated data.
        if not self.group or channel not in self.group[2]:return
        source,index,_=self.group
        old=self.c.s['latest'].get(channel,{})
        record.update(series=source,index=index)
        if old.get('series')==source and old['index']+1==index:
            record['older']={k:v for k,v in old.items() if k not in ('older','opening')}

    def opening(self,record,ch):
        """Keep one actual onset per ordered sense. No cue, future action or text."""
        if ch!='deed' and (not self.group or ch not in self.group[2]):return
        source=record.get('series')
        if source is None or source=='trail':return
        if isinstance(source,str):
            # The activity counter restarts on a real board change, while
            # individual key numbers continue over the whole lifetime.
            h=self.g.history
            if not h['current']:return
            episode=h['episode']
            start=self.g.life.panel['seen']==h['entry']+1
        else:
            # Desk actions start at read (0). Lines and checks start at 1.
            episode=source
            start=record['index']==(0 if ch=='deed' else 1)
        if start:
            fields=('point','value','series','index','scale','features','basis','scope','other')
            sample={k:record[k] for k in fields if k in record}
            sample['episode']=episode
            record['opening']=sample
            self.g.log('sequence_open',channel=ch,**sample)
        else:
            previous=self.c.s['latest'].get(ch,{}).get('opening')
            if previous and previous['series']==source and previous['episode']==episode:
                record['opening']=previous

    def changed(self,old,new):
        # Continuity belongs to the described property, including the
        # degree the speaker would select. Ignore noise within a grade.
        grade=self.c.degrees.grade
        return int(old['value']!=new['value'] or grade(old)!=grade(new))

    def teach(self,arg):
        if self.g.cfg.preview:raise ValueError('Preview is read only')
        parts=arg.split()
        if (len(parts)!=5 or not parts[0].isdecimal() or parts[2] not in ('0','1','2','3')
            or not all(WORDS.fullmatch(w) for w in parts[3:])):
            raise ValueError('Use :when PULSE CHANNEL ROLE TIME BASE')
        pt,ch,role,word,base=parts
        pt,role=int(pt),int(role)
        if pt not in self.c.recent:raise ValueError('Contact outside the live window')
        f,center,used,scales,records=self.c.recent[pt]
        rec=records.get(ch,{})
        old=rec.get('opening' if role==3 else 'older')
        if not old or (ch,role) in used:raise ValueError('Need an unused pair on that channel')
        if role==3 and (old['point']==pt or self.named_openings.get(ch)==old['point']):
            raise ValueError('Use a later observation of a new sequence')
        observed=old if role in (0,3) else rec
        if not any(e['axis']=='@'+ch and e['value']==observed['value']
                   for e in self.g.direct.get(base.casefold(),())):
            raise ValueError('Base word must name the observed value on that channel')
        used.add((ch,role))
        if role==3:self.named_openings[ch]=old['point']
        event=dict(point=pt,channel=ch,frame=center,role=role,earlier=old['point'],
                   a=old['value'],b=rec['value'],changed=self.changed(old,rec))
        return self.c.queue(event,[word,base])

    def learn(self,keys,event):
        marker,base=keys
        changed=event['changed']
        role=event['role']
        link=self.data['terms'].setdefault(marker,dict(roles={},bases={},contexts={}))
        increment(link['roles'],role)
        increment(link['bases'],base)
        increment(link['contexts'].setdefault(role,{}),changed)
        self.c.expose([marker],event['frame'])
        self.g.s['observations']+=1
        self.g.log('moment_description',marker=marker,base=base,
                   **{k:v for k,v in event.items() if k!='frame'})

    def roles(self):
        return {w:winner(t['roles']) for w,t in self.data['terms'].items()
                if len(t['bases'])>=2 and winner(t['roles']) is not None}

    def attend(self,keys,latest):
        topic=max(self.c.matches(keys),default=None)
        axis=topic[2] if topic else None
        roles=self.roles()
        # A learned phrase may contain a positional word as part of the
        # subject itself. In that case it isn't a new time instruction.
        inside=range(-topic[1],-topic[1]+topic[0]) if topic else ()
        role=next((roles[k] for i,k in enumerate(keys) if k in roles
                   and not (roles[k]==3 and i in inside)),None)
        ref=self.data['reference']
        self.data['reference']=None
        # Only a short continuation without another grounded subject can
        # borrow the last answered topic. A new named subject takes priority.
        if (not axis and ref and role is not None
            and not any(k in self.g.direct for k in keys if k not in roles)):
            axis=ref
        if not axis:return
        rec=latest.get(axis[1:])
        if axis in ('@available','@coverage','@outcome'):
            # A modifier must first win a contrast on its own channel.
            qualifier,table=(('@instrument','attempts') if axis=='@outcome'
                             else ('@destination','checked_results'))
            named={e['value'] for w in keys for e in self.g.direct.get(w,())
                   if e['axis']==qualifier}
            if named:
                paired=latest.get(table,{})
                rec=paired.get(next(iter(named)),{}).get(axis[1:]) if len(named)==1 else None
                if not rec:return dict(axis=axis,value=None,point=None,missing_pair=True)
        if not rec:return
        plain=dict(axis=axis,**{k:v for k,v in rec.items() if k not in ('older','opening')})
        if role is None:return plain
        old=rec.get('opening' if role==3 else 'older')
        if not old:
            if role in (0,3):return dict(axis=axis,value=None,point=None,missing_pair=True)
            return plain
        selected=old if role in (0,3) else plain
        changed=self.changed(old,rec)
        options={}
        for w,r in roles.items():
            if r!=role:continue
            counts=self.data['terms'][w]['contexts'][r]
            options[w]=counts.get(changed,0) if role==2 else sum(counts.values())
        marker=winner(options)
        info=dict(selected)
        info.update(axis=axis,role=role,earlier=old['point'],later=rec['point'],
                    changed=changed,marker=marker)
        return info
