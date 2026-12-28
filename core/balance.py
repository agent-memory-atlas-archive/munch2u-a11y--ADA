"""Direct timing sense and remembered outcomes of experienced changes.

No comparisons across wake, no reading past journals, and no actuation.
The numerical target is the learner's existing pace loss target.
"""
from statistics import median
from moments import winner


def pace_target(warmth,load):
    effect=(warmth-.55)/.2
    effort=effect.clamp(0,1) if hasattr(effect,'clamp') else min(1.,max(0.,effect))
    return .15+.45*effort+.25*load


class Balance:
    channels=('tempo','ease','adjust')

    def __init__(self,c):
        self.c=c
        self.g=c.g
        self.cfg=self.g.cfg
        self.samples=[]
        self.prev=None
        self.mode=object()
        self.closed=None
        self.evidence=None

    def table(self):
        return self.c.s.get('balance',{})

    def report(self):
        return dict(window=self.cfg.unroll,margin=self.cfg.pace_margin_s,
                    current=self.closed,counts=self.table())

    def grade(self,diff):
        return int(diff>self.cfg.pace_margin_s)-int(diff< -self.cfg.pace_margin_s)

    def sense(self,sample):
        mode=self.g.life.s['manual']
        if self.mode!=mode:
            # The first measured span straddles the control change or launch.
            self.mode=mode
            self.samples.clear()
            self.closed=None
            self.evidence=None
            return
        fraction=pace_target(sample['gpu_C']/100,sample['gpu_busy_pct']/100)
        goal=self.cfg.fast+fraction*(self.cfg.slow-self.cfg.fast)
        self.samples.append((self.g.l.steps,sample['elapsed_s'],goal))
        if len(self.samples)<self.cfg.unroll:return
        dt=median(t for _,t,_ in self.samples)
        error=median(t-target for _,t,target in self.samples)
        state=self.grade(error)
        record=dict(point=self.g.l.steps,start=self.samples[0][0],interval=dt,
                    error=error,state=state,automatic=mode is None)
        self.samples.clear()
        self.c.frame.update(tempo=state,ease=int(state==0))
        if self.prev:
            direction=self.grade(dt-self.prev['interval'])
            self.c.frame['adjust']=direction
            record.update(origin=self.prev['point'],change=direction)
            if not self.cfg.preview:
                # Remember the measured residual following each change, even
                # when the intervention failed or went the wrong way.
                table=self.c.s.setdefault('balance',{}).setdefault(self.prev['state'],{})
                row=table.setdefault(direction,dict(n=0,error=0.,auto_aligned=0,aligned=0))
                row['n']+=1
                row['error']+=abs(error)
                row['auto_aligned']+=int(mode is None and state==0)
                row['aligned']+=int(state==0)
        self.prev=record
        self.g.log('pace_reading',**record)

    def enrich(self,key,rec):
        if key not in self.channels:return
        # Contacts.finish closes the frame after the first input byte
        # has taken its witness. Publish the matching counts only here.
        if key=='tempo':
            self.closed=self.prev
            self.evidence={k:r.copy() for k,r in self.table().get(self.closed['state'],{}).items()}
        rec.update(reading=self.prev)
        old=self.c.s['latest'].get(key)
        if old and old['point']==self.prev.get('origin'):
            rec['older']={k:v for k,v in old.items() if k!='older'}
        if key=='ease':rec['basis']=self.prev['state']

    def witness(self,prior):
        # Take evidence before any question bytes can change load or cadence.
        if (not self.closed or self.mode!=self.g.life.s['manual'] or
            prior.get('tempo',{}).get('point')!=self.closed['point']):
            for k in self.channels:prior.pop(k,None)
            return
        if 'adjust' in prior and prior['adjust']['point']!=self.closed['point']:
            prior.pop('adjust')
        prior['outcomes']=self.evidence

    def prefer(self,latest):
        rec=latest.get('tempo',{})
        rows=latest.get('outcomes',{})
        # A report needs repeated alternatives and an observed return to
        # range under automatic pacing. No default direction for any state.
        means={k:r['error']/r['n'] for k,r in rows.items() if r['n']>=3}
        info=dict(axis='@adjust',point=rec.get('point'),basis=rec.get('value'),
                  evidence=rows,reading=rec.get('reading'),value=None,unsupported=True)
        if len(means)<2:return info
        best=min(means,key=means.get)
        if (list(means.values()).count(means[best])==1 and rows[best]['auto_aligned'] and
            rows[best]['aligned']*2>rows[best]['n']):
            info.update(value=best,unsupported=False)
        return info

    def opposite(self,term):
        return next((e['value'] for e in self.g.direct.get(term,()) if e['axis']=='@tempo'),None)

    def negate(self,v,word):
        # Insert the learned modifier after the shared beginning of the
        # grounded clauses. No statement about an unobserved channel.
        clauses=[self.c.perspective.clause('tempo',i) for i in (-1,0,1)]
        if not all(clauses):return []
        n=0
        for col in zip(*clauses):
            if len(set(col))!=1:break
            n+=1
        parts=clauses[v+1]
        return parts[:n]+[word]+parts[n:]

    def teach(self,pt,word,other):
        if pt not in self.c.recent:raise ValueError('Observation expired')
        f,center,used,_,_=self.c.recent[pt]
        v=self.opposite(other.casefold())
        if ('tempo' not in f or v is None or v==f['tempo'] or 'absence' in used):
            raise ValueError('Need a distinct, absent pace on an unused observation')
        terms=self.negate(v,word)
        if not terms:raise ValueError('Describe the pace contrasts first')
        used.add('absence')
        event=dict(point=pt,frame=center,channel='tempo',value=f['tempo'],link='absence',
                   index=terms.index(word),cue=word.casefold(),excluded=v)
        return self.c.queue(event,terms)

    def attend(self,keys,att,ref,prior):
        verbs=self.c.verbs
        if att and att['axis']=='@tempo' and att['value'] is not None:
            candidates={self.opposite(k) for k in keys}-{None}
            marker=verbs.link('absence')
            if len(candidates)==1 and att['value'] not in candidates and marker:
                att.update(excluded=candidates.pop(),negator=marker)
        if not att and prior and prior['axis']==ref and ref in ('@adjust','@ease'):
            if any(winner(verbs.data['cues'].get(k,{}))=='reason' for k in keys):
                connector=verbs.link('reason')
                if connector:return dict(prior,explain=connector)
        return att
