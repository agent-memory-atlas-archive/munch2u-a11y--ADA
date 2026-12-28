"""Ground descriptions of the learner's work and directed relationships.

Numeric contacts enter here after the environment has acted. No reading
from journals, parsing of file contents, or execution of speech.
"""
from language_graph import WORDS
from degrees import increment
from moments import winner

# Numeric action channels. Work and play use different event sources.
READ,MAKE,CHECK,MOVE,STAY,TRY,PLAY=range(7)
BASIS={'supply':'available','caught':'offset'}

class Verbs:
    def __init__(self,c):
        self.c=c
        self.g=c.g
        self.data=c.s.setdefault('verbs',dict(links={},cues={},details={},cases={}))
        self.work=None

    def board(self,mode,board):
        f=self.c.frame
        if mode=='chimes':
            f['deed']=PLAY
        else:
            f['deed']=TRY if f['stop'] else MOVE if f['shift'] else STAY
        self.work=mode,board['moves']

    def desk(self,decision):
        if decision['guided']:return
        job=self.g.life.s['job']
        pair=decision['action'],job.get('phase')
        value={('read','opened'):READ,('stage','staged'):MAKE,('check','checked'):CHECK}.get(pair)
        if value is not None:
            self.c.frame['deed']=value
            self.work=job['opened'],value
        elif pair[1]=='refused' and pair[0] in ('read','stage','check'):
            self.c.s['latest'].pop('deed',None)

    def enrich(self,k,rec,f):
        if k=='deed':
            group,index=self.work
            self.work=None
            rec.update(series=group,index=index,features={x:f[x] for x in ('shift','tone') if x in f})
            old=self.c.s['latest'].get(k,{})
            if old.get('series')==group and old['index']+1==index:
                rec['older']={a:b for a,b in old.items() if a!='older'}
        if k in BASIS and BASIS[k] in f:
            x=f[BASIS[k]]
            # Facts are specific to the active goal. Count actual source
            # readings only once per distinct quantity on each input page.
            scope=self.c.moments.data['need'] if k=='supply' else 0
            rec.update(scope=scope,basis=x)
            table=self.data['cases'].setdefault(k,{}).setdefault(scope,{})
            row=table.setdefault(x,dict(outcomes={},last=None))
            series=rec['series'] if k=='supply' else rec['point']
            if row['last']!=series:
                increment(row['outcomes'],rec['value'])
                row['last']=series

    def base(self,ch,v):
        for w,edges in self.g.direct.items():
            if any(e['axis']=='@'+ch and e['value']==v for e in edges):return w

    def words(self,ch,v):
        w=self.base(ch,v)
        if not w:return []
        d=self.c.degrees.modify(dict(word=w,axis='@'+ch,value=v),{})
        return [w]+([d['tail']] if 'tail' in d else [])

    def link(self,role):
        stats=self.data['links'].get(role,{})
        if len(stats.get('values',{}))<2:return
        return winner(stats['words'])

    def clause(self,ch,r,attribute=None,subject=True):
        parts=self.words(ch,r['value'])
        if not parts:return []
        if ch=='deed':
            agent=self.link('agent') if subject else None
            if agent:parts.insert(0,agent)
            if attribute is None:
                attribute=winner(self.data['details'].get(r['value'],{}))
            if attribute:
                if attribute not in r['features']:return []
                other=self.words(attribute,r['features'][attribute])
                if not other:return []
                parts.extend(other)
        return parts

    def join(self,role,word,ch,r):
        right=self.clause(ch,r)
        if role=='order':
            old=r.get('older')
            left=self.clause(ch,old) if old else []
        else:
            left=self.words(BASIS[ch],r['basis'])
        if not left or not right:return []
        if role=='reason':return right+[word]+left
        if role=='rule':
            then=self.link('order')
            return [word]+left+[then]+right if then else []
        return left+[word]+right

    def teach(self,arg):
        if self.g.cfg.preview:raise ValueError('Preview is read only')
        parts=arg.split()
        if len(parts)==3 and parts[1]=='contrast':
            return self.c.perspective.join(parts)
        if len(parts) not in (3,4) or not parts[0].isdecimal() or not all(WORDS.fullmatch(w) for w in parts[2:]):
            raise ValueError('Use :join PULSE ROLE WORD [DETAIL]')
        pt,role,word=parts[:3]
        pt=int(pt)
        if role=='frequency' and len(parts)==4:
            return self.c.patterns.teach(pt,word,parts[3])
        if role=='absence' and len(parts)==4:
            return self.c.balance.teach(pt,word,parts[3])
        if role not in ('agent','order','reason','effect','rule'):raise ValueError('Unknown relation')
        if pt not in self.c.recent:raise ValueError('Observation expired')
        f,center,used,_,records=self.c.recent[pt]
        ch='deed' if role in ('agent','order') else next((a for a in BASIS if a in records),None)
        if not ch or ch not in records or ('link',role) in used:raise ValueError('Need a new observation')
        rec=records[ch]
        if ch in BASIS and 'basis' not in rec:raise ValueError('No visible condition')
        attr=parts[3] if len(parts)==4 and role=='agent' else ''
        cue=parts[3] if len(parts)==4 and role=='reason' else word
        if role=='agent':
            body=self.clause(ch,rec,attr,False)
            terms=[word]+body if body else []
        else:
            terms=self.join(role,word,ch,rec)
        if not terms:raise ValueError('Ground both parts before naming this link')
        used.add(('link',role))
        event=dict(point=pt,frame=center,channel=ch,value=rec['value'],link=role,
                   index=terms.index(word),attr=attr,cue=cue.casefold())
        # When a question cue differs, it is heard in the same contact.
        return self.c.queue(event,terms+([cue] if cue!=word else []))

    def learn(self,keys,event):
        role=event['link']
        word=keys[event['index']]
        t=self.data['links'].setdefault(role,dict(words={},values={}))
        increment(t['words'],word)
        increment(t['values'],event['channel']+'_'+str(event['value']))
        for cue in {event['cue'],word}:
            increment(self.data['cues'].setdefault(cue,{}),role)
        if role=='agent':
            increment(self.data['details'].setdefault(event['value'],{}),event['attr'])
        self.c.expose({word,event['cue']},event['frame'])
        self.g.s['observations']+=1
        self.g.log('join_description',words=keys,**{k:v for k,v in event.items() if k!='frame'})

    def remember(self,focus,attention):
        # Keep the measurement we actually spoke about. A draft or a
        # newer, still unanswered question must not replace its evidence.
        data=self.c.moments.data
        data['reference']=focus['axis']
        data.pop('measurement',None)
        if not attention or 'basis' not in attention:return
        if any(attention.get(k)!=focus.get(k) for k in ('axis','point','value')):return
        fields=('axis','point','value','basis','scope','series','index','hypothetical','support')
        if focus['axis'] in ('@adjust','@ease'):
            fields+=('predicate','subject','reading','evidence')
        data['measurement']={k:attention[k] for k in fields if k in attention}

    def attend(self,keys,latest):
        m=self.c.moments
        ref=m.data['reference']
        prior=m.data.pop('measurement',None)
        explicit=m.attend(keys,latest)
        if not explicit:
            axis=self.c.query(keys)
            if axis and axis[1:] in self.c.balance.channels:
                return dict(axis=axis,value=None,point=None,missing_reading=True)
        att=self.g.voices.attend(keys,latest,explicit)
        att=self.c.kinds.group(keys,att)
        att=self.c.patterns.attend(keys,latest,att,ref)
        att=self.c.balance.attend(keys,att,ref,prior)
        # Explicit topics are stronger than a conversational follow-up.
        axis=att['axis'] if att else ref
        if not axis:return att
        ch=axis[1:]
        for k in keys:
            role=winner(self.data['cues'].get(k,{}))
            if role not in ('order','reason','effect','rule'):continue
            w=self.link(role)
            if not w:continue
            if not (role=='order' and ch=='deed' or role!='order' and ch in BASIS):continue
            rec=latest.get(ch)
            if role in ('reason','effect'):
                # A named subject or time takes precedence. Only a bare
                # follow-up can inherit the previously discussed event.
                if att:rec=att
                elif prior and prior['axis']==ref:rec=prior
            if not rec or (ch in BASIS and 'basis' not in rec):continue
            info=dict(rec,axis=axis)
            if role=='rule':
                # A hypothetical must explicitly name a single, observed
                # condition. Never treat it as a new physical observation.
                table=self.data['cases'][ch][rec['scope']]
                vals=[x for x in table if self.base(BASIS[ch],x) in keys]
                if len(vals)!=1:return dict(axis=axis,point=None,value=None,unsupported=True)
                x=vals[0]
                evidence=table[x]['outcomes']
                if len(evidence)!=1:return dict(axis=axis,point=None,value=None,unsupported=True)
                info.update(basis=x,value=next(iter(evidence)),hypothetical=True,support=sum(evidence.values()))
            if self.join(role,w,ch,info):
                info.update(link=role,connector=w)
                return info
        return att

    def expression(self,attention):
        ch=attention['axis'][1:]
        if 'excluded' in attention:
            return self.c.balance.negate(attention['excluded'],attention['negator'])
        if 'explain' in attention:
            source=dict(attention)
            connector=source.pop('explain')
            claim=self.expression(source)
            basis=self.c.perspective.clause('tempo',attention['basis'])
            if claim and basis:return claim+[connector]+basis
        if 'frequency' in attention:
            return self.c.patterns.words(ch,attention['value'])+[attention['frequency']]
        if 'predicate' in attention:
            body=self.words(ch,attention['value'])
            if body:return self.g.voices.expression(attention,body)
        if self.c.perspective.supports(ch):
            return self.c.perspective.expression(ch,attention)
        if 'link' in attention:
            return self.join(attention['link'],attention['connector'],ch,attention)
        if ch=='deed':
            clause=self.clause(ch,attention)
            if clause:return ([attention['marker']] if attention.get('marker') else [])+clause
