"""Small counts of actual contacts. No replay, text search or motor bias."""
from degrees import increment
from moments import winner
from verbs import PLAY


class Patterns:
    actions=('tone','attempt','pick')

    def __init__(self,c):
        self.c=c
        self.menu=False

    def counts(self):
        return self.c.s.get('patterns',{})

    def file(self,receipt):
        # The operator's filename and words in it cannot signal execution.
        if receipt['guided']:return
        if receipt['action']=='stage':
            self.c.frame['part']=4
        elif receipt.get('bytes') or receipt.get('rows'):
            self.c.frame['part']=5

    def sense(self,frame):
        if 'kind' in frame:
            # The first completed move of an episode exposes one of the
            # note, target-distance or two-group comparison channels.
            for i,key in enumerate(('tone','gap','compare'),1):
                if key in frame:frame['part']=i
            if 'part' in frame and not self.c.g.cfg.preview:
                table=self.c.s.setdefault('patterns',{}).setdefault('pairs',{})
                increment(table.setdefault(frame['kind'],{}),frame['part'])
        elif 'part' in frame:
            del frame['part']

    def enrich(self,ch,rec,frame):
        if ch=='part':
            rec.update(kind=frame['kind'])
        if ch not in self.actions:return
        # A pause, forced game or three-way break is not a free selection
        # from the four-way menu. Keep the last pick distinct from totals.
        eligible=ch!='pick' or self.menu
        if ch=='pick':self.menu=False
        table=self.c.s.setdefault('patterns',{}).setdefault(ch,dict(n={},last={}))
        if eligible:
            increment(table['n'],rec['value'])
            table['last'][rec['value']]=rec['point']
        rec.update(counts=table['n'].copy(),last=table['last'].copy(),eligible=eligible)

    @staticmethod
    def leader(rec):
        counts=rec.get('counts',{})
        if len(counts)<2:return None
        best=max(counts.values())
        top=[v for v,n in counts.items() if n==best]
        return top[0] if len(top)==1 else None

    def words(self,ch,v):
        if ch=='tone':
            return self.c.verbs.clause('deed',dict(value=PLAY,features={'tone':v}),'tone')
        return self.c.perspective.clause(ch,v)

    def teach(self,pt,word,ch):
        if ch not in self.actions or pt not in self.c.recent:
            raise ValueError('Use a recent tone, attempt or pick')
        _,center,used,_,records=self.c.recent[pt]
        rec=records.get(ch,{})
        key=('frequency',ch)
        v=self.leader(rec)
        if key in used or v is None or not rec['eligible'] or rec['value']!=v:
            raise ValueError('Need a new occurrence of a unique most frequent action')
        terms=self.words(ch,v)
        if not terms:raise ValueError('Name the action first')
        used.add(key)
        event=dict(point=pt,frame=center,channel=ch,value=v,link='frequency',
                   index=len(terms),cue=word.casefold(),counts=rec['counts'])
        return self.c.queue(event,terms+[word])

    def paired(self,ch,key):
        pairs=self.counts().get('pairs',{})
        if ch=='part':return pairs.get(key,{})
        return {k:r[key] for k,r in pairs.items() if key in r}

    def attend(self,keys,latest,att,ref):
        verbs=self.c.verbs
        marker=verbs.link('frequency')
        if marker and marker in keys:
            axis=att['axis'] if att else ref
            if not axis or axis[1:] not in self.actions:return att
            ch=axis[1:]
            rec=latest.get(ch,{})
            v=self.leader(rec)
            if v is None or not self.words(ch,v) or (att and 'role' in att):
                return dict(axis=axis,value=None,point=None,unsupported=True,counts=rec.get('counts',{}))
            return dict(axis=axis,value=v,point=rec['last'][v],counts=rec['counts'],frequency=marker)
        if not att or att['axis'] not in ('@kind','@part') or 'role' in att:return att
        ch=att['axis'][1:]
        other='@kind' if ch=='part' else '@part'
        named={e['value'] for w in keys for e in self.c.g.direct.get(w,[]) if e['axis']==other}
        if not named:
            if ch=='part':
                relation=self.connector(att)
                obj=latest.get('object',{})
                if (relation and relation in keys or not latest.get('visible')
                    or obj.get('point')!=att.get('point')):
                    return dict(axis='@part',value=None,point=None,unsupported=True)
            return att
        # Evidence about a named instrument is independent of today's desk.
        key=next(iter(named)) if len(named)==1 else None
        counts=self.paired(ch,key)
        v=winner(counts)
        info=dict(axis=att['axis'],value=v,point=None,paired=key,counts=counts,unsupported=v is None)
        if ch=='part':
            info['kind']=key
            for field in ('predicate','subject'):
                if field in att:info[field]=att[field]
        return info

    def connector(self,att):
        row=self.c.g.voices.links().get(att.get('predicate'),{}).get('@part',{})
        if len(row.get('places',{}))>=2:return winner(row.get('connectors',{}))
