"""Two resolutions of one encounter, plus the source of incoming speech.

Numeric identities come from the instruments. Labels are grounded separately
on each axis. The learner can group named kinds even after changing scenes.
"""
from hashlib import sha256
from pathlib import Path
from degrees import increment
from moments import winner


class Kinds:
    def __init__(self,contacts):
        self.c=contacts
        self.g=contacts.g
        self.series=None
        self.index=None

    def message(self,speaker=None):
        # Direct address has a separate port. Local dialogue supplies a
        # stable identity, irrespective of the words in the utterance.
        self.c.frame['speaker']=0 if speaker is None else 1+int.from_bytes(
            sha256(speaker.casefold().encode()).digest()[:8],'big')

    def board(self,mode):
        from play import GAMES
        serial=self.g.history['episode']
        # Count an actual move on a new board once, not each idle pulse.
        if self.c.s['latest'].get('kind',{}).get('series')==['board',serial]:return
        self.record(0,GAMES.index(mode)+1,['board',serial],0)

    def desk(self,decision):
        if decision['guided']:return
        job=self.g.life.s['job']
        action=decision['action'],job.get('phase')
        # These are the three contracts of desk.act. Only a successful stage
        # ran the fixed program. Quoted filenames and offers never qualify.
        if action==('read','opened'):
            if Path(job['name']).suffix!='.txt':return
            index=0
        elif action==('stage','staged'):index=1
        elif action==('check','checked'):index=2
        else:return
        self.record(1,-2 if index==1 else -1,['desk',job['opened']],index)

    def record(self,group,kind,series,index):
        self.c.frame.update(object=group,kind=kind)
        self.series,self.index=series,index
        if not self.g.cfg.preview:
            table=self.c.s.setdefault('kinds',{})
            increment(table.setdefault(kind,{}),group)

    def enrich(self,k,rec,f):
        if k not in ('kind','object'):return
        rec.update(series=self.series,index=self.index,kind=f['kind'])
        old=self.c.s['latest'].get(k,{})
        if old.get('series')==self.series and old['index']+1==self.index:
            rec['older']={a:b for a,b in old.items() if a!='older'}

    def parent(self,kind):
        return winner(self.c.s.get('kinds',{}).get(kind,{}))

    def group(self,keys,att):
        # A named class question is about those kinds, even when an
        # unrelated thing is now visible. Never borrow a missing parent.
        if not att or att['axis']!='@object' or 'predicate' in att:return att
        named=sorted({e['value'] for w in keys for e in self.g.direct.get(w,())
                      if e['axis']=='@kind'})
        if not named:return att
        parents={self.parent(k) for k in named}
        v=parents.pop() if len(parents)==1 else None
        return dict(axis='@object',point=None,value=v,classified=named,unsupported=v is None)

    def visible(self,rec):
        source,serial=rec['series']
        if source=='board':
            return self.g.history['episode']==serial and self.g.history['current']==rec['kind']
        job=self.g.life.s['job']
        return (job.get('opened')==serial and
                job.get('phase')==('opened','staged','checked')[rec['index']])
