"""Shared experience nodes on the learner's existing regional edges."""
import torch
from torch.nn import functional as F
from language_graph import WORDS


def identity(axis,value):
    # The game port emits the same instrument ID at selection, access and
    # first use. Its roles stay on the edges. Equal numbers elsewhere are
    # unrelated. No word spelling participates in this mapping.
    if axis in ('activity','@pick','@plan','@kind') and value>0:
        return f'board/{value}'
    if axis=='heat':axis='@heat'
    return f'{axis}/{value}'


def accumulate(table,key,mix,point):
    row=table.setdefault(key,dict(n=0,last=-1))
    if point<=row['last']:return False
    row['last']=point
    row['n']+=1
    if 'mix' not in row:row['mix']=mix.clone()
    else:row['mix'].lerp_(mix,1/row['n'])
    return True


class Concepts:
    def __init__(self,g):
        self.g=g
        self.l=g.l
        roots=self.l.language.r
        if 'concepts' not in roots:
            roots['concepts']=dict(version=1,nodes={},words={},pending=[],streams={},
                labels=g.s.pop('edges'),confirmation={},previous={},last_source={})
        self.s=roots['concepts']
        if self.s['version']!=1:raise ValueError('Unknown concept version')
        self.nodes=self.s['nodes']
        self.cache={}
        self.index_roots()
        self.index()

    def index_roots(self):
        self.by_root={}
        # These are already converged H/C contact children. Reuse the same
        # child index on word recognition and on a completed real contact.
        for i,edges in self.l.language.bound.items():
            name=self.l.language.forms[i].decode().casefold()
            self.by_root[name]={e['child'] for e in edges if e['role'] not in ('agent','recipient')}

    def index(self):
        self.cache.clear()
        for word,edges in self.s['labels'].items():
            for e in edges:
                e['node']=identity(e['axis'],e['value'])

    def grounded(self,word,edge):
        # Old unpointed coincidences remain inspectable hypotheses. A
        # measurement must have its own contrasted label to support a claim.
        if edge['axis'].startswith('@'):return True
        return any(x['axis'].startswith('@') and x['node']==edge['node']
                   for x in self.s['labels'][word])

    @torch.no_grad()
    def affinity(self,w,key):
        pair=w,key
        if pair in self.cache:return self.cache[pair]
        heard=self.s['words'].get(w)
        body=self.nodes.get(key)
        if not heard or not body or len(self.nodes)<2:return 0.
        # Each *distinct concept* contributes one mean distribution. A
        # ubiquitous parent has zero specificity, regardless of pulse count.
        if not hasattr(self,'baseline'):
            population=torch.stack([r['mix'] for r in self.nodes.values()])
            self.baseline=population.mean(0)
            self.specificity=1-(population>=self.baseline).float().mean(0)
        a=(heard['mix']-self.baseline).relu()
        b=(body['mix']-self.baseline).relu()
        common=(torch.minimum(a,b)*self.specificity).sum()
        union=torch.maximum(a,b).sum().clamp_min(1e-8)
        # A single exposure on either side should not yield full affinity.
        n=min(heard['n'],body['n'])
        score=float(common/union)*n/(n+1)
        self.cache[pair]=score
        return score

    def scores(self,word,e):
        key=e['node']
        if not self.grounded(word,e):return 0.,0.,1.
        s=self.affinity(word,key)
        votes=self.s['confirmation'].get(key,{}).get(word,{})
        yes=sum(row['yes'] for row in votes.values())
        total=sum(row['n'] for row in votes.values())
        # One independent outcome per originating event. Contradictions
        # reduce support, and unobserved outcomes carry no valence.
        v=max(0,2*yes-total)/(total+2)
        return s,v,1+self.g.cfg.affinity*s+self.g.cfg.confirmation*v

    def confirm(self,word,key,origin,route,match):
        if self.g.cfg.preview or origin is None:return
        votes=self.s['confirmation'].setdefault(key,{}).setdefault(word,{})
        row=votes.setdefault(route,dict(n=0,yes=0,last=-1))
        if origin<=row['last']:return
        row.update(n=row['n']+1,yes=row['yes']+int(match),last=origin)
        self.g.log('concept_confirmation',node=key,word=word,origin=origin,
                   route=route,match=match,total=row['n'],confirmed=row['yes'])

    def describe(self,word):
        word=word.casefold()
        rows=[]
        for e in self.s['labels'].get(word,()):
            key=e['node']
            a,v,f=self.scores(word,e)
            rows.append(dict(node=key,axis=e['axis'],value=e['value'],association=e['mass'],
                affinity=a,confirmation=v,factor=f,effective=f*e['mass'],
                sensor_events=self.nodes.get(key,{}).get('n',0),grounded=self.grounded(word,e),
                active=e in self.g.direct.get(word,()),sources=self.s['last_source'].get(key,{}),
                outcomes=self.s['confirmation'].get(key,{}).get(word,{})))
        if word:return dict(word=word,heard_events=self.s['words'].get(word,{}).get('n',0),
                            inherited_children=sorted(self.by_root.get(word,())),paths=rows)
        return dict(experiences=len(self.nodes),heard_forms=len(self.s['words']),
                    grounded_forms=len(self.g.direct),alpha=self.g.cfg.affinity,
                    beta=self.g.cfg.confirmation,confirmed=len(self.s['confirmation']))

    def queue(self,source,keys,speaker=None):
        keys=sorted(set(keys))
        if not keys:return
        row=dict(source=source,point=self.l.steps,nodes=keys)
        if speaker is not None:row['speaker']=speaker
        self.s['pending'].append(row)
        for key in keys:
            self.s['last_source'].setdefault(key,{})[source]=dict(point=self.l.steps,speaker=speaker)
        self.g.log('concept_activation',**row)

    @torch.no_grad()
    def sample(self,p,source,byte,first):
        # Use the actual regional probabilities before any label is resolved.
        # The word branch integrates only the neural states of its own bytes.
        self.mix=F.normalize(p['forward_mix'][0].detach(),p=1,dim=-1)
        if source not in ('outside','overheard','file'):return
        streams=self.s['streams']
        if first or source not in streams:
            streams[source]=dict(part=[],paths={},header=source=='overheard')
        stream=streams[source]
        for b in self.l.unpack(byte):
            if stream['header']:
                if b==46:stream['header']=False
                continue
            if b>=128 or chr(b).isalnum() or b==39:
                stream['part'].append(b)
                if 'sum' not in stream:stream['sum']=self.mix.clone()
                else:stream['sum'].add_(self.mix)
            elif stream['part']:
                words=WORDS.findall(bytes(stream['part']).decode(errors='ignore'))
                path=stream.pop('sum')/len(stream['part'])
                if len(words)==1:stream['paths'].setdefault(words[0].casefold(),path)
                stream['part']=[]

    def language(self,words,source,speaker=None,teaching=False):
        stream=self.s['streams'].pop(source,{})
        nodes=set()
        for w in dict.fromkeys(words):
            if not teaching and not self.g.cfg.preview and w in stream.get('paths',{}):
                accumulate(self.s['words'],w,stream['paths'][w],self.l.steps)
                self.cache.clear()
            for e in self.g.direct.get(w,()):
                nodes.add(e['node'])
            for child in self.by_root.get(w,()):nodes.add(f'root/{child}')
        self.queue(source,nodes,speaker)

    @torch.no_grad()
    def experience(self,frame):
        # Transitions on a continuous channel count once. Discrete board,
        # file and movement events have new points even at equal values.
        actual={}
        previous=self.s['previous']
        for k,value in frame.items():
            axis='@'+k
            if k in ('use','delta','watts','heat','tempo','ease','adjust','action'):
                if previous.get(k)==value:continue
                previous[k]=value
            actual[identity(axis,value)]=axis
        active=self.g.s['field']['activity']
        if active!=previous.get('activity'):
            previous['activity']=active
            if active:actual[identity('activity',active)]='activity'
        prior=self.l.language.r.get('pending')
        if prior:
            for route in prior['routes']:actual[f"root/{route['child']}"]='contact'
        if not actual:return
        if not self.g.cfg.preview:
            for key in actual:
                accumulate(self.nodes,key,self.mix,self.l.steps)
            self.cache.clear()
            if hasattr(self,'baseline'):del self.baseline
        self.queue('own',actual)

    def published(self,focus,words):
        keys={identity(focus['axis'],focus['value'])} if focus['word'] in words else set()
        if 'telling' in focus:
            keys.update(e['node'] for w in words for e in self.g.direct.get(w,())
                        if e['axis'].startswith('@path_'))
        self.queue('published',keys)

    @torch.no_grad()
    def take(self):
        # Feedback is numerical and nonverbal. Only the event source differs
        # between hearing a name, observing the referent and saying its name.
        pending=self.s['pending']
        if not pending:return None
        self.s['pending']=[]
        rows=[]
        for event in pending:
            keys=[k for k in event['nodes'] if k in self.nodes]
            if not keys:continue
            path=torch.stack([self.nodes[k]['mix'] for k in keys]).mean(0)
            rows.append((dict(event,nodes=keys),path))
        if not rows:return None
        mix=torch.stack([p for _,p in rows]).mean(0)
        flags={'own':0.,'outside':1.,'overheard':.875,'file':.5,'published':-1.,'listener':.75}
        source=sum(flags[e['source']] for e,_ in rows)/len(rows)
        return mix,source,[e for e,_ in rows]
