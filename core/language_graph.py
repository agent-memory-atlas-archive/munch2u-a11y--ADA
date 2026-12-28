"""Checkpoint-local lexical associations. Only teaching or explicit credit can write links."""
from collections import Counter,defaultdict
import hashlib
import math
import re
import torch
from torch.nn import functional as F
from mind import REGIONS

WORDS=re.compile(r"[^\W_]+(?:['’][^\W_]+)*",re.UNICODE)
def digest(row):
    return hashlib.sha256(b'\0'.join(row)).digest()

def features(state,output):
    # Compare the same pre-emission state at teaching and selection time.
    # Keep the regional pattern alongside H, C and the developing thought.
    mix=output['forward_mix']
    route=F.normalize((mix-mix.mean(-1,keepdim=True)).flatten(1),dim=1)
    signals=[F.normalize(state[i],dim=1) for i in (1,5,6)]
    return torch.cat([*signals,route],dim=1)

@torch.no_grad()
def context(state,output):
    return features(state,output).detach()

class LanguageGraph:
    """The 256 leaves are implicit. Parents always refer to earlier children.

    A link is a local running association, independent of the Adam groups.
    No event log, complete lesson or source sentence is read during selection.
    """
    def __init__(self,saved,device):
        self.device=device
        self.revision=0
        self.state=saved if saved is not None else dict(version=1,nodes=[],seen={},active={},lessons=0,
                                                        selected=0,automatic=0,recognized=0,plan=None)
        if self.state['version']!=1:raise ValueError('Unknown language graph')
        self.forms=[bytes([b]) for b in range(256)]
        self.ids={v:i for i,v in enumerate(self.forms)}
        self.starts=defaultdict(list)
        self.word_prefixes=set()
        self.nodes=self.state['nodes']
        for n in self.nodes:n['key']=n['key'].cpu()
        for index,node in enumerate(self.nodes,256):
            if not (0<=node['left']<index and 0<=node['right']<index):
                raise ValueError('Invalid lexical link')
            self.index(node)
        plan=self.state['plan']
        if plan and not (256<=plan['node']<len(self.forms) and 0<plan['next']<len(self.forms[plan['node']])):
            raise ValueError('Invalid unfinished lexical movement')

    def index(self,n):
        i=len(self.forms)
        val=self.forms[n['left']]+(b' ' if n['space'] else b'')+self.forms[n['right']]
        if val in self.ids:raise ValueError('Duplicate form')
        self.ids[val]=i
        self.forms.append(val)
        if self.valid(val):
            self.starts[val[0]].append(i)
            if n['kind']=='word':self.index_word(val)

    def index_word(self,raw):
        self.word_prefixes.update(raw[:j] for j in range(1,len(raw)+1))

    @staticmethod
    def valid(raw):
        try:return raw.decode('utf8').isprintable()
        except UnicodeDecodeError:return False

    def report(self):
        s=self.state
        return dict(bytes=256,forms=len(self.nodes),**{k:s[k] for k in
                    ('lessons','selected','automatic','recognized','plan')},
                    kinds=dict(Counter(n['kind']for n in self.nodes)),
                    established=sum(self.eligible(n) for n in self.nodes),
                    association_values=sum(n['key'].numel() for n in self.nodes))
    @staticmethod
    def eligible(n):
        return n['diverse'] and n['count']>n['against']

    def link(self,left,right,kind,key,example):
        space=kind=='phrase'
        raw=self.forms[left]+(b' ' if space else b'')+self.forms[right]
        i=self.ids.get(raw)
        if i is None:
            i=len(self.forms)
            n=dict(left=left,right=right,space=space,kind=kind,key=key.clone(),
                   first=example,diverse=False,count=1,against=0)
            self.nodes.append(n)
            self.index(n)
        else:
            n=self.nodes[i-256]
            if kind=='word' and n['kind']!='word':
                n['kind']=kind
                self.index_word(raw)
            n['diverse'] |= example!=n['first']
            n['count']+=1
            # Recurrent experience slows change, without making any key immutable.
            n['key'].lerp_(key,1./math.sqrt(n['count']))
        return i

    @torch.no_grad()
    def teach(self,raw,frames,example):
        # Never give a second vote to the same example in this graph.
        # Only a different example can supply independent support.
        if example in self.state['seen']:return
        if len(frames)!=len(raw):raise ValueError('Incomplete pre-emission observations')
        self.state['seen'][example]=True
        self.state['lessons']+=1
        self.revision+=1
        text=raw.decode()
        offsets=[0]
        for ch in text:offsets.append(offsets[-1]+len(ch.encode()))
        def join(a,b,whole=False):
            if b-a==1:return raw[a]
            mid=(a+b)//2
            left=join(a,mid)
            right=join(mid,b)
            return self.link(left,right,'word' if whole else 'part',frames[a],example)
        words=[]
        for m in WORDS.finditer(text):
            start,end=offsets[m.start()],offsets[m.end()]
            words.append((start,end,join(start,end,True)))
        # A phrase extends by a word only once its constituents have support.
        # Punctuation, line boundaries and different spacings never disappear.
        for k,(start,end,node) in enumerate(words):
            for j in range(k+1,len(words)):
                a,b,other=words[j]
                if raw[end:a]!=b' ':break
                if any(v>=256 and not self.eligible(self.nodes[v-256]) for v in (node,other)):break
                node=self.link(node,other,'phrase',frames[start],example)
                end=b

    def teach_page(self,page):
        replies=page['replies']
        # Transfer once per private page, no per-letter device synchronization.
        vectors=torch.stack(page['form_frames']).transpose(0,1).contiguous().cpu()
        for j,(cue,answer) in enumerate(zip(page['cues'],replies,strict=True)):
            prior=page['earlier'][j] if 'earlier'in page else b''
            self.teach(answer,vectors[j,:len(answer)],digest([prior,cue,answer]))

    def listen(self,source,byte):
        # Retain just currently matching prefixes of learned forms, per stream.
        # Both outside writing and proprioception can activate a node. Neither
        # channel supplies positive evidence for word formation on its own.
        if byte<0:return
        active=self.state['active']
        if byte==10:
            active.pop(source,None)
            return
        matches=active.get(source,[])+[b'']
        next_matches=[]
        hit=None
        for prefix in matches:
            seq=prefix+bytes([byte])
            if seq not in self.prefixes():continue
            next_matches.append(seq)
            idx=self.ids.get(seq)
            if idx is not None and idx>=256 and self.eligible(self.nodes[idx-256]):
                if hit is None or len(seq)>len(self.forms[hit]):hit=idx
        active[source]=next_matches
        if hit is None:return
        self.state['recognized']+=1
        key=self.nodes[hit-256]['key']
        # Linguistic activity goes through H. Use only the sensory part of the
        # associated representation, at a small fraction of normal feature RMS.
        d=key.numel()*2//7
        return hit,F.normalize(key[d:2*d],dim=0).to(self.device)*(.08*math.sqrt(d))

    def prefixes(self):
        if getattr(self,'indexed',None)!=len(self.forms):
            self.prefix_set={s[:j]for s in self.forms[256:]if self.valid(s)for j in range(1,len(s)+1)}
            self.indexed=len(self.forms)
        return self.prefix_set

    @torch.no_grad()
    def select(self,first,key,draft,temperature):
        # Condition the length decision on the byte already chosen by Ada.
        # A fragment can automate spelling only along an observed word path.
        # The native byte readout remains free to spell unfamiliar words.
        match=re.search(r"[\w'’]+$",bytes(draft).decode('utf8'))
        prefix=match[0].encode() if match else b''
        ids=[]
        for i in self.starts.get(first,()):
            n=self.nodes[i-256]
            if not self.eligible(n):continue
            if n['kind']=='part':
                if prefix+self.forms[i] not in self.word_prefixes:continue
            elif prefix:continue
            ids.append(i)
        if not ids:return None
        keys=torch.stack([self.nodes[i-256]['key'] for i in ids]).to(key.device)
        # Split each feature family across the original eight regions.
        def regions(x):
            d=x.shape[-1]*2//7
            return torch.cat([t.reshape(len(x),REGIONS,-1)for t in x.split([d,d,d,d//2],dim=1)],dim=2)
        q=regions(key[None])
        k=regions(keys)
        sim=F.cosine_similarity(q,k,dim=2)
        # Normalize competition across alternatives. Cheap byte spelling keeps
        # its own option even when a familiar prefix has many descendants.
        votes=(sim*math.sqrt(q.shape[-1])).softmax(dim=0).mean(1)
        score=sim.mean(1)
        evidence=key.new_tensor([(self.nodes[i-256]['count']-self.nodes[i-256]['against'])/
                                (self.nodes[i-256]['count']+1) for i in ids])
        quality=(score*evidence).clamp(0,1)
        # Total extension probability cannot exceed the strongest match.
        if torch.rand((),device=key.device)>=(quality*votes).sum():return None
        prob=(quality*votes).clamp_min(torch.finfo(key.dtype).tiny).log().div(temperature).softmax(0)
        slot=int(torch.multinomial(prob,1))
        node=ids[slot]
        self.state['plan']=dict(node=node,next=1)
        self.state['selected']+=1
        return node,float(quality[slot])

    def advance(self):
        plan=self.state['plan']
        i,j=plan['node'],plan['next']
        b=self.forms[i][j]
        if j+1==len(self.forms[i]):self.cancel()
        else:plan['next']+=1
        self.state['automatic']+=1
        return b,i

    def cancel(self):
        self.state['plan']=None

    def feedback(self,trace,point,value):
        if value>0 and trace.get('frames'):
            self.teach(bytes(trace['form_bytes']),torch.stack([f.cpu() for f in trace['frames']]),
                       digest([b'credited',str(point).encode()]))
        elif value<0:
            self.revision+=1
            for i in set(trace.get('used_forms',[])):self.nodes[i-256]['against']+=1
