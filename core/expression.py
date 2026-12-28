"""One distribution over motor bytes and learned forms, before any draw.

All entries are derived from the current internal graph. The only text read
at speaking time is the active draft. No lesson rows are cached here.
"""
import math
import re
from collections import defaultdict
import torch
from torch.nn import functional as F
from language_graph import features
from mind import REGIONS
from organism import next_bytes

TAIL=re.compile(r"[\w'’]+$")

def regions(x):
    d=x.shape[-1]*2//7
    return torch.cat([t.reshape(len(x),REGIONS,-1)
                      for t in x.split([d,d,d,d//2],dim=1)],dim=2)

def directions(x):
    return F.normalize(regions(x),dim=2).flatten(1)/math.sqrt(REGIONS)

class Expression:
    def __init__(self,graph):
        self.g=graph
        self.version=None

    @torch.no_grad()
    def refresh(self):
        g=self.g
        if self.version==g.revision:return
        self.banks={}
        self.available=defaultdict(list)
        self.follow=defaultdict(dict)
        # Index a part at each spelling position where it can complete an
        # observed prefix. Words and phrases compete only at boundaries.
        for i,n in enumerate(g.nodes,256):
            if not g.eligible(n) or not g.valid(g.forms[i]):continue
            if n['kind']!='part':self.available[b''].append(i)
            if n['kind']=='phrase' and b' ' not in g.forms[n['left']]:
                self.follow[g.forms[n['left']]][g.forms[n['right']]]=n['count']-n['against']
        for word in sorted(g.word_prefixes):
            for cut in range(len(word)-1):
                i=g.ids.get(word[cut:])
                if i is None or i<256:continue
                n=g.nodes[i-256]
                if n['kind']=='part' and g.eligible(n) and g.valid(g.forms[i]):
                    self.available[word[:cut]].append(i)
        self.version=g.revision

    @torch.no_grad()
    def bank(self,prefix):
        self.refresh()
        if prefix not in self.available:return None
        if prefix in self.banks:return self.banks[prefix]
        g=self.g
        ids=self.available[prefix]
        nodes=[g.nodes[i-256] for i in ids]
        device=g.device
        keys=torch.stack([n['key'] for n in nodes]).to(device)
        center=keys.mean(0,keepdim=True)
        raw=[g.forms[i] for i in ids]
        starts=torch.tensor([v[0] for v in raw],device=device)
        strength=keys.new_tensor([(n['count']-n['against'])/(n['count']+1) for n in nodes])
        # Divide the prior for each onset among its descendants, so adding
        # many rare phrases under one letter cannot make the letter dominant.
        counts=torch.bincount(starts,minlength=256)
        prior=strength.log()-counts[starts].float().log()
        slots=defaultdict(list)
        for j,(n,s) in enumerate(zip(nodes,raw)):
            if n['kind']!='part':slots[s.split(b' ',1)[0]].append(j)
        bank=dict(ids=ids,raw=raw,center=center,k=directions(keys-center),sim=directions(keys),
                  starts=starts,represented=counts.bool(),strength=strength,prior=prior,
                  slots=slots,part=[n['kind']=='part' for n in nodes])
        self.banks[prefix]=bank
        return bank

    def distribution(self,logits,query,alphabet,bank,previous,temperature,tone=None):
        # Preserve exact mass for spaces, punctuation and unrepresented
        # spellings. No byte is drawn or used as a candidate filter here.
        legal=torch.zeros(256,dtype=torch.bool,device=logits.device)
        legal[alphabet]=True
        lp=(logits/temperature).masked_fill(~legal,-torch.inf).log_softmax(-1)
        byte=lp.exp()
        if bank is None:return byte
        centered=directions(query-bank['center'])
        affinity=centered@bank['k'].T
        raw=(directions(query)@bank['sim'].T).clamp(0,1)
        # A learned adjacent word link is soft evidence. Unseen combinations
        # have prior weight one and remain available for novel expression.
        link=torch.zeros_like(affinity)
        rows=[];cols=[];values=[]
        for j,prev in enumerate(previous):
            for word,count in self.follow.get(prev,{}).items():
                for k in bank['slots'].get(word,()):
                    rows.append(j);cols.append(k);values.append(math.log1p(count))
        if rows:link[rows,cols]=link.new_tensor(values)
        scores=affinity*math.sqrt(query.shape[-1]/REGIONS)+bank['prior']+link
        # The byte head gives a soft prior, with half weight in log space.
        # A strong association can win across initial letters.
        scores=scores/temperature + .5*lp[:,bank['starts']]
        if tone is not None:
            scores=scores+self.inflection.tilt(bank,tone)
        choice=scores.softmax(1)
        confidence=(choice*raw*bank['strength']).sum(1,keepdim=True).clamp(0,1)
        allocated=byte*bank['represented']*confidence
        return torch.cat((byte-allocated,choice*allocated.sum(1,keepdim=True)),dim=1)

    @staticmethod
    def previous(draft):
        if not draft.endswith(b' '):return b''
        return draft[:-1].rsplit(b' ',1)[-1]

    @torch.no_grad()
    def choose(self,state,p,draft,alphabet,temperature):
        text=bytes(draft)
        m=TAIL.search(text.decode())
        prefix=m[0].encode() if m else b''
        bank=self.bank(prefix)
        dist=self.distribution(p['say'],features(state,p),alphabet,bank,[self.previous(text)],temperature,p.get('tone'))[0]
        slot=int(torch.multinomial(dist,1))
        trace=dict(options=len(dist)-256,initials=int(bank['represented'].sum()) if bank else 0,
                   byte_top=int(p['say'][0,alphabet].argmax()),mass=float(dist[256:].sum()),
                   probability=float(dist[slot]))
        trace['byte_top']=alphabet[trace['byte_top']]
        form=dict(joint=trace)
        if slot<256:return slot,form
        i=bank['ids'][slot-256]
        g=self.g
        raw=g.forms[i]
        g.state['plan']=dict(node=i,next=1)
        g.state['selected']+=1
        if 'tone' in p:
            trace['inflection_log_weight']=float(self.inflection.tilt(bank,p['tone'])[0,slot-256])
        form.update(form_start=i,form_score=trace['probability'],form_bytes=len(raw))
        return raw[0],form

    def practice(self,nxt,out,page,positions,temperature):
        # Train the same distribution at word starts. Reward the total
        # probability of valid realizations, including a single byte.
        # The teacher's continuation is consulted only to compute the loss.
        replies=page['replies']
        rows=[i for i,(r,j) in enumerate(zip(replies,positions,strict=True)) if 0<=j<len(r) and (j==0 or r[j-1]==32)]
        if not rows:return
        bank=self.bank(b'')
        if bank is None:return
        drafts=[replies[i][:positions[i]] for i in rows]
        tail=[replies[i][positions[i]:] for i in rows]
        probs=self.distribution(out['say'][rows],features(nxt,out)[rows],next_bytes([])[0],
                                bank,[self.previous(d) for d in drafts],temperature,
                                out['tone'][rows] if 'tone' in out else None)
        targets=torch.tensor([s[0] for s in tail],device=probs.device)
        paths=probs[:,:256].gather(1,targets[:,None]).squeeze(1)
        valid=[]
        for s in tail:
            valid.append([s.startswith(raw) and (part or len(raw)==len(s) or
                          not chr(s[len(raw)]).isalnum() and s[len(raw)]!=39)
                          for raw,part in zip(bank['raw'],bank['part'])])
        matches=probs.new_tensor(valid)
        paths=paths+(matches*probs[:,256:]).sum(1)
        if 'inflection_targets' in page:
            # A named, already grounded word in an annotated reply is one
            # expression target. The parallel byte lesson still teaches spelling.
            whole=matches*matches.new_tensor([not p for p in bank['part']])
            paths=torch.where(whole.any(1),(whole*probs[:,256:]).sum(1),paths)
            page['whole_targets']=page.get('whole_targets',0)+int(whole.any(1).sum())
        page['joint_locations']=page.get('joint_locations',0)+len(rows)
        return -paths.clamp_min(torch.finfo(paths.dtype).tiny).log().mean()
