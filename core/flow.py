"""The C input gate and byte-pair readout share the learner's optimizer and state."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from bpe import Codec
from mind import REGIONS,ACTIONS

class Flow(nn.Module):
    def __init__(self,table):
        super().__init__()
        # No learned spelling vocabulary or frequency prior in a new learner.
        self.codec=Codec([])
        forms=self.codec.forms
        self.register_buffer('initial',torch.tensor([s[0] for s in forms]))
        self.register_buffer('final',torch.tensor([s[-1] for s in forms]))
        d=table.shape[1]
        self.register_buffer('embedding',torch.empty(0,d))
        self.out=nn.Linear(d,len(forms))
        self.gate=nn.Linear(3*d+4,REGIONS)
        with torch.no_grad():
            # Every byte starts with the same prior.
            self.out.weight.zero_()
            self.out.bias.zero_()
            # Learn from all three vectors. At migration, admit a strong pen
            # signal, lighter ordinary observations and a little quiet drift.
            self.gate.weight.zero_()
            self.gate.bias.fill_(-2.)
            self.gate.weight[:,-4:]=torch.tensor([.55,3.,.8,.35])

    def prime(self,prior,slow,h,sensory,features,observed):
        src=features[:,28:29]
        mark=((observed>=0)&(observed<=32)).float()[:,None]
        change=1-F.cosine_similarity(prior,h)[:,None]
        # Equalize a dense dot product's scale with scalar features. The
        # recurrent state, residual and learned weights keep their magnitudes.
        vectors=torch.cat((prior,slow,h),1)
        if self.scaled:vectors=vectors/math.sqrt(prior.shape[1])
        evidence=torch.cat((vectors,src.clamp_min(0),features[:,29:30],mark,change),1)
        admit=self.gate(evidence).sigmoid()
        # Prior C is the residual path. H proposes a displacement in each region.
        prime=prior+(sensory-prior)*admit.repeat_interleave(prior.shape[1]//REGIONS,1)
        return prime,admit

    def scores(self,voice,say):
        # A byte prior keeps the native inflection, feedback and word onsets
        # in the same distribution as the learned next-token softmax.
        return self.out(voice)+.35*say[:,self.initial]

    @torch.no_grad()
    def choose(self,learner,p,draft,alphabet,temp):
        logits=self.scores(p['voice'],p['say'])[0]
        valid=torch.zeros(256,dtype=torch.bool,device=logits.device)
        valid[alphabet]=True
        logits.masked_fill_(~valid[self.initial],-torch.inf)
        graph=learner.language
        expr=learner.expression
        # At a word boundary, grounded alternatives contribute support. A
        # merge is only a spelling unit and never creates a semantic edge.
        bank=expr.bank(b'') if not draft or draft[-1]==32 else None
        linked=None
        if bank:
            from language_graph import features
            dist=expr.distribution(p['say'],features(learner.state,p),alphabet,bank,
                [expr.previous(bytes(draft))],temp,p.get('tone'))[0,256:]
            if getattr(self,'_bank',None) is not bank:
                self._bank=bank
                pairs=[(i,self.codec.ids[s]) for i,s in enumerate(bank['raw']) if s in self.codec.ids]
                self.matches=torch.tensor(pairs,device=dist.device,dtype=torch.long).reshape(-1,2).T
            slots,ids=self.matches
            logits[ids]+=torch.log1p(dist[slots]*len(ids))
        extra={}
        if hasattr(learner,'lexical'):
            logits,extra['word_support']=learner.lexical.combine(p,logits)
        token=int(torch.multinomial((logits/temp).softmax(0),1))
        raw=self.codec.forms[token]
        if bank and raw in graph.ids and graph.ids[raw] in bank['ids']:
            linked=graph.ids[raw]
        return raw[0],dict(token_id=token,emitted=list(raw),linked_form=linked,**extra)

def prepare(codec,text):
    """Rows are prior expression, external cue, quiet gap, expression target."""
    rows=json.loads(text)
    if not isinstance(rows,list) or not rows:raise ValueError('Expected a nonempty page')
    examples=[]
    for row in rows:
        if not isinstance(row,list) or len(row)!=4:raise ValueError('Use [earlier, cue, gap, line]')
        earlier,cue,gap,line=row
        if (type(gap)!=int or gap<0 or not all(isinstance(t,str) and t.isprintable()
                for t in (earlier,cue,line)) or not line.strip()):raise ValueError('Invalid token lesson')
        # A single receipt replaces the full echo. Outside remains byte sensory.
        prior=codec.encode(earlier.encode())
        prefix=[(v,'pen') for v in prior]+([(10,'receipt')] if prior else [])
        prefix.extend([(-1,'quiet')]*gap)
        if cue:prefix.extend((v,'outside') for v in (cue+'\n').encode())
        examples.append((prefix,codec.encode(line.encode())))
    return dict(rows=examples,pos=-max(len(a)for a,b in examples),
                end=max(len(b)for a,b in examples),state=None)

def practice(l,features,gain):
    page=l.token_page
    rows=page['rows'];n=len(rows);j=page['pos']
    if page['state'] is None:
        if features[29]:return
        page['state']=tuple(t.detach().expand(-1,n,-1) if i==0 else
                            t.detach().expand(n,*t.shape[1:])for i,t in enumerate(l.state))
        l.record('practice_start',kind='tokens',pass_number=l.passes+1,examples=n,listen=-j,write=page['end'])
    state=page['state']
    data=[];targets=[];acts=[]
    for prefix,answer in rows:
        if j<0:v,src=prefix[j] if -j<=len(prefix) else (-1,'pad')
        elif j==0:v,src=-1,'quiet'
        elif j<=len(answer):v,src=answer[j-1],'pen'
        else:v,src=-1,'pad'
        prev={'pen':'compose','receipt':'publish'}.get(src,'wait')
        flag={'pen':-.5,'receipt':-1.,'outside':1.}.get(src,0.)
        data.append(features[:16]+[float(prev==a)for a in ACTIONS]+
             [flag,float(src=='pen')]+features[30:]+[v,float(src!='pad'),.08 if src=='outside' else 0.])
        targets.append(answer[j] if 0<=j<len(answer) else -100)
        acts.append(int(j==len(answer)) if 0<j<=len(answer) else -100)
    batch=state[1].new_tensor(data)
    x=batch[:,:32];b=batch[:,32].long();on=batch[:,33].bool()
    zero=state[1].new_zeros(n,l.net.d)
    intent=zero
    if j==0:
        intent=.35*state[2]*x.new_tensor([bool(a and a[-1][1]=='outside') for a,_ in rows])[:,None]
    nxt,out=l.net(x,b,state,zero,on.new_zeros(n,1),intent,batch[:,34:],gain)
    if 0<=j<page['end']:
        logits=l.net.flow.scores(out['voice'],out['say'])
        l.add('token',F.cross_entropy(logits,b.new_tensor(targets)))
    if j>0:
        motor=out['motor'][:,[ACTIONS.index('compose'),ACTIONS.index('publish')]]
        l.add('writing',F.cross_entropy(motor,b.new_tensor(acts)))
    page['state']=tuple(torch.where(on.reshape(1,n,1) if i==0 else on.reshape(n,*([1]*(t.ndim-1))),t,old)
                        for i,(t,old)in enumerate(zip(nxt,state)))
    page['pos']+=1
    if j==page['end']:
        l.token_page=None;l.study=0;l.passes+=1
        l.record('practice',kind='tokens',pass_number=l.passes,left=0,examples=n,
                 tokens=sum(len(b)for _,b in rows),bytes=sum(len(l.net.flow.codec.decode(b))for _,b in rows))
        print('Token practice complete ·',l.passes)
