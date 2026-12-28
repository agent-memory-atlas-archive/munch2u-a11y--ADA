"""Native language lessons. Shared next-token objective, real live stream in learner lane zero."""
import json
import math
import torch
from torch.nn import functional as F
from mind import ACTIONS, REGIONS

INPUTS=('outside','file','offer','preview')
FLAGS=dict(outside=1.,file=.5,offer=.75,preview=.4,pen=-.5,receipt=-1.,echo=-1.,quiet=0.,pad=0.)

def inner(flow,table,prior,observed,features,admit):
    """An expected token, not a sample, enters C only during free quiet.
    This is computed from C(t-1), without access to a draft, transcript, or target.
    Current sensory processing and motor selection still occur on this pulse.
    """
    quiet=(observed<0)&(features[:,29]==0)
    table=table[:256]
    logits=flow.scores(prior,F.linear(prior,table))[:,:256]
    prob=logits.softmax(-1)
    # A uniform prediction carries no content. Use the same embedding and
    # gain as the pen channel, scaled by leftover capacity in each region.
    confidence=(1.+(prob*logits.log_softmax(-1)).sum(-1)/math.log(table.shape[0])).clamp(0,1)
    expected=(prob-1./table.shape[0])@table
    gate=(1-admit).repeat_interleave(prior.shape[1]//REGIONS,1)
    return 12.*gate*expected*(confidence*quiet)[:,None]

def prepare(codec,text,legacy,lexical=False):
    """Compile events, with targets on the state immediately before each token.
    Rows are independent. Episodes within a row share the entire recurrent state.
    """
    rows=json.loads(text)
    if not isinstance(rows,list) or not rows:raise ValueError('Give a nonempty list of streams')
    lanes=[]
    annotations=[]
    for row in rows:
        if not isinstance(row,list) or not row:raise ValueError('Empty stream')
        if legacy:
            if len(row)!=4:raise ValueError('Use [earlier, cue, gap, line]')
            a,q,g,r=row
            row=([['say',a]] if a else [])+[['pause',g]]+([['outside',q]] if q else [])+[['say',r]]
        seq=[]
        labels={}
        annotations.append(labels)
        for pair in row:
            if not isinstance(pair,list) or len(pair)!=2:raise ValueError('Expected an event and a value')
            kind,data=pair
            if kind=="label" and lexical:
                from language_graph import WORDS
                if not seq or seq[-1][1]!="preview" or not isinstance(data,str) or not WORDS.fullmatch(data):
                    raise ValueError("A single teacher word must follow a preview")
                labels.setdefault(len(seq),[]).append(data)
                continue
            if kind=='pause':
                if type(data)!=int or data<0:raise ValueError('Pause must count quiet pulses')
                seq.extend([(-1,'quiet',-100,-100,False)]*data)
                continue
            if kind not in (*INPUTS,'say') or not isinstance(data,str) or not data.strip():
                raise ValueError('Use say, outside, file, offer, preview or pause')
            if kind=='say':
                if not data.isprintable():raise ValueError('A spoken line must be printable')
                ids=codec.encode(data.encode())
                # One quiet opening. The motor is free to initiate speech in life.
                seq.append((-1,'quiet',ids[0],-100,True))
                for j,t in enumerate(ids):
                    last=j+1==len(ids)
                    seq.append((t,'pen',-100 if last else ids[j+1],int(last),False))
                seq.append((10,'receipt',-100,-100,False))
            else:
                ids=codec.encode((data+('\n' if kind in ('outside','offer') else '')).encode())
                for j,t in enumerate(ids):
                    seq.append((t,kind,ids[j+1] if j+1<len(ids) else -100,-100,j==0))
        if not any(t>=0 for _,_,t,_,_ in seq):raise ValueError('Stream needs a predictive transition')
        lanes.append(seq)
    return dict(native=True,labels=annotations,rows=lanes,pos=0,end=max(map(len,lanes)),state=None)

def practice(l,features,gain):
    page=l.token_page
    lanes=page['rows']
    n=len(lanes);j=page['pos']
    if page['state'] is None:
        if features[29]:return
        page['state']=tuple(t.detach().expand(-1,n,-1) if i==0 else
                            t.detach().expand(n,*t.shape[1:])for i,t in enumerate(l.state))
        if hasattr(l.net,'attention'):
            # Private examples must not borrow the operator's latest observations.
            page['state']=(*page['state'][:7],torch.zeros_like(page['state'][7]))
            l.lexical.align(page)
        l.record('practice_start',kind='stream',pass_number=l.passes+1,examples=n,span=page['end'])
    state=page['state']
    col=[r[j]if j<len(r)else(-1,'pad',-100,-100,False)for r in lanes]
    x=state[1].new_tensor(features).repeat(n,1)
    x[:,16:28]=0
    rows=[];ix=[];target=[];acts=[];heard=[];writing=[]
    for i,(v,s,t,a,first) in enumerate(col):
        action={'pen':'compose','receipt':'publish'}.get(s,'wait')
        ix.append(ACTIONS.index(action))
        eligible=(1. if first else .08) if s in INPUTS else .25 if s=='quiet' and features[8] else 0.
        rows.append([v,FLAGS[s],float(s=='pen'),eligible,float(s!='pad')])
        target.append(t);acts.append(a)
        heard.append(0<j<len(lanes[i]) and lanes[i][j-1][1]=='outside' and (s!='outside' or first))
        writing.append(s in ('quiet','pen'))
    meta=x.new_tensor(rows)
    x[torch.arange(n,device=x.device),16+torch.tensor(ix,device=x.device)]=1.
    x[:,28:30]=meta[:,1:3]
    b=meta[:,0].long()
    zero=state[1].new_zeros(n,l.net.d)
    # Keep the last completed signal through gaps and the whole draft.
    # The gate is learned separately at publications. Never peek at the
    # next teacher event to choose the signal during a gap.
    signal=torch.where(b.new_tensor(heard,dtype=torch.bool)[:,None],state[2].detach(),
                       page.get('signal',zero))
    page['signal']=signal
    intent=.35*signal*x.new_tensor(writing)[:,None]
    nxt,out=l.net(x,b,state,zero,b.new_zeros(n,1,dtype=torch.bool),intent,meta[:,3:4],gain)
    if hasattr(l,'decoder'):l.decoder.collect(page,nxt,out,features)
    if 'spot' in out:l.lexical.joint(page,j,nxt,out)
    if getattr(l,'lexical',None):l.lexical.collect(page,nxt,out)
    if max(target)>=0:
        scores=l.net.flow.scores(out['voice'],out['say'])
        l.add('token',F.cross_entropy(scores,b.new_tensor(target)))
    if max(acts)>=0:
        motor=out['motor'][:,[ACTIONS.index('compose'),ACTIONS.index('publish')]]
        l.add('writing',F.cross_entropy(motor,b.new_tensor(acts)))
    on=meta[:,4].bool()
    page['state']=tuple(torch.where(on.reshape(1,n,1) if i==0 else on.reshape(n,*([1]*(t.ndim-1))),t,old)
                        for i,(t,old)in enumerate(zip(nxt,state)))
    page['pos']+=1
    if page['pos']==page['end']:
        if hasattr(l,'decoder'):l.decoder.teach(page)
        if getattr(l,'lexical',None):l.lexical.page(page)
        l.token_page=None;l.study=0;l.passes+=1
        l.record('practice',kind='stream',pass_number=l.passes,left=0,examples=n,
                 tokens=sum(t>=0 for r in lanes for _,_,t,_,_ in r),
                 observed_targets=sum(t>=0 and s in INPUTS for r in lanes for _,s,t,_,_ in r),
                 quiet=sum(s=='quiet' and not first for r in lanes for _,s,_,_,first in r))
        print('Token practice complete ·',l.passes)
