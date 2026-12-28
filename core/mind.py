"""A pair of trainable recurrent stacks. No text, vocabulary or event log in recall."""
import torch
from torch import nn
from torch.nn import functional as F

ACTIONS = ('wait', 'reconsider', 'pace', 'compose', 'revise', 'publish',
           'discard', 'hold', 'resume', 'read', 'stage', 'check')
EDITS = ('blanks', 'distinct', 'questions', 'shortest')
REGIONS = 8

def norm(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)

class Trail(nn.Module):
    """Ordered H/C observations. The live lane owns its own checkpointed trail."""
    heads=4
    width=64
    def __init__(self,d,slots):
        super().__init__()
        self.enabled=True
        self.slots=slots
        self.encode=nn.Linear(3*d+1,self.width,bias=False)
        self.query=nn.Linear(3*d,self.width,bias=False)
        self.kv=nn.Linear(self.width,2*self.width,bias=False)
        self.decay=nn.Parameter(torch.tensor([-3.,-1.,.1,1.]))
        self.register_buffer('age',torch.arange(slots).float().log1p(),persistent=False)
        self.core=nn.Linear(self.width,d,bias=False)
        self.words=nn.Linear(self.width,192,bias=False)
        # Exact zero residuals at attachment. Both paths have to earn their influence.
        nn.init.zeros_(self.core.weight)
        nn.init.zeros_(self.words.weight)

    def blank(self):
        return self.encode.weight.new_zeros(1,self.slots,self.width+1)

    def forward(self,old,h,c,slow,word,source,observed):
        # Only the current observation is known. No estimated next token, future
        # words, draft string or contact transcript enters a slot.
        n=len(h)
        surface=norm(self.encode(torch.cat((h,c,12*word,source),1)))
        head=torch.cat((surface,source),1)
        bank=torch.where((observed>=0)[:,None,None],
                         torch.cat((head[:,None,:],old[:,:-1]),1),old)
        # The last coordinate is the signed channel, zero only in unused slots.
        # Quiet pulses query without aging the observations out.
        channel=bank[:,:,-1]
        valid=channel.ne(0)[:,None,:]
        q=self.query(torch.cat((h,c,slow),1)).view(n,self.heads,-1)
        k,v=self.kv(bank[:,:,:-1]).view(n,self.slots,2,self.heads,-1).unbind(2)
        logits=torch.einsum('bhd,bshd->bhs',norm(q),norm(k))/(q.shape[-1]**.5)
        logits=logits-F.softplus(self.decay)[:,None]*self.age
        w=logits.masked_fill(~valid,-1e4).softmax(-1)*valid
        read=torch.einsum('bhs,bshd->bhd',w,v).reshape(n,-1)
        if not self.enabled:read=torch.zeros_like(read)
        delta=self.core(read)
        spot=self.words(read).tanh()
        with torch.no_grad():
            mass=w.mean(1)
            stats=torch.stack((valid[:,0].sum(1),mass.argmax(1),mass[:,1:].sum(1),
                               (mass*(channel==1)).sum(1),(mass*((channel>0)&(channel<1))).sum(1),
                               delta.square().mean(1).sqrt(),spot.square().mean(1).sqrt()),1)
        return bank,delta,spot,stats

class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.gru = nn.GRUCell(d, d)

    def forward(self, x, prev):
        h = self.gru(norm(x) * self.scale, prev)
        return x + h, h

class RegionalContrast(nn.Module):
    """A batch of new connections. Only a departure from the usual mix fires."""
    def __init__(self, regions, center, scale, threshold, key, value):
        super().__init__()
        self.register_buffer('regions',regions)
        self.register_buffer('center',center)
        self.register_buffer('scale',scale)
        self.register_buffer('threshold',threshold)
        self.register_buffer('support',torch.zeros_like(scale))
        self.key=nn.Parameter(key)
        self.value=nn.Parameter(value)

    @staticmethod
    def strength(x, center, scale, threshold, key):
        projection=((x-center)*key).sum(-1)/scale
        return (F.relu(projection-threshold)-F.relu(-projection-threshold)).tanh()

    def forward(self, weights, gates):
        x=weights.index_select(1,self.regions)
        score=self.strength(x,self.center,self.scale,self.threshold,self.key)
        return score*gates.index_select(1,self.regions)


class Persistence(nn.Module):
    """One chamber's policy over a shared address space, with its own store."""
    def __init__(self,d):
        super().__init__()
        # The warm start is deterministic. Columns beyond the active state
        # describe local change, external signal, pen, and write eligibility.
        # They're inputs to a learned policy, never a hard mask on writing.
        weights=torch.zeros(3,REGIONS,d+4)
        weights[1,:,-4:]=torch.tensor([1.5,3.,1.5,1.])
        weights[2,:,-4:]=torch.tensor([1.,.5,.25,0.])
        self.policy=nn.Parameter(weights.flatten(0,1))
        self.offset=nn.Parameter(torch.tensor([0.,-5.,-7.]).repeat_interleave(REGIONS))
        self.share=nn.Parameter(torch.zeros(REGIONS,d))
        self.prior=nn.Parameter(torch.full((REGIONS,),-1.))

    def prime(self,previous,query,own,peer,gain):
        share=F.linear(previous,self.share,self.prior).sigmoid()
        q=query.unsqueeze(-1)
        local=(own@q).squeeze(-1)
        other=(peer@q).squeeze(-1)
        read=torch.lerp(local,other,share.unsqueeze(-1))
        # Bound the energy of the initial bias from the inherited matrix.
        read=read*torch.rsqrt(1+read.square().mean(-1,keepdim=True))*gain
        return read.flatten(1),share

    def forward(self,memory,previous,current,features,eligible,key,value,confidence,admission=None):
        change=1-F.cosine_similarity(current,previous).unsqueeze(-1)
        x=torch.cat((current,change,features[:,28:30].clamp_min(0),eligible),dim=-1)
        keep,put,drop=F.linear(x,self.policy,self.offset).chunk(3,dim=-1)
        gates=torch.stack((keep,put+F.logsigmoid(confidence),drop),-1).softmax(-1)
        if admission is not None:
            # Limit new writes at the same address while a message arrives.
            put,release=(gates[:,:,1:]*admission.unsqueeze(-1)).unbind(-1)
            gates=torch.stack((1.-put-release,put,release),-1)
        # A convex update on the addressed component. Keep its old value,
        # incorporate this one, or release toward zero. Other keys orthogonal
        # to this address survive, even on a long run of quiet pulses.
        addressed=(memory@key.unsqueeze(-1)).squeeze(-1)
        put,drop=gates[:,:,1:].unbind(-1)
        delta=put.unsqueeze(-1)*(value-addressed)-drop.unsqueeze(-1)*addressed
        return memory+delta.unsqueeze(-1)*key.unsqueeze(-2),gates,delta


class Thought(nn.Module):
    """Slow activity inside C. No strings, draft, answer flag or publication latch."""
    def __init__(self,d,cost):
        super().__init__()
        # Deterministic fork. Start at a spread of rates, then learn the
        # timescale, release and rate of mixing separately for each region.
        self.candidate=nn.Parameter(torch.cat((torch.eye(d),torch.eye(d)*.25),1))
        rates=torch.linspace(-2.,-6.,REGIONS)
        self.bias=nn.Parameter(torch.cat((rates,rates-2.,torch.full_like(rates,-2.5))))
        self.policy=nn.Parameter(torch.zeros(3*REGIONS,2*d+2))
        # Start near the inherited quiet motor prior. An addressed signal or
        # resumed intention can raise readiness. Neither is required.
        readiness=torch.zeros(1,2*d+2)
        readiness[0,-1]=cost/.35
        self.ready=nn.Parameter(readiness)
        self.rest=nn.Parameter(torch.tensor([-float(cost)]))

    def forward(self,previous,c,prior_c,intent):
        change=1-F.cosine_similarity(c,prior_c).unsqueeze(1)
        x=torch.cat((c,previous,change,intent.norm(dim=1,keepdim=True)/c.shape[1]**.5),1)
        put,release,read=F.linear(x,self.policy,self.bias).chunk(3,1)
        keep,put,release=torch.stack((torch.zeros_like(put),put,release),2).softmax(2).unbind(2)
        proposed=F.linear(x[:,:-2],self.candidate).tanh()
        def expand(a):return a.unsqueeze(2)
        def regions(a):return a.reshape(len(a),REGIONS,-1)
        new=(expand(keep)*regions(previous)+expand(put)*regions(proposed)).flatten(1)
        signal=(expand(read.sigmoid())*regions(new)).flatten(1)
        ready=F.linear(x,self.ready,self.rest)
        # The slow state advances even on quiet and echo pulses. Readout
        # is optional for each region. No decoding of private text.
        stats=torch.stack((put,release,read.sigmoid(),
                           regions(new-previous).square().mean(2).sqrt()),1).detach()
        # Keep the full signal for cognition. Expose a detached copy of
        # this exact opening context to the independent timing decision.
        return new,signal,ready,stats,x.detach()


class Pair(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.d, self.r = d, d // REGIONS
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        self.table = nn.Parameter(torch.randn(256, d) * .025)
        self.sense = lin(32, d)
        self.h = nn.ModuleList(Layer(d) for _ in range(4))
        self.c = nn.ModuleList(Layer(d) for _ in range(6))
        self.to_h, self.to_c = lin(d,d), lin(d,d)
        self.edges = nn.Parameter(torch.randn(REGIONS,32,2,self.r)*.25)
        self.bias = nn.Parameter(torch.zeros(REGIONS,32))
        self.gates = lin(d, 2*REGIONS)
        self.Q, self.K, self.V, self.W = lin(d,d), lin(d,d), lin(d,d), lin(d,REGIONS)
        self.sensor = lin(d,6)
        self.motor = lin(d,len(ACTIONS))
        self.aux = lin(d,8)
        self.edit = lin(d,len(EDITS))
        self.contrasts = nn.ModuleList()

    def contrast_read(self, weights, gates):
        activity=[]
        change=weights.new_zeros(len(weights),REGIONS,self.r)
        for block in self.contrasts:
            strength=block(weights,gates)
            activity.append(strength.detach())
            change=change.index_add(1,block.regions,strength.unsqueeze(-1)*block.value)
        return change,activity

    def reciprocal_read(self,previous,gate):
        """Use each grown H->C association backwards, with the same weights.

        A contrast has a 32-coordinate key in H association space and
        a 64-coordinate value in C. The sensory direction is the gradient
        of the contrast's projection through the regional softmax at its
        learned center. Positive scale factors drop out under normalization.
        """
        def join(attr):
            return torch.cat([getattr(block,attr) for block in self.contrasts])
        regions,center,key,value=map(join,('regions','center','key','value'))
        slope=center*(key-(center*key).sum(-1,keepdim=True))
        parents=self.edges[:,:,0].index_select(0,regions)
        direction=F.normalize(torch.bmm(slope[:,None],parents).squeeze(1),dim=1)
        # C retrieves the signed counterpart of the learned value. Scale
        # by the region's RMS for the dimensionless contrast threshold.
        c=norm(self.regions(previous)).index_select(1,regions)
        projection=(c*F.normalize(value,dim=1)).sum(-1)
        threshold=join('threshold')
        score=(F.relu(projection-threshold)-F.relu(-projection-threshold)).tanh()
        # Normalize the sum per region as new children join it. Respect
        # both the learned value norm and H's original receive gate.
        counts=value.new_zeros(REGIONS).index_add(0,regions,torch.ones_like(regions,dtype=value.dtype))
        gain=score*value.norm(dim=1)*counts.index_select(0,regions).rsqrt()
        signal=previous.new_zeros(len(c),REGIONS,self.r).index_add(
            1,regions,gain.unsqueeze(-1)*direction)
        return (signal*gate.sigmoid().unsqueeze(-1)).flatten(1),score

    def blank(self, b):
        zero = self.table.new_zeros
        state=(zero(len(self.h)+len(self.c),b,self.d),zero(b,self.d),zero(b,self.d),zero(b,REGIONS,self.r,self.r))
        if hasattr(self,'persistent'):state=state+(torch.zeros_like(state[3]),zero(b,self.d))
        return state+(zero(b,self.d),) if hasattr(self,'thought') else state

    def regions(self, x):
        return x.reshape(-1,REGIONS,self.r)

    def association(self, x, gate, side):
        keys,values = self.edges.unbind(2)
        if side:
            values,keys = keys,values
        scores = torch.einsum('brd,rnd->brn', self.regions(x), keys)
        weights = (scores / self.r**.5 + self.bias).softmax(-1)
        v = torch.einsum('brn,rnd->brd', weights, values)
        return (gate.sigmoid().unsqueeze(-1)*v).flatten(1), weights

    def forward(self, features, observed, state, anchor, use_anchor, recalled_intent,
                eligible, recall_gain, lexical=None, *, verbal=True, concept=None):
        prev, prior_c, prior_z, mem = state[:4]
        dual=hasattr(self,'persistent')
        if dual:
            other,prior_h=state[4:6]
            ph,pc=self.persistent
            def query(active):
                return F.normalize(self.regions(self.Q(active)),dim=-1)
            def commit(policy,store,before,active,admission=None):
                src=torch.where(use_anchor,anchor,before)
                key=F.normalize(self.regions(self.K(src)),dim=-1)
                return policy(store,before,active,features,eligible,key,
                              self.regions(self.V(active)),self.W(active),admission)
            # Both reads precede the new observation. A write in either
            # chamber only becomes visible to reads on the next pulse.
            hr,hshare=ph.prime(prior_h,query(prior_h),mem,other,recall_gain)
            cr,cshare=pc.prime(prior_c,query(prior_c),other,mem,recall_gain)
        fresh = self.sense(features)
        # Embeddings are observations in H. There is no separate prompt in C.
        flow=getattr(self,'flow',None)
        table=self.table if flow is None else torch.cat((self.table,flow.embedding))
        word = table[observed.clamp_min(0)] * (observed>=0)[:,None]
        h = fresh + 12*word + .4*self.to_h(prior_c)
        if lexical is not None:h=h+lexical
        if concept is not None:
            mix,source=concept
            # Read both ends of exactly the same regional edges. No text
            # decoder or suggested action is involved in either projection.
            address=mix-mix.mean(-1,keepdim=True)
            pair=torch.einsum('rn,rnsd->srd',address,self.edges).flatten(1)
            sensory,expressive=F.normalize(pair,dim=1)*(.04*self.d**.5)
            sensory=sensory+source*self.sense.weight[:,28]
            h=torch.cat((h[:1]+sensory,h[1:]),0)
        if dual:h=h+.35*hr
        hs = []
        reciprocal=None
        for i,layer in enumerate(self.h):
            h,u = layer(h, prev[i])
            hs.append(u)
            if i==1:
                x = norm(h + prior_c)
                if not dual:
                    q = F.normalize(self.regions(self.Q(x)), dim=-1)
                    read = (mem @ q.unsqueeze(-1)).squeeze(-1).flatten(1)*recall_gain
                gh,gc = self.gates(x).chunk(2, -1)
                rev, back = self.association(prior_c, gh, 1)
                if getattr(self,'reciprocal',False) and self.contrasts:
                    returning,scores=self.reciprocal_read(prior_c,gh)
                    with torch.no_grad():
                        reciprocal=torch.stack((scores.ne(0).sum(1),returning.square().mean(1).sqrt(),
                            rev.square().mean(1).sqrt()),dim=1)
                    rev=rev+returning
                h = h + rev if dual else h + rev + .35*read
        h = norm(h)
        slow=hasattr(self,'thought')
        if dual:hm,hg,hd=commit(ph,mem,prior_h,h)
        c = self.to_c(h)
        admission=None
        if flow is not None:
            c,admission=flow.prime(prior_c,state[6],h,c,features,observed)
        private=None
        if verbal and flow is not None and getattr(flow,'inner',False):
            from native import inner
            private=inner(flow,table,prior_c,observed,features,admission)
            c=c+private
        c=c+recalled_intent
        if dual:c=c+.35*cr
        if slow:c=c+.1*state[6]
        activity=[]
        for i,layer in enumerate(self.c):
            c,u = layer(c,prev[i+len(self.h)])
            hs.append(u)
            if i==2:
                fwd, out = self.association(h, gc, 0)
                if self.contrasts:
                    delta,activity=self.contrast_read(out,gc.sigmoid())
                    fwd=fwd+delta.flatten(1)
                c = c + fwd if dual else c + fwd + .35*read
        if hasattr(self,'attention'):
            bank,delta_c,spot,focus=self.attention(
                state[7],h,norm(c),state[6],word,features[:,28:29],observed)
            c=c+delta_c
        c = norm(c)
        if concept is not None:
            c=torch.cat((c[:1]+expressive,c[1:]),0)
        z = norm(h+c)
        aux = self.aux(c)
        info={}
        if concept is not None:
            # Exact direct summand at the linear motor head. Other recurrent
            # effects and the subsequent stochastic choice are separate.
            with torch.no_grad():
                info['concept_motor']=F.linear(expressive[None],self.motor.weight)
                info['concept_norms']=torch.stack((sensory.norm(),expressive.norm()))[None]
        if reciprocal is not None:
            info['reciprocal']=torch.cat((reciprocal,delta.detach().square().mean((1,2)).sqrt()[:,None]),1)
        if dual:
            cm,cg,cd=commit(pc,other,prior_c,c,admission)
            if admission is not None:
                info['continuity']=torch.stack((admission.mean(1),
                    F.cosine_similarity(prior_c,c),F.cosine_similarity(state[6],c)),1).detach()
            new=torch.stack(hs),c,z,hm,cm,h
            # Diagnostics only. No combined M is fed back into the model.
            read=torch.cat((hr,cr),1)
            w=torch.cat((hg[:,:,1],cg[:,:,1]),1)
            def stats(gates,share,prime,change):
                with torch.no_grad():
                    return torch.cat((gates.mean(1),share.mean(1,keepdim=True),
                                      prime.square().mean(1,keepdim=True).sqrt(),
                                      change.square().mean((1,2)).sqrt()[:,None]/self.r**.5),1)
            info['persistence']=torch.stack((stats(hg,hshare,hr,hd),stats(cg,cshare,cr,cd)),1)
        else:
            src = torch.where(use_anchor, anchor, prior_z)
            k = F.normalize(self.regions(self.K(src)), dim=-1)
            v = self.regions(self.V(z))
            err = v - (mem @ k.unsqueeze(-1)).squeeze(-1)
            w = self.W(z).sigmoid()*eligible*aux[:,1:2].sigmoid()
            M = mem + (w.unsqueeze(-1)*err).unsqueeze(-1)*k.unsqueeze(-2)
            new = torch.stack(hs), c, z, M
        voice=c
        if slow:
            latent,readout,ready,stats,frame=self.thought(state[6],c,prior_c,recalled_intent)
            new=new+(latent,)
            voice=c+readout
            info.update(readiness=ready,thought_stats=stats,ready_frame=frame)
        if hasattr(self,'attention'):
            new=new+(bank,)
            info.update(spot=spot,focus=focus)
        if flow is not None:info['voice']=voice
        if private is not None:
            info['inner_rms']=private.detach().square().mean(1).sqrt()
        # A perceptual pulse retains all recurrent writes, both motor readouts
        # and both recall directions, without a projection over the alphabet.
        if verbal:
            info.update(hear=F.linear(h,self.table),say=F.linear(voice,self.table))
        return new, dict(sensor=self.sensor(h), motor=self.motor(voice), aux=aux,
                         edit=self.edit(c), read=read, write=w,
                         route=(back+out)*.5, activity=activity,
                         # Exact coefficients used to mix the forward edge values.
                         forward_mix=out.detach()*gc.detach().sigmoid().unsqueeze(-1),**info)
