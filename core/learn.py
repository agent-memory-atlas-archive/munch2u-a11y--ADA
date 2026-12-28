"""One live lane, optional parallel handwriting practice from original local prose."""
import torch
from torch.nn import functional as F
from mind import ACTIONS, EDITS, Pair, RegionalContrast, Persistence, Thought, Layer
from balance import pace_target

def cat(a,b):
    return tuple(torch.cat((x,y),dim=int(i==0)) for i,(x,y) in enumerate(zip(a,b)))

def parted(state,live):
    s=slice(None,1) if live else slice(1,None)
    return tuple(t[:,s] if i==0 else t[s] for i,t in enumerate(state))

def detached(seq):
    return tuple(t.detach() for t in seq)

def rms(t):
    return t.detach().square().mean().sqrt().item()

class Learner:
    def __init__(self,cfg,saved,record):
        self.cfg,self.record=cfg,record
        self.device='cpu' if cfg.init else 'cuda'
        self.net=Pair(cfg.width).to(self.device)
        self.optim=torch.optim.AdamW(self.net.parameters(),lr=cfg.lr,weight_decay=.002,fused=True)
        self.words=[]  # The release never loads optional lessons at startup.
        self.word_lesson=None
        self.study=0
        self.pos=0
        self.passes=0
        self.steps=0
        self.updates=0
        self.state=self.net.blank(1)
        self.lanes=None
        self.feedback=None
        self.support=torch.zeros_like(self.net.bias)
        self.persistence_group=None
        self.thought_group=None
        self.flow_group=None
        self.attention_group=None
        self.control_group=None
        self.verbal=True
        self.token_page=saved.get('token_page') if saved else None
        self.depth_group=None
        self.language=None
        if saved:
            # Recreate the original Adam groups in order, without drawing random
            # weights or changing the parameter indices of the first group.
            i=0
            for index in range(1,len(saved['adam']['param_groups'])):
                if index==saved.get('control_group'):
                    self.attach_control()
                    continue
                if index==saved.get('attention_group'):
                    self.attach_attention()
                    continue
                if index==saved.get('flow_group'):
                    self.attach_flow()
                    continue
                if index==saved.get('depth_group'):
                    self.deepen()
                    continue
                if index==saved.get('thought_group'):
                    self.attach_thought()
                    continue
                if index==saved.get('persistence_group'):
                    self.attach_persistence()
                    continue
                self.attach_contrasts(*(saved['weights'][f'contrasts.{i}.{field}']
                    for field in ('regions','center','scale','threshold','key','value')))
                i+=1
            self.net.load_state_dict(saved['weights'],strict=True)
            self.optim.load_state_dict(saved['adam'])
            self.state=saved['state']
            if len(self.state)!=(8 if self.attention_group is not None else 7 if self.thought_group is not None else 6 if self.persistence_group is not None else 4):
                raise ValueError('Saved recurrent layout does not match the optimizer')
            if self.attention_group is not None and self.state[7].shape!=self.net.attention.blank().shape:
                raise ValueError('Saved observation trail shape disagrees with manifest')
            if len(self.state[0])!=len(self.net.h)+len(self.net.c):
                raise ValueError('Recurrent depth does not match state')
            if self.depth_group is not None:
                from language_graph import LanguageGraph
                self.language=LanguageGraph(saved['language'],self.device)
            self.support=saved['support']
            self.lanes=saved['lanes']
            self.feedback=saved['feedback']
            self.word_lesson=saved.get('word_lesson')
            for k in ('study','pos','passes','steps','updates'):
                setattr(self,k,saved[k])
            torch.set_rng_state(saved['rng'].cpu())
            if saved['gpu_rng'] is not None:
                torch.cuda.set_rng_state(saved['gpu_rng'].cpu())
        else:
            # Assemble the same stack in optimizer group order. No inherited
            # observations, optimizer moments, fitted gates or contrast blocks.
            self.attach_persistence()
            self.attach_thought()
            self.expand()
            self.attach_flow()
            self.attach_attention()
            self.attach_control()
            self.state=(*self.net.blank(1),self.net.attention.blank())
        self.start_window()

    def attach_control(self):
        from expression_control import ExpressionControl
        if self.control_group is not None:raise ValueError('Duplicate expression control')
        self.net.expression_control=ExpressionControl(self.net.d).to(self.device)
        self.control_group=len(self.optim.param_groups)
        self.optim.add_param_group(dict(params=list(self.net.expression_control.parameters()),lr=.001))

    def attach_attention(self):
        from mind import Trail
        if self.attention_group is not None:raise ValueError('Duplicate observation trail')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.cfg.seed)
            self.net.attention=Trail(self.net.d,self.cfg.attention_slots).to(self.device)
        self.attention_group=len(self.optim.param_groups)
        self.optim.add_param_group(dict(params=list(self.net.attention.parameters()),lr=.001))

    def attach_flow(self):
        from flow import Flow
        if self.flow_group is not None:raise ValueError('Duplicate speaker')
        with torch.random.fork_rng(devices=[] if self.device=='cpu' else [0]):
            self.net.flow=Flow(self.net.table).to(self.device)
        self.flow_group=len(self.optim.param_groups)
        # New embeddings and gate start without Adam moments.
        self.optim.add_param_group(dict(params=list(self.net.flow.parameters()),lr=.001))

    def deepen(self):
        if self.thought_group is None or self.depth_group is not None:
            raise ValueError('Expansion requires the ten-layer thought learner')
        # Append one optimizer group, never reindex the old parameters.
        # With zero initial h and zero GRU candidate input, every new
        # residual is zero at birth. Its candidate can learn immediately.
        extra=[]
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            for layers,n in ((self.net.h,4),(self.net.c,6)):
                for _ in range(n):
                    layer=Layer(self.net.d)
                    layer.gru.weight_ih.chunk(3)[2].zero_()
                    layer.gru.bias_ih.chunk(3)[2].zero_()
                    layer.gru.bias_hh.chunk(3)[2].zero_()
                    layers.append(layer.to(self.device))
                    extra.extend(layer.parameters())
        self.depth_group=len(self.optim.param_groups)
        self.optim.add_param_group(dict(params=extra,lr=self.optim.param_groups[0]['lr']))

    def expand(self):
        from language_graph import LanguageGraph
        self.deepen()
        h,c=self.state[0].split((4,6))
        rows=torch.cat((h,torch.zeros_like(h),c,torch.zeros_like(c)))
        self.state=(rows,*self.state[1:])
        self.language=LanguageGraph(None,self.device)

    def attach_thought(self):
        if self.persistence_group is None or self.thought_group is not None:
            raise ValueError('Expected a split learner without a developing thought state')
        self.thought_group=len(self.optim.param_groups)
        self.net.thought=Thought(self.net.d,self.cfg.expect_cost).to(self.device)
        self.optim.add_param_group(dict(params=list(self.net.thought.parameters()),
                                        lr=self.optim.param_groups[0]['lr']))

    def attach_persistence(self):
        if self.persistence_group is not None:
            raise ValueError('Already using separate stores')
        self.persistence_group=len(self.optim.param_groups)
        self.net.persistent=torch.nn.ModuleList(
            Persistence(self.net.d) for _ in range(2)).to(self.device)
        self.optim.add_param_group(dict(params=list(self.net.persistent.parameters()),
                                        lr=self.optim.param_groups[0]['lr']))

    @torch.no_grad()
    def split_memory(self):
        # The old state retained z=norm(h+c), not h. Recover an initial
        # direction using the equal-length h and c; cache exact h thereafter.
        prev,c,z,memory=self.state
        direction=F.normalize(z,dim=-1)
        h=2*(c*direction).sum(-1,keepdim=True)*direction-c
        self.attach_persistence()
        self.state=prev,c,z,memory,memory.clone(),h

    def attach_contrasts(self,*tensors):
        block=RegionalContrast(*tensors).to(self.device)
        self.net.contrasts.append(block)
        self.optim.add_param_group(dict(params=list(block.parameters()),
                                        lr=self.optim.param_groups[0]['lr']))

    def export(self):
        snapshot=dict(weights=self.net.state_dict(),adam=self.optim.state_dict(),state=self.state,
                    support=self.support,feedback=self.feedback,lanes=self.lanes,
                    study=self.study,pos=self.pos,passes=self.passes,steps=self.steps,updates=self.updates,
                    rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state() if self.steps else None)
        if self.word_lesson is not None:
            snapshot['word_lesson']=self.word_lesson
        if self.persistence_group is not None:
            snapshot['persistence_group']=self.persistence_group
        if self.thought_group is not None:snapshot['thought_group']=self.thought_group
        if self.depth_group is not None:
            snapshot.update(depth_group=self.depth_group,language=self.language.state)
        if self.flow_group is not None:snapshot['flow_group']=self.flow_group
        if self.attention_group is not None:snapshot['attention_group']=self.attention_group
        if self.control_group is not None:snapshot['control_group']=self.control_group
        if self.token_page is not None:snapshot['token_page']=self.token_page
        return snapshot

    def unpack(self,token):
        if token<256:return bytes([token])
        return self.net.flow.codec.forms[token]

    def practice_words(self,text):
        if self.study:
            raise ValueError('Finish the current practice first')
        phrases=[row.strip().encode() for row in text.split('|')]
        if not all(phrases):
            raise ValueError('Give a word or phrase on each side of |')
        self.word_lesson=phrases
        self.study=1
        return f'Queued one spelling and reading pass · {len(phrases)} forms'

    def start_window(self):
        self.losses={}
        self.returns=[]
        self.count=0
        self.pred=None
        self.hearing=None
        self.pending_pace=None

    def add(self,name,value):
        self.losses.setdefault(name,[]).append(value)

    def target(self,logits,label):
        return -logits[0].log_softmax(-1)[label]

    def advance(self,features,byte,source,fresh,anchor,intent,eligible,gain):
        # All practice lanes use the same full forward and optimizer as the live lane.
        # Begin a writing lesson at a real opportunity to start a new draft.
        # The lanes inherit a detached snapshot, never write into the live history,
        # and see the same instrument channels as the writer. Only lane 0 gets
        # credit for predicting hardware or determining the actual action.
        state=self.state
        feats=[features]
        obs=[byte]
        eligibility=[eligible]
        start=self.pos
        practicing = self.study and self.token_page is None and (start or (source=='quiet' and not features[29]))
        if practicing:
            words=self.word_lesson or self.words
            longest=max(map(len,words))
            kind='words' if self.word_lesson else 'primer'
            if self.lanes is None:
                n=len(words)
                self.lanes=tuple(t.detach().expand(-1,n,-1) if i==0 else
                                 t.detach().expand(n,*t.shape[1:])
                                 for i,t in enumerate(self.state))
                self.record('practice_start',next_step=self.steps+1,pass_number=self.passes+1,kind=kind)
            state=cat(state,self.lanes)
            for line in words:
                prev=line[start-1] if 0<start<=len(line) else -1
                feats.append(features if not start else
                             features[:16]+[0.,0.,0.,1.]+[0.]*8+[-.5,1.]+features[30:])
                obs.append(prev)
                eligibility.append(eligible if not start else 0.)
        x=torch.tensor(feats,device='cuda',dtype=torch.float32)
        b=torch.tensor(obs,device='cuda')
        yes=torch.tensor(eligibility,device='cuda').view(-1,1)
        latch=x.new_zeros((len(feats),1),dtype=torch.bool)
        copied=len(feats) if not start else 1
        latch[:copied]=anchor is not None
        def live_only(t):
            z=x.new_zeros(len(feats),self.net.d)
            if t is not None:
                z[:copied]=t
            return z
        lexical=None
        if self.language is not None:
            raw=self.net.flow.codec.forms[byte] if byte>=256 else (byte,)
            for observed in raw:
                matched=self.language.listen(source,observed)
                if matched is None:continue
                node,signal=matched
                lexical=x.new_zeros(len(feats),self.net.d)
                lexical[0]=signal
                self.record('form_read',source=source,node=node,at=self.steps+1)
        activation=self.gravity.concepts.take()
        result,p=self.net(x,b,state,live_only(anchor),latch,live_only(intent),yes,gain,lexical,
                          verbal=self.verbal,concept=activation[:2] if activation else None)
        if activation:
            self.record('concept_read',at=self.steps+1,origins=activation[2],
                        norms=p.pop('concept_norms')[0].tolist(),
                        motor_component=p.pop('concept_motor')[0].tolist())
        if practicing:
            self.lanes=parted(result,False)
            self.state=parted(result,True)
            targets=torch.tensor([s[start] if start<len(s) else -100 for s in words],device='cuda')
            if start<longest:
                self.add('spelling',F.cross_entropy(p['say'][1:],targets))
                self.add('reading',F.cross_entropy(p['hear'][1:],targets))
            # A name for something in the current scene carries no instruction
            # to compose, continue, publish, or perform any other motor act.
            if start and kind=='primer':
                acts=torch.tensor([3 if start<len(s) else (5 if start==len(s) else -100)
                                   for s in words],device='cuda')
                self.add('writing',F.cross_entropy(p['motor'][1:],acts))
            self.pos+=1
            if self.pos>=longest+int(kind=='primer'):
                self.lanes=None
                self.pos=0
                self.passes+=1
                self.study-=1
                self.word_lesson=None
                self.record('practice',pass_number=self.passes,left=self.study,bytes=sum(map(len,words)),kind=kind)
                if not self.study:
                    print('Word practice complete ·' if kind=='words' else 'Handwriting practice complete ·',
                          self.passes,'passes overall')
        else:
            self.state=result
        if self.token_page is not None and (self.token_page['state'] is not None or source=='quiet'):
            if self.token_page.get('native'):
                from native import practice
            else:
                from flow import practice
            practice(self,features,gain)
        self.steps+=1
        self.count+=1
        activity=p.pop('activity')
        p={k:t[:1] for k,t in p.items()}
        if fresh:
            if self.pred is not None:
                self.add('forecast',F.smooth_l1_loss(self.pred,x[:1,:6],beta=.12))
            self.pred=p['sensor']
            if self.pending_pace is not None:
                # Continuous safe pace control, with a separate hard stop in the host.
                load=x[0,2]
                warmth=x[0,1]
                self.add('pace',(self.pending_pace-pace_target(warmth,load)).square())
                self.pending_pace=None
        if source in ('outside','file','preview','offer','overheard') and byte>=0:
            if self.hearing is not None and self.hearing[0]==source:
                self.add('observed',self.target(self.hearing[1],byte))
            # Infer the next observed token with the same readout as speech.
            scores=self.net.flow.scores(p['voice'],p['say'])[:,:256]
            self.hearing=(source,scores)
        elif source!='quiet':
            self.hearing=None
        if eligible and not getattr(self.cfg,'preview',False):
            self.support.add_(p['route'][0].detach(),alpha=float(eligible))
            for block,strength in zip(self.net.contrasts,activity,strict=True):
                block.support.add_(strength[0].abs(),alpha=float(eligible))
        return p

    def teach(self,p,index,edit=None,byte=None):
        self.add('demonstration',self.target(p['motor'],index))
        if edit is not None:
            self.add('operator_edit',self.target(p['edit'],EDITS.index(edit)))
        if byte is not None:
            self.add('letter',self.target(p['say'],byte))

    def mark(self,score):
        if not self.feedback:
            return None
        f=self.feedback
        c=f['latent']
        value=self.net.aux(c)[0,2].tanh()
        policy=-self.target(self.net.motor(c),f['action'])
        if f['edit'] is not None:
            policy=policy-self.target(self.net.edit(c),EDITS.index(f['edit']))
        self.add('reaction',(value-score).square()-(score-value.detach())*policy)
        self.feedback=None
        return f['step']

    def remember_action(self,index,edit):
        self.feedback=dict(latent=self.state[1],action=index,edit=edit,step=self.steps)

    @torch.no_grad()
    def sample_association(self,trace):
        # Compare the same key before and after the reply, even if K learns
        # while the bytes are arriving.
        if 'key' not in trace:
            trace['key']=F.normalize(self.net.regions(self.net.K(trace['anchor'])),dim=-1)
        key=trace['key'].unsqueeze(-1)
        before=self.state[3]@key
        if self.persistence_group is not None:
            # One consolidation trace for the shared graph. Both private
            # stores keep their own values and never receive this average.
            before=.5*(before+self.state[4]@key)
        return before.squeeze(-1)

    @torch.no_grad()
    def consolidate(self,traces,*,online=False):
        # Fit one small residual to the change actually written to fast recall.
        # The input is the gated mixture used *at* the referenced event. A
        # batch update treats brief and long replies as one observation each.
        mix=torch.cat([item['mix'] for item in traces])
        target=.35*torch.cat([item['change'] for item in traces])
        # One normalized least-mean-squares step per region. Total mixture
        # mass bounds the squared spectral norm and avoids amplifying weak gates.
        mass=mix.sum((0,2)).clamp_min(1.)
        step=torch.einsum('brn,brd->rnd',mix,target)/mass[:,None,None]
        step*=self.plasticity().unsqueeze(-1)
        if online:step/=self.cfg.unroll
        values=self.net.edges[:,:,1,:]
        updated=values+step
        applied=updated-values
        residual=target-torch.einsum('brn,rnd->brd',mix,applied)
        if not torch.isfinite(updated).all():raise ValueError('Nonfinite associative update')
        if not rms(residual)<rms(target):
            if online:return dict(applied=False,before_rms=rms(target),after_rms=rms(residual))
            raise ValueError('No improvement on the retained numerical traces. Parent preserved.')
        values.copy_(updated)
        return dict(exchanges=len(traces),references=[x['point'] for x in traces],
                    trace_bytes=sum(t.numel()*t.element_size() for t in (mix,target)),
                    before_rms=rms(target),after_rms=rms(residual),applied_rms=rms(applied))

    def plasticity(self,support=None):
        support=self.support if support is None else support
        return .12+.88/(1+support/64).sqrt()

    @torch.no_grad()
    def develop(self,traces,boundary):
        """Compare two actual intervals. Fit local differences, ignoring the common shift."""
        unique={t['point']:t for t in traces}
        groups=[[k for k in unique if (k>boundary)==recent] for recent in (False,True)]
        info=dict(intervals=groups,added=0,regions=[])
        # Contrasts need distinct points in each interval. Readdressing an act
        # cannot make it count as a second encounter.
        if min(map(len,groups))<2:
            return dict(info,reason='awaiting separate experiences')
        rows=[unique[k] for group in groups for k in group]
        mix=torch.cat([t['mix'] for t in rows])
        gates=mix.sum(-1)
        weights=mix/gates.clamp_min(1e-12).unsqueeze(-1)
        prior,_=self.net.contrast_read(weights,gates)
        # Estimate how much of the fast-recall change remains unrepresented.
        change=.35*torch.cat([t['change'] for t in rows])-prior
        x=weights.cpu().double()
        gate=gates.cpu().double()
        n=len(groups[0])
        a,b=change.cpu().double().split(list(map(len,groups)))
        y=torch.cat([a-a.mean(0),b-b.mean(0)])
        values=self.net.edges[:,:,1,:].cpu().double()
        base=torch.einsum('brn,rnd->brd',x,values)

        def fit(sel):
            center=x[sel].mean(0)
            dx=x[sel]-center
            # One direction of shared variation per region. No word, action
            # label, terminal log or instructor target enters the fit.
            cov=torch.einsum('brn,brd->rnd',dx,y[sel])
            u,_,_=torch.linalg.svd(cov,full_matrices=False)
            key=u[:,:,0]
            proj=(dx*key).sum(-1)
            scale=proj.square().mean(0).sqrt().clamp_min(1e-12)
            threshold=(proj.abs()/scale).median(0).values
            score=gate*RegionalContrast.strength(x,center,scale,threshold,key)
            value=torch.einsum('br,brd->rd',score[sel],y[sel])
            value/=score[sel].square().sum(0).clamp_min(1e-12).unsqueeze(-1)
            # Bound birth magnitude by the region's existing level of output.
            energy=base[sel].square().sum(-1).mean(0).sqrt()
            value*=(energy/value.norm(dim=-1).clamp_min(1e-12)).clamp_max(1)[:,None]
            errors=y-score.unsqueeze(-1)*value
            gains=(y.square()-errors.square()).sum(-1)
            return (center,scale,threshold,key,value),gains

        first,last=slice(None,n),slice(n,None)
        earlier=fit(first)[1][last]
        later=fit(last)[1][first]
        fields,joint=fit(slice(None))
        # Require transfer in both directions even after removing the most
        # helpful held-out point. A lone surprising event cannot cause growth.
        margin=torch.stack([g.sum(0)-g.max(0).values for g in (earlier,later)])
        promote=(margin>0).all(0) & (joint[first].sum(0)>0) & (joint[last].sum(0)>0)
        chosen=promote.nonzero().flatten()
        info.update(margins=margin.tolist(),regions=chosen.tolist())
        if not len(chosen):
            return dict(info,reason='no recurring contrast')
        self.attach_contrasts(chosen,*(t[chosen].float() for t in fields))
        block=self.net.contrasts[-1]
        return dict(info,reason='recurring contrast',added=sum(p.numel() for p in block.parameters()))

    def finish(self,force=False):
        if not force and self.count < self.cfg.unroll:
            return
        if not self.count:
            return
        if self.losses and not getattr(self.cfg,'preview',False):
            means={k:torch.stack(v).mean() for k,v in self.losses.items()}
            weights={'reading':.45,'writing':.35,'observed':.5,'forecast':.5,
                     'express':.35,'demonstration':1.,'reaction':.25,'pace':.25}
            loss=sum(weights.get(k,1.)*v for k,v in means.items())
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            # Keep the original pre-Adam rule for earlier histories. On the new
            # branch the multiplier acts on the realized step, after normalization.
            plastic=self.plasticity()
            if self.cfg.maturing_edges:
                before=(self.net.edges.detach().clone(),self.net.bias.detach().clone())
                growing=[(p,p.detach().clone(),self.plasticity(b.support)[:,None])
                         for b in self.net.contrasts for p in (b.key,b.value)]
            elif self.net.edges.grad is not None:
                self.net.edges.grad.mul_(plastic[:,:,None,None])
                self.net.bias.grad.mul_(plastic)
            scale=torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
            trace={name:rms(w.grad) for name,w in self.net.named_parameters()
                   if w.grad is not None and (name.startswith(('persistent.','thought.','flow.','attention.','expression_control.')) or name in (
                    'edges','K.weight','V.weight','Q.weight','W.weight',
                    'h.0.gru.weight_ih','h.7.gru.weight_ih','c.11.gru.weight_ih','c.5.gru.weight_ih','motor.weight','table','edit.weight'))}
            self.optim.step()
            details={}
            if self.cfg.maturing_edges:
                details['edge_step']=self.apply_support(before,plastic)
                if growing:
                    with torch.no_grad():
                        for param,old,multiplier in growing:
                            param.copy_(old+multiplier*(param-old))
                    details['contrast_steps']=[rms(p-old) for p,old,_ in growing]
            self.updates+=1
            self.record('update',number=self.updates,events=self.count,grad_norm=float(scale),grads=trace,
                        losses={k:float(v.detach()) for k,v in means.items()},**details)
        # Only after backpropagation may we change shared edge values in place.
        if self.returns and not self.cfg.preview:
            result=self.consolidate(self.returns,online=True)
            self.record('turn_learning',origins=[t['point'] for t in self.returns],
                        channels=[t['channel'] for t in self.returns],**result)
        if self.token_page is not None and self.token_page['state'] is not None:
            self.token_page['state']=detached(self.token_page['state'])
        self.state=detached(self.state)
        if self.feedback:
            self.feedback['latent']=self.feedback['latent'].detach()
        if self.lanes is not None:
            self.lanes=detached(self.lanes)
        self.start_window()

    @torch.no_grad()
    def apply_support(self,before,plastic):
        # One coefficient per association, shared by both directions and bias.
        # Adam's moments continue uninterrupted. The temporary copy is just the
        # graph, not the recurrent state, associative memory or other weights.
        report=dict(minimum=plastic.min().item(),maximum=plastic.max().item())
        for label,tensor,old,scale in (
            ('edges',self.net.edges,before[0],plastic[:,:,None,None]),
            ('bias',self.net.bias,before[1],plastic)):
            proposed=tensor-old
            target=scale*proposed
            tensor.copy_(old+target)
            applied=tensor-old
            report[label]=dict(proposed_rms=rms(proposed),applied_rms=rms(applied),
                               max_roundoff=(applied-target).abs().max().item())
        return report
