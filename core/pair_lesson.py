"""Optional, private reading and reply practice on the ordinary pulsed learner."""
import json

import torch
import torch.nn.functional as F

from grounding import GroundedLearner
from learn import detached
from mind import ACTIONS
from scene import SceneStudio

HELP = """
:pairs [["observed writing","possible reply"], ...]   One private reading pass.
:compare  Same format. Compare adjacent examples where their replies first differ.
:contrast Also practice choosing the relevant continuation at that difference.
:follow [quiet_pulses, [["earlier line","question","clarification"], ...]]
        Practice a clarification after writing and sensing the earlier line.
        Each adjacent pair changes either the earlier line or the question.
On a developing thought branch, an empty question in :follow means
continue privately after the gap without receiving a new message.
Both retain the usual private spelling and finishing practice.
:mend [["cue","unfinished draft","intended line"], ...]   Joint branches only.
No example enters the inbox, writes to the live draft or calls a tool.
"""

def edit_path(rough,answer):
    # Each private row follows the actual compose, revise and publish motor
    # timing. The rough suffix is observed but never a positive spelling target.
    shared=0
    for a,b in zip(rough,answer):
        if a!=b:break
        shared+=1
    steps=[]
    prev=ACTIONS.index('wait')
    observed=-1
    draft=bytearray()
    def step(action,pos,byte=-1):
        nonlocal prev,observed
        steps.append((prev,observed,bool(draft),action,pos))
        prev=ACTIONS.index(action)
        observed=byte
        if action=='compose':draft.append(byte)
        if action=='revise':draft.pop()
    for i,b in enumerate(rough):step('compose',i if i<shared else -1,b)
    while len(draft)>shared:step('revise',-1)
    for i in range(shared,len(answer)):step('compose',i,answer[i])
    step('publish',-1)
    assert draft==answer
    return steps


class ReadingLearner(GroundedLearner):
    def __init__(self, cfg, saved, record):
        super().__init__(cfg, saved, record)
        self.expression=None
        if getattr(cfg,'joint_forms',False):
            from expression import Expression
            self.expression=Expression(self.language)
        self.pairs = saved.get('pairs') if saved else None
        if self.pairs is not None and (self.study != 1 or self.lanes is not None or self.lesson):
            raise ValueError('Conflicting saved practice')

    def export(self):
        data = super().export()
        if self.pairs is not None:
            data['pairs'] = self.pairs
        return data

    def begin_pairs(self, text, exercise='pairs'):
        if self.study or self.lesson:
            raise ValueError('Finish the current practice first')
        rows = json.loads(text)
        following=exercise=='follow'
        editing=exercise=='mend'
        if editing and self.expression is None:raise ValueError('Editing needs joint forms')
        if following:
            if not (isinstance(rows,list) and len(rows)==2 and type(rows[0]) is int and rows[0]>=0):
                raise ValueError(HELP)
            gap,rows=rows
        if not isinstance(rows,list) or not rows or not all(
            isinstance(row,list) and len(row)==(3 if following or editing else 2) and all(
                isinstance(line,str) and line.isprintable() and
                (line.strip() or (following and self.thought_group is not None and i==1 and line==''))
                for i,line in enumerate(row))
            for row in rows):
            raise ValueError(HELP)
        cues = [(row[0 if editing else -2]+'\n').encode() if row[0 if editing else -2] else b'' for row in rows]
        replies = [row[-1].encode() for row in rows]
        differences = {}
        if exercise in ('compare','contrast','follow'):
            if len(rows)%2:
                raise ValueError('Give two exchanges per comparison')
            for i in range(0,len(rows),2):
                # Until this point the two learners see exactly the same
                # reply prefix. Only the observations differ between them.
                j=next((k for k,(x,y) in enumerate(zip(replies[i],replies[i+1])) if x!=y),None)
                if following and sum(a!=b for a,b in zip(rows[i][:-1],rows[i+1][:-1]))!=1:
                    raise ValueError('Change only the earlier line or only the question in a follow-up pair')
                if j is None or rows[i][:-1]==rows[i+1][:-1]:
                    raise ValueError('Each comparison needs distinct cues and a differing reply byte')
                differences.setdefault(j,[]).append(i)
        self.pairs = dict(cues=cues, replies=replies, step=-max(map(len,cues)),
                          end=max(map(len,replies)), state=None)
        if following:
            earlier=[row[0].encode() for row in rows]
            span=max(2*len(line)+1+gap+len(cue) for line,cue in zip(earlier,cues))
            self.pairs.update(earlier=earlier,gap=gap,step=-span,counts=[0]*4)
        if editing:
            paths=[edit_path(row[1].encode(),r) for row,r in zip(rows,replies)]
            self.pairs.update(paths=paths,end=max(map(len,paths))-1,exercise='mend')
        if differences:
            self.pairs.update(exercise=exercise,differences=differences)
        self.study = 1
        return f'Private exchanges queued · {len(cues)}'

    def compare(self, page, j, scores, targets):
        first=page.get('differences',{}).get(j)
        if not first:return
        rows=targets.new_tensor(first)[:,None]+targets.new_tensor([0,1])
        own=targets[rows]
        pair=scores[rows]
        chosen=pair.gather(2,own.unsqueeze(-1)).squeeze(-1)
        other=pair.gather(2,own.flip(1).unsqueeze(-1)).squeeze(-1)
        margin=chosen-other
        # One symmetric comparison per pair. Spelling still competes with
        # the entire alphabet. Nothing here runs during live generation.
        if page['exercise'] in ('contrast','follow'):
            for term in F.softplus(-margin).mean(1).unbind():
                self.add('reply_contrast',term)
        with torch.no_grad():
            self.record('comparison',exercise=page['exercise'],pass_number=self.passes+1,
                        prefix=j,rows=first,letters=own.tolist(),margins=margin.tolist(),
                        best=pair.argmax(-1).tolist(),
                        probabilities=(chosen-pair.logsumexp(-1)).exp().tolist())

    def advance(self, features, byte, source, fresh, anchor, intent, eligible, gain):
        page = self.pairs
        if page is None:
            return super().advance(features,byte,source,fresh,anchor,intent,eligible,gain)
        if page['state'] is None and source=='quiet' and not features[29]:
            n = len(page['cues'])
            page['state'] = tuple(t.detach().expand(-1,n,-1) if i==0 else
                                  t.detach().expand(n,*t.shape[1:]) for i,t in enumerate(self.state))
            self.record('practice_start',next_step=self.steps+1,pass_number=self.passes+1,
                        kind='pairs',examples=n,listen=-page['step'],write=page['end'])
        # Use the ordinary study scheduling, save and interlock rules. Suppress
        # the primer only while running this separate batch. The live forward
        # always runs first so it receives the real scene and motor contact.
        self.study = 0
        try:
            live = super().advance(features,byte,source,fresh,anchor,intent,eligible,gain)
        finally:
            self.study = 1
        if page['state'] is not None:
            self.practice_pair_tick(page,features,gain)
        return live

    def follow_prefix(self,page,features,gain):
        # Align on the end of the question. Each example has its own recurrent
        # states. No loss is assigned to the supplied prior line or the pause.
        # Phase order mirrors pen feedback, publication echo, quiet, :reply.
        state, gap, j = page['state'], page['gap'], page['step']
        inputs=[]
        for line,cue in zip(page['earlier'],page['cues']):
            n=len(line)
            k=j+len(cue)+gap+2*n+1
            token,flag,prev,eligible,phase=-1,0.,'wait',0.,-1
            if k<0:
                pass
            elif k<n:
                token,flag,prev,phase=line[k],-.5,'compose',0
            elif k<=2*n:
                token=line[k-n] if k<2*n else 10
                flag,prev,phase=-1.,'publish' if k==n else 'wait',1
            elif -j>len(cue):
                phase=2
                eligible=.25 if features[8] else 0.
            else:
                token,flag,phase=cue[j],1.,3
                eligible=1. if -j==len(cue) else .25 if features[8] else .08
            if phase>=0:
                page['counts'][phase]+=1
            onehot=[float(a==prev) for a in ACTIONS]
            inputs.append(features[:16]+onehot+[flag,float(phase==0)]+features[30:]
                          +[token,eligible,phase,float(k==n)])
        batch=self.net.table.new_tensor(inputs)
        x,token,eligible,phase,first_echo=batch[:,:32],*batch[:,32:].split(1,dim=1)
        # The same nonverbal publication key grounds the pause and the
        # addressed question. It cannot see the forthcoming answer.
        if 'published' not in page:
            page['published']=torch.zeros_like(state[2])
        point=torch.where(first_echo.bool(),state[2].detach(),page['published'])
        page['published']=point
        recall=.35*point*(phase==2)
        if self.thought_group is not None:recall=torch.zeros_like(point)
        nxt,out=self.net(x,token[:,0].long(),state,point,phase==3,recall,eligible,gain)
        if getattr(self.cfg,'inflection',False):
            from inflection import observe
            observe(page.setdefault('sense_path',{}),nxt,phase==3)
        if self.thought_group is not None and any(a[-2]==2 for a in inputs):
            # The gap is an opportunity to continue privately. Only the
            # readiness policy receives a timing target. No private words.
            self.add('express',F.softplus(out['readiness'][phase==2]).mean())
        page['state']=tuple(torch.where((phase>=0).reshape(1,-1,1) if i==0 else
                                        (phase>=0).reshape(-1,*([1]*(t.ndim-1))),t,old)
                            for i,(t,old) in enumerate(zip(nxt,state)))
        page['step']+=1
        if page['step']==0:
            self.record('follow_prefix',pass_number=self.passes+1,gap=gap,
                        counts=dict(zip(('pen','echo','quiet','outside'),page['counts'])),
                        distinct_points=int((point[::2]!=point[1::2]).any(1).sum()))

    def practice_pair_tick(self, page, features, gain):
        j = page['step']
        if j<0 and 'earlier' in page:
            return self.follow_prefix(page,features,gain)
        cues, replies, state = page['cues'], page['replies'], page['state']
        n = len(cues)
        # Align on the end of incoming writing. Left padding is a no-op, not
        # a silence cue. Every row has the same telemetry and clock.
        if j < 0:
            tokens = [s[j] if -j<=len(s) else -1 for s in cues]
            strength = [1. if -j==len(s) else .08 if -j<len(s) else 0. for s in cues]
            sense, draft = 1., 0.
        else:
            tokens = [s[j-1] if 0<j<=len(s) else -1 for s in replies]
            strength = [0.]*n
            sense, draft = (-.5,1.) if j else (0.,0.)
        prev = ACTIONS.index('compose' if j>0 else 'wait')
        f = features[:16]+[float(i==prev) for i in range(len(ACTIONS))]+[sense,draft]+features[30:]
        x = self.net.table.new_tensor([f]).expand(n,-1)
        edits=None
        if j>=0 and 'paths'in page:
            edits=[path[j] if j<len(path) else (0,-1,False,None,-1) for path in page['paths']]
            tokens=[e[1] for e in edits]
            x=self.net.table.new_tensor([features[:16]+[float(i==a) for i in range(len(ACTIONS))]+
                [-.5 if b>=0 else 0.,float(d)]+features[30:] for a,b,d,_,_ in edits])
        b = torch.tensor(tokens,device=self.device)
        z = x.new_zeros(n,self.net.d)
        # Like the ordinary open exchange, carry the completed observation
        # into the first quiet opportunity. Later bytes only see pen feedback.
        recall = .35*state[2] if j==0 else z
        if j==0 and self.thought_group is not None:
            # No incoming cue means no new addressed signal or imaginary newline.
            recall=recall*x.new_tensor([bool(s) for s in cues])[:,None]
        nxt, out = self.net(x,b,state,z,b.new_zeros(n,1,dtype=torch.bool),
                            recall,x.new_tensor(strength)[:,None],gain)
        if getattr(self.cfg,'inflection',False):
            self.expression.inflection.practice(self,page,j,nxt,out,b)
        if j<0:
            page['state'] = tuple(torch.where((b>=0).reshape(1,n,1) if i==0 else
                                              (b>=0).reshape(n,*([1]*(t.ndim-1))),t,old)
                                  for i,(t,old) in enumerate(zip(nxt,state)))
        else:
            page['state'] = nxt
            if self.thought_group is not None and j==0:
                self.add('express',F.softplus(-out['readiness']).mean())
            if j < page['end']:
                positions=[e[4]for e in edits] if edits else [j]*n
                targets=[r[t] if 0<=t<len(r) else -100 for r,t in zip(replies,positions)]
                target=b.new_tensor(targets)
                if self.expression is not None:
                    loss=self.expression.practice(nxt,out,page,positions,self.cfg.temperature)
                    if loss is not None:self.add('form_choice',loss)
                if self.language is not None and edits is None:
                    from language_graph import context
                    page.setdefault('form_frames',[]).append(context(nxt,out))
                if any(t!=-100 for t in targets):
                    self.add('reply_spelling',F.cross_entropy(out['say'],target))
                self.compare(page,j,out['say'],target)
            if j:
                # Teach the end of an existing line. Never reward starting to speak.
                actions=['compose','publish']
                if self.expression is not None:actions.append('revise')
                which=[ACTIONS.index(a) for a in actions]
                target=b.new_tensor([actions.index(a) if a else -100 for _,_,_,a,_ in edits] if edits else
                                    [int(j==len(s)) if j<=len(s) else -100 for s in replies])
                self.add('writing',F.cross_entropy(out['motor'][:,which],target))
        page['step'] += 1
        if j == page['end']:
            if getattr(self.cfg,'inflection',False):self.expression.inflection.complete(self,page)
            if self.expression is not None:
                self.record('form_practice',locations=page.get('joint_locations',0),
                            revision_targets=sum(e[3]=='revise' for path in page.get('paths',[]) for e in path))
            # Keep all fragments of a rough draft out of the graph.
            if self.language is not None and 'paths' not in page:
                before=self.language.report()
                self.language.teach_page(page)
                self.record('language_page',before=before,after=self.language.report())
            self.passes += 1
            self.study = 0
            self.pairs = None
            self.record('practice',kind='pairs',pass_number=self.passes,left=0,
                        examples=n,bytes=sum(map(len,cues))+sum(map(len,replies))
                        +sum(2*len(line)+1 for line in page.get('earlier',())))
            print('Private exchanges complete ·', self.passes)

    def finish(self, force=False):
        super().finish(force)
        if not self.count and self.pairs and self.pairs['state'] is not None:
            self.pairs['state'] = detached(self.pairs['state'])


class ReadingStudio(SceneStudio):
    def control(self,line):
        cmd,_,arg = line.partition(' ')
        if cmd==':help':
            return super().control(line)+HELP
        if cmd in (':pairs',':compare',':contrast',':follow',':mend'):
            if self.panel['mode'] or self.task and self.task['active'] or self.s['guide'] or self.s['teaching'] is not None:
                raise ValueError('Finish the current activity first')
            return self.l.begin_pairs(arg,cmd[1:])
        if self.l.pairs is not None and cmd in (':study',':words',':ground',':show',':guide',':offer',':shelf',':bench'):
            raise ValueError('Finish the current practice first')
        return super().control(line)

    def status(self):
        report = super().status()
        page = self.l.pairs
        report['pair_practice'] = None if page is None else dict(
            step=page['step'],end=page['end'],examples=len(page['cues']))
        return report
