"""Live project shelf for the integrated learner. Never interpret speech as code or controls."""
from collections import Counter
from difflib import SequenceMatcher
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
import desk
from mind import EDITS
from organism import Life
from school.actions import put_new
from weave import programs

GUIDES=Path('early/life-skills')
BOOKS=('README','Python','Counting','Testing')
# A structured Python keyboard. The syntax slots are independent of the task.
NAMES=('row','line','s')
COLLECTIONS=('lines','sorted(lines)','sorted(lines, key=len)','dict.fromkeys(lines)')
FILTERS=('', '.strip()', ".endswith('?')", ".endswith('.')")
METHODS=('read guide','point','draft','change test','change order','run','try elsewhere','compare')
HELP="""
:shelf A.txt B.txt ...   Offer local Books pages together, without a goal
:bench                  Show project, request for help and lifetime totals
:bench pause / resume   Set the work aside or make it available again
:bench close            Withdraw access to this shelf. Retain evidence and learning.
A point is a nonverbal request for help. Reply in plain text. Only a live choice
can adopt a goal or select a block. The editor never runs a typed command."""

def pack(rows):
    return ''.join(s+'\n' for s in rows).encode()

def render(code):
    name,collection,test=code
    if name not in NAMES or collection not in COLLECTIONS or test not in FILTERS:
        raise ValueError('Not a keyboard expression')
    cond=' if '+name+test if test else ''
    return '['+name+' for '+name+' in '+collection+cond+']'

def example(path,pinned):
    data=desk.book(path).read_bytes()
    if desk.digest(data)!=pinned:raise ValueError('Shelf item changed: '+path)
    return data

def outcome(rows,actual):
    missing=Counter(rows)-Counter(actual)
    if Counter(actual)-Counter(rows):raise ValueError('Result introduced unseen lines')
    return len(rows),sum(missing.values()),len(actual)

def learn_counts(memory,rows,actual):
    # Two independent online linear readouts with unit ridge priors. The
    # targets are measured from the copies. Neither gets the other's answer.
    whole,lost,left=outcome(rows,actual)
    report=[]
    for symbol,a,b,target in (('-',whole,lost,left),('+',left,lost,whole)):
        key=memory.setdefault(symbol,dict(xx=[[1.,0.],[0.,1.]],xy=[0.,0.],seen={}))
        x=torch.tensor([a,b],dtype=torch.float64)
        A=torch.tensor(key['xx'],dtype=x.dtype)
        y=torch.tensor(key['xy'],dtype=x.dtype)
        w=torch.linalg.solve(A,y)
        estimate=float(w@x)
        pair=f'{a},{b}'
        report.append(dict(op=symbol,a=a,b=b,prior_examples=key['seen'].get(pair,0),
                           weights=w.tolist(),estimate=estimate,prediction=round(estimate),actual=target))
        key.update(xx=(A+x.outer(x)).tolist(),xy=(y+x*target).tolist())
        key['seen'][pair]=key['seen'].get(pair,0)+1
    return report

class Studio(Life):
    def announce(self):
        self.s.setdefault('studio',dict(shelf=None,methods={},skills={},counts={},verified=[]))
        print('Project shelf · :shelf A.txt B.txt ... · :bench · :help')
        print('Workbench',json.dumps(self.brief()))

    @property
    def book(self):return self.s['studio']

    @property
    def task(self):return self.book['shelf']

    def brief(self):
        t=self.task or {}
        checked='match' in t.get('trial',{}) and t.get('phase') in ('revise','transfer','apply','finished')
        return dict(**{k:t[k] for k in ('active','phase','page','view','goal','adopted','asking',
                    'code','attempts','tested','match','reason','result')
                    if k in t and (checked or k not in ('tested','match'))},
                    completed=len(self.book['verified']))

    def status(self):
        return dict(super().status(),bench=self.brief())

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        t=self.task
        if cmd==':help':return super().control(line)+HELP
        if cmd==':bench':
            if not arg:return json.dumps(self.brief())
            if not t:raise ValueError('No shelf')
            if arg in ('pause','close') and 'pending' in t:
                self.log('bench_cancel',reason=arg,origin=t.pop('pending'))
            if arg=='close':
                self.log('shelf_closed',project=self.brief())
                self.book['shelf']=None
                return 'Shelf closed'
            if arg not in ('pause','resume') or t['phase']=='finished':
                raise ValueError('Use pause, resume or close')
            t['active']=arg=='resume'
            if t['active']:t.pop('reason',None)
            self.log('shelf_access',active=t['active'])
            return json.dumps(self.brief())
        if cmd==':shelf':
            if t and t['phase']!='finished':raise ValueError('A shelf is already available')
            if self.s['job'].get('phase') in ('offered','opened','staged') or self.s['guide'] or self.s['teaching']:
                raise ValueError('Finish the open exercise before offering a shelf')
            names=sorted(set(arg.split()))
            if len(names)<2:raise ValueError('Offer different pages for practice and transfer')
            pages={name:desk.sha(desk.book(name)) for name in names}
            if len(set(pages.values()))<2:raise ValueError('Need two different sources')
            self.book['shelf']=dict(active=True,phase='browse',pages=pages,visits={},attempts=0,
                                    traces=[],issued=self.l.steps,asked={},documents={})
            self.task['manuals']={k:desk.sha(GUIDES/(k+'.txt')) for k in BOOKS}
            self.log('shelf',pages=pages,manuals=self.task['manuals'])
            self.push('offer',('Pages: '+', '.join(names)+'\nGuides: '+', '.join(BOOKS)+'\n').encode())
            return 'Shelf offered · '+', '.join(names)
        if t and t['phase']!='finished' and cmd in (':guide',':show',':offer'):
            raise ValueError('Close the shelf before a teacher demonstration or separate file offer')
        return super().control(line)

    def choose(self,role,options,p,bias=None):
        # Pulse-local readout. Reuse the native four edit logits for sketches.
        # For new labels pool byte logits. Learned procedural residuals are
        # deliberately shared across topics. These are choices, not quotations.
        opts=list(options)
        if role=='sketch':
            base=[float(p['edit'][0,EDITS.index(o)]) for o in opts]
        elif 'say' not in p:
            # Same normalized option scores on perceptual pulses. Project
            # directly onto the option means, without a vocabulary readout.
            table=self.l.net.table.detach()
            state=p['voice'][0].detach()
            center=table[32:127].mean(0)
            x=table[32:127]-center
            cov=x.T@x/(len(x)-1)
            scale=(state@cov@state).clamp_min(1.e-12).sqrt()
            means=torch.stack([table[list(o.encode() or b' ')].mean(0) for o in opts])
            base=(((means-center)@state)/scale).tanh().tolist()
        else:
            logits=p['say'][0].detach()
            letters=logits[32:127]
            logits=(logits-letters.mean())/letters.std().clamp_min(1.e-6)
            base=[float(logits[list(o.encode() or b' ')].mean().tanh()) for o in opts]
        extra=[(bias or {}).get(o,0.) for o in opts]
        z=F.normalize(self.l.state[1].detach(),dim=-1)[0]
        learned=[float(z@self.book['methods'][o]) if o in self.book['methods'] else 0. for o in opts]
        scores=torch.tensor([x+y+w for x,y,w in zip(base,extra,learned)],device=z.device)
        probs=(scores/self.cfg.temperature).softmax(0)
        i=int(torch.multinomial(probs,1))
        action=opts[i]
        self.log('selection',role=role,options=opts,base=base,prior=extra,learned=learned,
                 distribution=probs.tolist(),selected=action)
        if action in METHODS and 'goal' in self.task:
            self.task['traces'].append(dict(action=action,z=z,step=self.l.steps))
        return action

    def evidence(self,action,**data):
        self.log('bench',action=action,**data)
        print('Ada bench',json.dumps(dict(step=self.l.steps,action=action,**data)))

    def result_contact(self,kind,origin,state,rows=None):
        # One contact at the observed transition. Editing and running have
        # no verdict. Only a completed check can supply agreement (+1/-1).
        frame=self.l.gravity.contacts.frame
        instrument=int(kind=='echo')
        self.l.gravity.contacts.moments.bind_attempt(instrument,state)
        if rows is not None:
            frame['produced']=rows
            # An empty preview has no last byte for Contacts.sense.
            if rows==0:frame.update(rows=0,blank=0,repeat=0,asked=0)
        self.log('instrument_result',kind=kind,origin=origin,outcome=state,produced=rows,
                 instrument=instrument)

    def observe(self,source,data):
        if isinstance(data,str):data=data.encode()
        self.log('instrument',source=source,bytes=len(data),sha=desk.digest(data))
        self.push(source,data)

    def notice(self,text):
        # As with the shelf listing, the chambers receive the whole message.
        # Only actual pages and drafts may replace the page measurements.
        self.observe('offer',text)

    def counts(self,rows,copy):
        maths=learn_counts(self.book['counts'],rows,copy)
        self.log('arithmetic',equations=maths)
        print('Counter',self.l.steps,' · '.join(f"{v['a']} {v['op']} {v['b']} predicted {v['prediction']} observed {v['actual']}" for v in maths))
        text=''.join(f"Estimate {v['prediction']}. Count: {v['a']} {v['op']} {v['b']} = {v['actual']}\n" for v in maths)
        self.notice(text)

    def page(self,name):
        return example(name,self.task['pages'][name])

    def motor(self,p,receiving):
        free=not receiving and not self.s['draft'] and not self.s['guide'] and self.s['teaching'] is None
        decision=super().motor(p,receiving)
        t=self.task
        if not (t and t['active']):return decision
        # An unanswered point survives saves. Echo, guides and the learner's own
        # words cannot release it. All writing still goes through H.
        if 'asking' in t:
            if self.s['purpose'].get('latest',{}).get('step',0)>t['asking']['step'] and not self.inbox:
                self.log('help_received',request=t.pop('asking'),end=self.l.steps)
            else:return decision
        if decision['guided']:return decision
        # The primary motor can reconsider while reading a page, but the
        # hand can't use it yet. Keep one opportunity for this shelf phase.
        # No menu option, old logits or speech are carried to the next pulse.
        source=self.incoming[0]
        action=decision['action']
        if source in ('file','preview') and action=='reconsider' and 'pending' not in t:
            t['pending']=dict(step=self.l.steps,source=source,phase=t['phase'])
            self.log('bench_pending',origin=t['pending'])
        if 'pending' in t and (source in ('outside','overheard') or t['pending']['phase']!=t['phase']):
            self.log('bench_cancel',reason=source,origin=t.pop('pending'))
        delayed=('pending' in t and source=='quiet' and not self.inbox and action=='wait')
        if free and (action=='reconsider' or delayed):
            if 'pending' in t:
                self.log('bench_release' if delayed else 'bench_cancel',
                         reason=action,origin=t.pop('pending'))
            decision['bench_phase']=t['phase']
            try:
                with torch.no_grad():self.advance_project(p)
            except (OSError,ValueError,RuntimeError) as e:
                t.update(active=False,reason=str(e))
                self.evidence('unavailable',reason=str(e))
        return decision

    def resource(self,p,action):
        t=self.task
        if action=='rest':
            t.update(active=False,reason='set aside by Ada')
            self.evidence('rest')
        elif action=='read guide':
            m=t['documents']
            title=self.choose('manual',BOOKS,p,{k:-math.log1p(v) for k,v in m.items()})
            path=GUIDES/(title+'.txt')
            data=path.read_bytes()
            if desk.digest(data)!=t['manuals'][title]:raise ValueError('Guide changed')
            m[title]=m.get(title,0)+1
            self.evidence('manual',title=title,sha=desk.digest(data))
            self.observe('file',data)
        elif action=='point':
            topic=self.choose('topic',('the copy','Python','my last result','counting') if t['attempts']
                              else ('the copy','Python','counting'),p)
            t['asking']=dict(topic=topic,step=self.l.steps)
            self.evidence('point',topic=topic)
            t['asked'][topic]=t['asked'].get(topic,0)+1
        else:return False
        return True

    def menu(self,p,options):
        t=self.task
        # Familiar controls remain available. Diminishing novelty of the same
        # reference and existing discard-vs-hold tendency apply in every phase.
        bias={'read guide':-math.log1p(sum(t['documents'].values())),
              'point':-math.log1p(sum(t['asked'].values())+1),
              'rest':float((p['motor'][0,6]-p['motor'][0,7]).clamp(max=0.))}
        return self.choose(t['phase'],[*options,'read guide','point','rest'],p,bias)

    def advance_project(self,p):
        t=self.task
        phase=t['phase']
        if phase=='browse':
            move=self.menu(p,['open'])
            if self.resource(p,move):return
            name=self.choose('page',t['pages'],p,{k:-math.log1p(v) for k,v in t['visits'].items()})
            data=self.page(name)
            t.update(page=name,phase='look',views={})
            t['visits'][name]=t['visits'].get(name,0)+1
            self.observe('file',data)
            self.evidence('open',name=name,sha=desk.digest(data))
        elif phase=='look':
            data=self.page(t['page'])
            op=self.choose('sketch',EDITS,p,{k:-math.log1p(v) for k,v in t['views'].items()})
            rows=desk.check_rows(data,op)
            t['views'][op]=t['views'].get(op,0)+1
            t.update(view=op,phase='consider',sketch=self.l.steps)
            self.evidence('preview',name=t['page'],effect=op,rows=len(rows),sha=desk.digest(pack(rows)))
            self.observe('preview',pack(rows))
            self.counts(data.decode().splitlines(),rows)
        elif phase=='consider':
            move=self.menu(p,('pin','another copy','other page'))
            if self.resource(p,move):return
            if move=='pin':
                t.update(phase='review',pin=self.l.steps)
                self.notice(f"Pin {t['view']} on {t['page']}? Try it in Python or keep looking.\n")
            else:t['phase']='look' if move=='another copy' else 'browse'
            self.evidence(move,page=t['page'],view=t['view'])
        elif phase=='review':
            move=self.menu(p,('adopt','keep looking'))
            if self.resource(p,move):return
            if move=='keep looking':
                t['phase']='look'
                self.evidence(move)
                return
            name,goal=t['page'],t['view']
            blob=self.page(name)
            target=pack(desk.check_rows(blob,goal))
            d=self.root/f'goal-{self.l.steps}'
            d.mkdir()
            goal_data=dict(page=name,effect=goal,sketch=t['sketch'],pin=t['pin'],adopted=self.l.steps,
                           source=put_new(d/'source.txt',blob),example=put_new(d/'wanted.txt',target))
            proof=put_new(d/'goal.json',programs.pack(goal_data))
            t.update(phase='plan',goal=goal,adopted=self.l.steps,project=str(d),proof=proof['sha'])
            self.evidence('adopt',folder=str(d),proof=proof,**goal_data)
            self.observe('preview',target)
        elif phase in ('plan','revise'):
            move=self.menu(p,['draft'] if phase=='plan' else ['change test','change order','draft','compare'])
            if self.resource(p,move):return
            if move=='compare':
                self.compare()
                return
            t['mode']=move
            t['phase']={'draft':'name','change order':'collection','change test':'filter'}[move]
            self.evidence(move)
            self.result_contact('draft',self.l.steps,2)
        elif phase=='name':
            var=self.choose('variable',NAMES,p)
            t.update(code=[var,None,None],phase='collection')
            self.observe('preview',f'[{var} for {var} in ')
        elif phase in ('collection','filter'):
            self.block(p,phase)
        elif phase=='predict':
            move=self.menu(p,['run','change test','change order'])
            if self.resource(p,move):return
            if move!='run':
                t['mode']=move
                t['phase']='collection' if move=='change order' else 'filter'
                self.evidence(move)
                self.result_contact('draft',self.l.steps,2)
                return
            self.trial(t['page'],False)
        elif phase=='inspect':
            move=self.menu(p,['compare'])
            if self.resource(p,move):return
            self.compare()
        elif phase=='transfer':
            move=self.menu(p,['try elsewhere'])
            if self.resource(p,move):return
            candidates=[n for n,h in t['pages'].items() if h!=t['pages'][t['page']]]
            name=self.choose('second page',candidates,p)
            t.update(test_page=name,phase='apply')
            self.observe('file',self.page(name))
            self.evidence('second page',name=name,sha=t['pages'][name])
        elif phase=='apply':
            self.trial(t['test_page'],True)
        else:raise ValueError('Unexpected bench phase '+phase)

    def block(self,p,phase):
        t=self.task
        skills=self.book['skills'].setdefault(t['goal'],{})
        code=t['code']
        slot=1 if phase=='collection' else 2
        options=COLLECTIONS if slot==1 else FILTERS
        old=code[slot]
        # Learn from measured results of earlier experiments. Never invert
        # the target function or look up code by its effect. A revision can
        # change just the named part while preserving the rest of the draft.
        if t['mode']!='draft' and old is not None:options=[o for o in options if o!=old]
        bias={}
        for option in options:
            candidates=[r for r in skills.values() if r['pair'][slot-1]==option]
            matches=[r for r in candidates if r['pair'][2-slot]==code[3-slot]]
            pool=matches or candidates
            trials=sum(r['n'] for r in pool)
            if trials:
                utility=sum(r['total'] for r in pool)/trials
                confirmed=sum(r['verified'] for r in pool)
                bias[option]=2*(utility-.5)+math.log1p(confirmed)
                if matches and not confirmed:bias[option]-=math.log1p(trials)
        code[slot]=self.choose(phase+' block',options,p,bias)
        if phase=='collection' and t['mode']=='draft':
            t['phase']='filter'
            self.observe('preview',code[1])
        else:
            t['phase']='predict'
            expr=render(code)
            self.observe('preview',expr+'\n')
            self.evidence('expression',mode=t['mode'],expression=expr)

    def trial(self,name,transfer):
        t=self.task
        page=self.page(name)
        expr=render(t['code'])
        last=t.get('trial')
        if transfer and (not last or not last['match'] or last['expression']!=expr or
                         name==t['page'] or last['transfer']):
            raise ValueError('Need unchanged expression and a different page')
        folder=self.root/f"trial-{self.l.steps}"
        rows=page.decode().splitlines()
        pair=t['code'][1:]
        stats=self.book['skills'][t['goal']].setdefault(json.dumps(pair),dict(
            pair=pair,n=0,total=0.,verified=0,cut=0.,times=0))
        # Forecast before execution. No attempt has an expected value
        # supplied from the evaluator. An untried expression starts uncertain.
        before=round(len(rows)*(1.-stats['cut']/stats['times'])) if stats['times'] else None
        self.log('hypothesis',expression=expr,page=name,prior_rows=before,examples=stats['times'],
                 transfer=transfer,goal=t['adopted'])
        actual,receipt=programs.run(folder,[expr],sources=[page])
        if actual is None:raise ValueError('Python run did not complete: '+str(receipt))
        if transfer and receipt['program']['sha']!=last['program']:
            raise ValueError('Program changed on next page')
        if receipt['inputs'][0]['sha']!=t['pages'][name]:raise ValueError('Wrong input')
        if (folder/'result.txt').read_bytes()!=pack(actual):raise ValueError('Wrong output')
        proof=put_new(folder/'run.json',programs.pack(receipt))
        t['attempts']+=1
        t.update(phase='inspect',trial=dict(folder=str(folder),page=name,expression=expr,
                 program=receipt['program']['sha'],transfer=transfer,run_sha=proof['sha'],
                 forecast=before,step=self.l.steps))
        self.evidence('run',**{k:v for k,v in t['trial'].items() if k!='step'},rows=len(actual))
        self.result_contact('run',self.l.steps,0,len(actual))
        self.observe('preview',pack(actual))
        self.counts(rows,actual)
        stats['cut']+=(len(rows)-len(actual))/max(1,len(rows))
        stats['times']+=1

    def compare(self):
        t=self.task
        r=t['trial']
        goal=Path(t['project'])
        if desk.sha(goal/'goal.json')!=t['proof']:raise ValueError('Goal record changed')
        proof=json.loads((goal/'goal.json').read_bytes())
        if (proof['adopted']!=t['adopted'] or proof['effect']!=t['goal'] or
            proof['source']['sha']!=t['pages'][t['page']] or desk.sha(goal/'wanted.txt')!=proof['example']['sha']):
            raise ValueError('Goal changed')
        name=r['page']
        page=self.page(name)
        folder=Path(r['folder'])
        if desk.sha(folder/'run.json')!=r['run_sha']:raise ValueError('Run receipt changed')
        run=json.loads((folder/'run.json').read_bytes())
        if (run['process']['returncode']!=0 or desk.sha(folder/'program.py')!=r['program']
            or desk.sha(folder/'input-0.txt')!=t['pages'][name]
            or desk.sha(folder/'result.txt')!=run['process']['output_sha']):
            raise ValueError('Run files changed')
        actual=(folder/'result.txt').read_text().splitlines()
        target=desk.check_rows(page,t['goal'])
        if not r['transfer'] and pack(target)!=(goal/'wanted.txt').read_bytes():
            raise ValueError('Different example')
        match=actual==target
        similarity=SequenceMatcher(None,target,actual,autojunk=False).ratio()
        diff=next((i+1 for i in range(min(len(target),len(actual))) if target[i]!=actual[i]),
                  None if match else min(len(target),len(actual))+1)
        if 'match' in r:
            self.observe('preview',pack(target))
            self.evidence('look again',folder=str(folder))
            return
        t['match']=r['match']=match
        t['tested']=name
        stats=self.book['skills'][t['goal']][json.dumps(t['code'][1:])]
        stats['n']+=1
        stats['total']+=similarity
        data=dict(folder=str(folder),target=desk.digest(pack(target)),goal=t['adopted'],reviewed=self.l.steps,
                  first_difference=diff,match=match,similarity=similarity,transfer=r['transfer'])
        # Reviewing an inherited attempt must leave its original visit intact.
        review=folder
        if folder.parent!=self.root:
            review=self.root/f'review-{self.l.steps}'
            review.mkdir()
            data['review_folder']=str(review)
        put_new(review/'comparison.json',programs.pack(data))
        self.evidence('compare',**data)
        self.result_contact('compare',r['step'],1 if match else -1)
        self.notice('Same lines in order.\n' if match else f'First difference at line {diff}.\n')
        if not match:
            t.update(phase='revise')
            t['traces']=[]
            self.observe('preview',pack(target))
        elif not r['transfer']:
            t.update(phase='transfer',practice=folder.as_posix())
        else:
            stats['verified']+=1
            t.update(phase='finished',active=False,result=folder.as_posix())
            result=dict(project=t['project'],adopted=t['adopted'],practice=t['practice'],transfer=t['result'],
                        program=r['program'],step=self.l.steps)
            self.book['verified'].append(result)
            # Delayed procedural credit, once per kind of act on the successful
            # path. No individual goal, book, speech or operator approval earns it.
            trained={}
            for method in METHODS:
                used=[x for x in t['traces'] if x['action']==method]
                if not used:continue
                mean=torch.stack([x['z'] for x in used]).mean(0)
                matrix=self.book['methods'].setdefault(method,torch.zeros_like(mean))
                matrix.add_(mean,alpha=1./math.sqrt(len(self.book['verified'])))
                trained[method]=dict(at=[x['step'] for x in used],norm=float(matrix.norm()))
            t['traces']=[]
            self.log('method_credit',methods=trained,**{k:v for k,v in result.items() if k!='step'})
            self.evidence('verified',practice=t['practice'],transfer=t['result'],program=r['program'])
            self.notice('Same program. Both pages checked.\n')
