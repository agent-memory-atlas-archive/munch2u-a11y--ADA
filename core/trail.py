"""A moving shape crosses a small board. One partner sees only public speech."""
import itertools,json,secrets
from pathlib import Path
import torch
from torch.nn import functional as F
from notebook import NotebookStudio
from language_graph import WORDS
from telling import associations

CHOICES=(('small','big'),('circle','square','star'),('left','right','up','down'),('stop','back'))
DIRECTIONS=((-1,0),(1,0),(0,-1),(0,1))
HELP="""
:trail parts          Show the short captions on real board moves
:trail sentences      Revisit the moves with a whole sentence each
:trail show small star up back     Show a particular move
:trail teach QUESTION? CAPTION     Describe a visible move
:trail deal           An unseen move. Ask Ada in ordinary writing
:trail draw big circle right stop  Submit your drawing before reveal
:trail pass           Reveal an unclear move and allow teaching
:trail                Progress only
:trail close          Put the board away
Choose small/big, circle/square/star, left/right/up/down and stop/back.
"""

def parse(words):
    try:return [menu.index(w) for menu,w in zip(CHOICES,words.split(),strict=True)]
    except ValueError:raise ValueError(HELP) from None

def describe(values):
    return ' '.join(menu[v] for menu,v in zip(CHOICES,values,strict=True))

def path(spec):
    size,shape,way,end=spec
    dx,dy=DIRECTIONS[way]
    distances=[0,1,2]+([1,0] if end else [2,2])
    return [[size,shape,2+dx*i,2+dy*i] for i in distances]

def measure(frames):
    size,shape,x,y=frames[0]
    dx,dy=frames[1][2]-x,frames[1][3]-y
    return dict(path_size=size,path_shape=shape,path_way=DIRECTIONS.index((dx,dy)),
                path_end=int(frames[-1][2:]==[x,y]))

def examples(parts):
    result=[]
    for line in Path('trail-school.txt').read_text().splitlines():
        if not line or line.startswith('#'):continue
        move,*examples=[x.strip() for x in line.split('|')]
        result.append([parse(move),examples[:-1] if parts else examples[-1:]])
    return result if parts else result[::2]+result[1::2]

class TrailStudio(NotebookStudio):
    def announce(self):
        super().announce()
        gen=torch.Generator().manual_seed(self.cfg.seed+9)
        self.projection=F.normalize(torch.randn(15,self.cfg.width,generator=gen),dim=1).to(self.l.device)
        self.projection*=self.l.net.sense.weight.detach().norm(dim=0).mean()
        self.t=self.s.setdefault('trail',dict(series=[],current=None,used=[],played=[],score=0,passes=0))
        self.visual=None
        print('Tell the Trail · :trail · :help')

    def trail_point(self):
        r=self.t.get('current') if hasattr(self,'t') else None
        return r.get('point') if r and not self.t['series'] and not r['teaching'] else None

    def begin(self,spec,hidden=False,captions=None):
        r=dict(start=self.l.steps,frames=path(spec),seen=[],hidden=hidden,teaching=captions or [])
        self.t['current']=r
        if not hidden and spec not in self.t['used']:self.t['used'].append(spec)
        self.log('trail_start',hidden=hidden)

    def teach(self,line):
        r=self.t['current']
        if not r or r['hidden'] or 'point' not in r:raise ValueError('Use a completed visible move')
        question,sep,answer=line.partition('?')
        cue=WORDS.findall(question);words=WORDS.findall(answer)
        if not sep or not cue or not words:raise ValueError('Use a question and a description')
        c=self.l.gravity.contacts
        event=dict(trail=True,split=len(cue),point=r['point'],frame=r['center'],values=r['readings'])
        return c.queue(event,cue[:-1]+[cue[-1]+'?']+words)

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        t=self.t
        r=t['current']
        if cmd==':help':return super().control(line)+HELP
        if cmd!=':trail':
            if r and cmd in (':echo',':play',':shelf',':offer',':guide',':show',':notebook',':bench'):
                raise ValueError('Put the board away with :trail close first')
            return super().control(line)
        if not arg:
            return json.dumps(dict(phase='off' if not r else 'moving' if 'point' not in r else
                'hidden' if r['hidden'] else 'shown',score=t['score'],deals=len(t['played']),
                passes=t['passes'],remaining=len(t['series']),words=sorted(associations(self.l.gravity))))
        if self.cfg.preview:raise ValueError('Use a live visit')
        if t.get('response'):raise ValueError('Wait for the listener drawing to finish')
        op,_,detail=arg.partition(' ')
        if op=='close':
            if r and r['hidden']:raise ValueError('Submit a drawing or pass first')
            t.update(current=None,series=[])
            self.log('trail_close')
            return 'Board closed'
        if t['series'] or (r and (r['teaching'] or 'point' not in r)):
            raise ValueError('Wait for the board or use :trail close')
        if op in ('pass','draw'):
            if not r or not r['hidden']:raise ValueError('Deal first')
            guess=parse(detail) if op=='draw' else None
            actual=list(r['readings'].values())
            if guess is not None:
                t['response']=dict(frames=path(guess),seen=[],
                    trace=self.turns.drawing(r['point'],r['readings']))
            t['score']+=int(guess==actual)
            t['passes']+=int(guess is None)
            t['played'].append(actual)
            self.log('trail_reveal',guess=guess,point=r['point'],actual=actual,match=guess==actual)
            r['hidden']=False
            return ('Match · ' if guess==actual else 'Reveal · ')+describe(actual)
        if r and r['hidden']:raise ValueError('Draw or pass before moving on')
        if op=='teach':return self.teach(detail)
        if self.pad or self.panel['mode'] or self.task or self.s['job'] or self.s['guide'] or self.s['teaching'] is not None or self.l.study or self.l.lesson:
            raise ValueError('Put the other activity away first')
        if op in ('parts','sentences'):
            t.update(current=None,series=examples(op=='parts'))
            return 'Board lesson · '+op
        if op=='deal':
            choices=[list(x) for x in itertools.product(*(range(len(m)) for m in CHOICES))
                     if list(x) not in t['used']+t['played']]
            if not choices:raise ValueError('No unseen moves left on this board')
            self.begin(secrets.choice(choices),True)
        elif op=='show':self.begin(parse(detail))
        else:raise ValueError(HELP)
        return 'Watch the board'

    def tick(self):
        t=self.t;r=t['current']
        if not self.inbox and not self.s['draft']:
            if r and r['teaching'] and 'point' in r:
                self.teach(r['teaching'].pop(0))
            elif t['series'] and (not r or 'point' in r):
                spec,captions=t['series'].pop(0)
                self.begin(spec,captions=captions)
                r=t['current']
        visible=t.get('response') or r
        self.visual=visible['frames'].pop(0) if visible and visible['frames'] else None
        return super().tick()

    def touch(self,module,inputs,out):
        live=self.live_lane
        out=super().touch(module,inputs,out)
        if live and self.visual is not None:
            size,shape,x,y=self.visual
            # H receives a size, outline and actual positions. No label, intended
            # direction or future outcome travels through the sensory hook.
            signal=self.projection[[size,2+shape,5+x,10+y]].sum(0)
            out=torch.cat((out[:1]+signal,out[1:]),0)
            visible=self.t.get('response') or self.t['current']
            visible['seen'].append(list(self.visual))
            self.log('listener_frame' if 'response' in self.t else 'trail_frame',
                     features=self.visual,rms=float(signal.square().mean().sqrt()))
        return out

    def motor(self,p,receiving):
        r=self.t['current']
        if 'response' in self.t:
            reply=self.t['response']
            if not reply['frames']:
                if len(reply['seen'])!=5:raise ValueError('Incomplete listener drawing')
                sensed=measure(reply['seen'])
                self.log('listener_drawing',point=r['point'],readings=sensed)
                self.turns.drawn(reply['trace'],sensed)
                self.t.pop('response')
            return super().motor(p,receiving)
        if self.visual is not None and not r['frames']:
            if len(r['seen'])!=5:raise ValueError('Incomplete visual stream')
            readings=measure(r['seen'])
            # Each completed observation is one contact. Pair its measured
            # features as a unit, independent of the deal and answer records.
            c=self.l.gravity.contacts
            self.t['observations']=self.t.get('observations',0)+1
            c.moments.group=('trail',self.t['observations'],tuple(readings))
            c.frame.update(readings)
            r.update(point=self.l.steps,readings=readings,center=self.l.gravity.state())
            self.log('trail_event',point=r['point'],readings=readings,hidden=r['hidden'])
            print('Trail ·',r['point'],'·','hidden' if r['hidden'] else describe(list(readings.values())))
        return super().motor(p,receiving)
