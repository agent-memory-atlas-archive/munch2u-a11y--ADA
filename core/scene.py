"""A continuous, nontextual local scene with a single-switch communication row."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from buttons import ButtonStudio, LABELS

HELP="""
:scene                Inspect the last sensed frame and current pointing position
The row runs left to right. A click sounds the indicated key. Passing moves one
place and wraps at the end. Ordinary writing, waiting and :buttons remain available.
The pointer operates only inside the six-key row.
"""

def cpu_clock():
    # Only the machine-wide counters. No windows, processes, names or contents.
    with Path('/proc/stat').open('rb') as f:
        name,*fields=f.readline().split()
    if name!=b'cpu' or len(fields)<8:raise ValueError('Aggregate CPU clock unavailable')
    ticks=list(map(int,fields[:8]))
    return sum(ticks),sum(ticks[:3]+ticks[5:])

class SceneStudio(ButtonStudio):
    def announce(self):
        super().announce()
        self.clock=cpu_clock()
        self.frame=None
        self.live_lane=False
        if 'scene' not in self.s:
            # One independent direction per physical feature. Do not consume the
            # learner's RNG, append vocabulary, or change any saved weights.
            rng=torch.Generator().manual_seed(self.cfg.seed+1)
            matrix=F.normalize(torch.randn(2+len(LABELS)+6,self.cfg.width,generator=rng),dim=1)
            scale=self.l.net.sense.weight.detach().norm(dim=0).mean()
            self.s['scene']=dict(pointer=0,position_map=matrix.to(self.l.device)*scale,
                                 busy=0.,motion=None,passes=0,clicks=0)
        self.scene=self.s['scene']
        self.log('scene_start',pointer=self.scene['pointer'],keys=LABELS,
                 host=['cpu_activity','cpu_updated'],board=['position','enabled','down',
                 'last_was_move','waiting','shelf_active','game_active'])
        print('One switch · :scene · press here or move right ·',self.row())

    def row(self):
        return '  '.join('['+word+']' if i==self.scene['pointer'] else word
                         for i,word in enumerate(LABELS))

    def brief_scene(self):
        return dict(row=self.row(),passes=self.scene['passes'],clicks=self.scene['clicks'],
                    last_sensed=self.frame)

    def status(self):
        return dict(super().status(),scene=self.brief_scene())

    def control(self,line):
        if line==':scene':return json.dumps(self.brief_scene())
        if line==':help':return super().control(line)+HELP
        return super().control(line)

    def tick(self):
        self.live_lane=True
        self.l.motion=self.scene['motion']
        return super().tick()

    def touch(self,module,inputs,out):
        out=super().touch(module,inputs,out)
        # The live forward precedes the private spelling/label forwards.
        # A batch can also include practice lanes. Only row zero is live.
        if not self.live_lane:return out
        self.live_lane=False
        g=self.scene
        now=cpu_clock()
        total=now[0]-self.clock[0]
        used=now[1]-self.clock[1]
        self.clock=now
        fresh=total>0 and 0<=used<=total
        if fresh:g['busy']=used/total
        moved=bool(g['motion'] and g['motion']['step']==self.l.steps)
        flags=[int(self.keys['enabled']),int(self.touch_index is not None),int(moved),
               int(self.keys['waiting'] is not None),int(bool(self.task and self.task['active'])),
               int(bool(self.panel['mode']))]
        position=[int(i==g['pointer']) for i in range(len(LABELS))]
        vector=out.new_tensor([g['busy'],int(fresh)]+position+flags)
        matrix=g['position_map']
        # Two previously unused auxiliary outputs control how much of the
        # background reaches H. Existing losses train these rows through C.
        gain=F.hardsigmoid(self.l.net.aux(self.l.state[1])[:,6:8])
        host=vector[:2]@matrix[:2]
        board=vector[2:]@matrix[2:]
        background=gain[:,:1]*host+gain[:,1:]*board
        self.frame=dict(position=g['pointer'],cpu_ticks=total,active_ticks=used,
                        cpu_fraction=g['busy'],updated=fresh,flags=flags,
                        gain=gain.detach()[0].tolist(),rms=float(background.detach().square().mean().sqrt()))
        return torch.cat((out[:1]+background,out[1:]),0) if len(out)>1 else out+background

    def motor(self,p,receiving):
        if self.live_lane:raise RuntimeError('No scene read at this pulse')
        decision=super().motor(p,receiving)
        decision['scene']=self.frame
        return decision

    def select_button(self,phi,cost,occasion):
        # The receiver can actuate only the contact that was actually sensed.
        g=self.scene
        i=self.frame['position']
        assert i==g['pointer'] and self.frame['flags'][0]
        base=self.keys['directions'][i]@phi
        learned=self.keys['weights'][i]@phi
        prob=((base+learned)/self.cfg.temperature-cost).sigmoid()
        click=bool(torch.bernoulli(prob))
        if click:g['clicks']+=1
        else:
            g['passes']+=1
            g['pointer']=(i+1)%len(LABELS)
            g['motion']=dict(step=self.l.steps,previous=i,to=g['pointer'])
        self.l.gravity.contacts.button(i,g['pointer'],click)
        self.log('switch',occasion=occasion,position=i,click=click,after=g['pointer'],
                 base=float(base),learned=float(learned),probability=float(prob),
                 prior=self.keys['waiting'],signal=self.keys.get('signal'))
        return i if click else len(LABELS)
