"""Optional live three-key instrument. No parser for learner speech, no host tools."""
import json
import echo_keys
import random
import torch
from torch.nn import functional as F
from grounding import GroundedStudio

GAMES=('lantern','sums','chimes')
HELP="""
:play                 See the play board and lifetime totals
:play invite          At the next free reconsideration Ada may pick an activity or rest
:play later           Leave the same choice open while a partner gets ready
:play ready           Release Ada's current choice, including rest
:play lantern         Offer a light to catch on a five-place track
:play sums            Offer two piles of beads on the same track
:play chimes          Play three notes freely with the same keys
:play pause           Set the board aside, preserving progress
A guided start chooses no moves. Ada can change games or rest.
"""

class PlayStudio(GroundedStudio):
    def announce(self):
        super().announce()
        # Initialise only after the normal launcher has checked the full parent.
        if 'play' not in self.s:
            rng=random.Random(self.cfg.seed)
            # Independent sensory directions. No entries encode target actions.
            gen=torch.Generator().manual_seed(self.cfg.seed)
            directions=torch.randn(15,self.cfg.width,generator=gen).to(self.l.device)
            self.s['play']=dict(mode=None,boards={},rng=rng.getstate(),
                sensor=directions/15**.5,weights=directions.new_zeros(3,self.cfg.width),
                center=directions.new_zeros(self.cfg.width),seen=0,updates=0)
        self.contact=None
        self.l.net.sense.register_forward_hook(self.touch)
        print('Three keys · :play invite · :play pause ·',json.dumps(self.report()))

    @property
    def panel(self):
        return self.s['play']

    def report(self):
        g=self.panel
        report=dict(mode=g['mode'],boards=g['boards'],moves=g['seen'],updates=g['updates'],
                    motor_coefficients=g['weights'].numel())
        if g['mode']=='later':
            report['plan']=self.l.gravity.contacts.s['latest'].get('plan')
        return report

    def status(self):
        return dict(super().status(),play=self.report())

    def target(self,mode,b):
        # Only the world knows the total. It sends two independent groups in sums.
        rng=random.Random(0)
        rng.setstate(self.panel['rng'])
        n=rng.randrange(5)
        a=rng.randint(max(0,n-2),min(n,2)) if mode=='sums' else n
        b['lights']=[a,n-a]
        self.panel['rng']=rng.getstate()

    def switch(self,mode,by):
        g=self.panel
        echo_keys.cancel(self,by)
        prior=g['mode']
        self.turns.s.pop('release',None)
        for step,row in list(self.turns.active.items()):
            if row['action'] in ('move','pick'):self.turns.active.pop(step)
        if prior=='later':
            held=self.l.gravity.contacts.s['latest'].pop('plan',None)
            if by=='release' and held:self.turns.release(held)
            self.log('plan_end',held=held,by=by,mode=mode)
        g['mode']=mode
        if mode in GAMES and mode not in g['boards']:
            b=g['boards'][mode]=dict(moves=0,hits=0,x=2,key=None,feedback=0,lights=[0,0])
            if mode!='chimes':self.target(mode,b)
        self.log('play_access',by=by,previous=prior,mode=mode,report=self.report())
        if by=='learner':
            self.l.gravity.contacts.perspective.pick(0 if mode is None else GAMES.index(mode)+1)
            print('Ada play',mode or 'rest',self.l.steps)

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        if cmd==':help':return super().control(line)+HELP+echo_keys.HELP
        if cmd==':echo':
            if not arg:return json.dumps(echo_keys.report(self.panel))
            return echo_keys.start(self,arg)
        if cmd==':play':
            if not arg:return json.dumps(self.report())
            if arg not in (*GAMES,'pause','invite','later','ready'):raise ValueError(HELP)
            if arg=='later' and self.panel['mode']:
                raise ValueError('Put the current activity away first')
            if self.panel['mode']=='later' and arg not in ('ready','pause'):
                raise ValueError('Release the choice or put it away first')
            if arg!='pause':
                if (self.task and self.task['active']) or self.s['job'].get('phase') in ('offered','opened','staged'):
                    raise ValueError('Put the shelf aside or finish the desk job first')
                if self.s['guide'] or self.s['teaching'] is not None or self.l.lesson or self.l.study:
                    raise ValueError('Finish the current lesson first')
            if arg=='ready':
                # The same numeric contact used for language drives the board.
                # No speech is necessary, and a report cannot change the choice.
                held=self.l.gravity.contacts.s['latest'].get('plan')
                if self.panel['mode']!='later' or held is None:
                    raise ValueError('No upcoming choice yet')
                self.switch((None,*GAMES)[held['value']],'release')
            else:self.switch(None if arg=='pause' else arg,'operator')
            return json.dumps(self.report())
        if self.panel['mode'] and (cmd in (':shelf',':guide',':show',':offer',':words',':ground',':study')
                                   or (cmd==':bench' and arg=='resume')):
            raise ValueError('Use :play pause before another instrument')
        return super().control(line)

    def tick(self):
        # Contact only when the main channel is unoccupied. Never overwrite
        # telemetry, recalled state or bytes. Writing and echo still take priority.
        self.contact=None
        g=self.panel
        m=g['mode']
        if m in GAMES and not self.inbox and not self.s['draft']:
            b=g['boards'][m]
            a,c=b['lights']
            # Three game indicators, track position, two bead groups,
            # pressure on the previous key and the last physical consequence.
            self.contact=([float(m==k) for k in GAMES]+[float(i==b['x']) for i in range(5)]
                          +[a/4,c/4]+[float(i==b['key']) for i in range(3)]
                          +[max(0,b['feedback']),max(0,-b['feedback'])])
        r=g.get('round')
        cue=(self.inbox[0][1] if r and r['phase']=='listen' and self.inbox
             and self.inbox[0][0]=='outside' else None)
        ok=super().tick()
        if ok and cue is not None and g.get('round') is r:echo_keys.hear(self,cue)
        return ok

    def touch(self,module,inputs,out):
        if self.contact is None:return out
        return out+out.new_tensor(self.contact)@self.panel['sensor']

    def motor(self,p,receiving):
        g=self.panel
        free=g['mode'] and not receiving and not self.s['draft']
        decision=super().motor(p,receiving)
        if not free or decision['guided']:return decision
        # Waiting leaves the hand free. A separate stochastic motor choice is
        # required on every move. No hand action is inferred from a publication.
        with torch.no_grad():
            if decision['action']=='reconsider':
                menu=(*GAMES,'rest')
                waiting=g['mode']=='later'
                c=self.l.gravity.contacts
                first=waiting and 'plan' not in c.s['latest']
                route='choose' if first or g['mode']=='invite' else self.choose('play break',('continue','choose','rest'),p)
                if waiting:
                    if route=='continue':return decision
                    choice=self.choose('play menu',menu,p) if route=='choose' else 'rest'
                    value=0 if choice=='rest' else GAMES.index(choice)+1
                    c.perspective.pick(value)
                    c.patterns.menu=route=='choose'
                    c.frame['plan']=value
                    self.log('play_plan',value=value,previous=c.s['latest'].get('plan'),route=route)
                    print('Ada chose for later',choice,self.l.steps)
                    return decision
                if route=='choose':
                    choice=self.choose('play menu',menu,p)
                    self.switch(None if choice=='rest' else choice,'learner')
                    self.l.gravity.contacts.patterns.menu=True
                elif route=='rest':self.switch(None,'learner')
            elif self.contact is not None and decision['action']=='wait':
                if 'round' not in g or g['round']['phase']=='play':self.move()
        return decision

    def move(self):
        g=self.panel
        m=g['mode']
        b=g['boards'][m]
        # Free play sees only the present H+C vector. It cannot inspect the
        # board, sensor channels, score or a table of correct key assignments.
        z=self.l.state[2][0].detach()
        phi=F.normalize(z-g['center'],dim=0)
        r=g.get('round')
        scores=(g['weights']@phi if r is None else
                echo_keys.scores(g['ear']['weights'],r['traces'],len(r['keys'])))
        probs=(scores/self.cfg.temperature).softmax(0)
        key=int(torch.multinomial(probs,1).item())
        g['seen']+=1
        if r is None:g['center'].lerp_(z,1/(g['seen']-g.get('echo_moves',0)))
        else:g['echo_moves']=g.get('echo_moves',0)+1
        before=dict(b)
        b['moves']+=1
        b['key']=key
        hit=False
        if m=='chimes':
            b['x']=key+1
            effect=None
        else:
            old=b['x']
            b['x']=max(0,min(4,old+key-1))
            goal=sum(b['lights'])
            blocked=key!=1 and b['x']==old
            hit=b['x']==goal and not blocked
            change=abs(old-goal)-abs(b['x']-goal)
            effect=1 if hit else (-1 if blocked else change)
            # Normalized least mean squares on the outcome of the sampled key.
            # No feedback for unplayed keys or for the choice of pastime.
            g['weights'][key].add_(phi,alpha=.35*(effect-float(scores[key])))
            g['updates']+=1
            b['feedback']=effect
            if hit:
                b['hits']+=1
                self.target(m,b)
        # Scores are the pre-sampling readout, before updating the played key.
        raw=scores.tolist()
        self.l.gravity.contacts.board(before,b,m,hit,raw)
        self.log('play_move',mode=m,before=before,contact=self.contact,scores=raw,
                 probabilities=probs.tolist(),key=key,effect=effect,hit=hit,after=dict(b))
        if r is not None:echo_keys.commit(self,key,probs)
