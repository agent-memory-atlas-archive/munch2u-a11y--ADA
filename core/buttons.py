"""Six voluntary communication actions. No matching of incoming or drafted text."""
import json
from pathlib import Path
import math
import subprocess

import torch
from torch.nn import functional as F

import desk
from play import PlayStudio
from purpose import cue_hash

LABELS=('yes','no','Ada','Astra','like','want')
CLIPS=tuple('early/buttons/voice/'+word+'.wav' for word in LABELS)
HELP="""
:buttons                Show the six keys, audio and learning counts
:buttons off|on         Put away or offer the keys. Other speech stays available.
:buttons mute|sound     Keep or remove the speaker sound without changing touch
:buttons test WORD      Preview a clip locally, outside Ada's senses
:reply STEP TEXT        Answer a numbered press through the ordinary writing sense
:good STEP / :bad STEP  Teach that particular press once, when you know its effect
Names and answers are actions under exploration. A press alone is not consent.
"""

class ButtonStudio(PlayStudio):
    def announce(self):
        self.player=None
        self.touch_index=None
        self.traces={}
        super().announce()
        if 'buttons' not in self.s:
            self.s['buttons']=dict(enabled=False,audio=False,waiting=None,new=False,
                pressed=[0]*len(LABELS),marks=[0]*len(LABELS),offers=0,contact=None,
                weights=self.l.net.table.new_zeros(len(LABELS),self.cfg.width))
        if 'center' not in self.keys:
            self.keys.update(center=self.l.state[2][0].detach().clone(),quiet=0,messages=0)
        print('Communication keys ·','  '.join('[ '+x+' ]' for x in LABELS))
        print('Exploring · :buttons · :buttons mute · :buttons off · :quit saves')
        print('Board', 'on' if self.keys['enabled'] else 'off',
              '· sound' if self.keys['audio'] else '· muted')

    @property
    def keys(self):
        return self.s['buttons']

    def board(self):
        g=self.keys
        return dict(labels=list(LABELS),**{k:g[k] for k in
                    ('enabled','audio','waiting','offers','pressed','marks','contact')},
                    motor_coefficients=g['weights'].numel(),voicing=self.player is not None)

    def status(self):
        return dict(super().status(),buttons=self.board())

    def finish_audio(self):
        if self.player is None:return
        proc,details=self.player
        _,err=proc.communicate()
        self.player=None
        self.log('button_audio',**details,exit=proc.returncode,
                 outcome='played' if proc.returncode==0 else 'failed',error=err.decode(errors='replace'))
        if proc.returncode:
            print('Button sound failed ·',err.decode(errors='replace').strip())

    def play_clip(self,key,by):
        clip=CLIPS[key]
        details=dict(at=self.l.steps,by=by,label=LABELS[key],clip=clip)
        if not self.keys['audio'] or not Path(clip).is_file():
            self.log('button_audio',**details,outcome='muted')
            return
        try:
            details['sha']=desk.sha(clip)
            # Only fixed assets. No learner bytes enter an argument or a shell.
            proc=subprocess.Popen(['/usr/bin/pw-play','--volume=0.65',clip],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        except OSError as exc:
            self.log('button_audio',**details,outcome='failed',error=str(exc))
            print('Sound unavailable ·',exc)
            return
        self.player=proc,details
        self.log('button_audio_start',**details,pid=proc.pid,volume=.65)

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        g=self.keys
        if cmd==':help':return super().control(line)+HELP
        if cmd==':buttons':
            if not arg:return json.dumps(self.board())
            if arg in ('on','off'):
                g['enabled']=arg=='on'
            elif arg in ('mute','sound'):
                if arg=='sound' and not all(Path(c).is_file() for c in CLIPS):
                    raise ValueError('Supply the six local WAV files first. See README.')
                g['audio']=arg=='sound'
            elif arg.startswith('test ') and arg[5:].lower() in [x.lower() for x in LABELS]:
                if not g['audio']:raise ValueError('Use :buttons sound first')
                if self.player:raise ValueError('A clip is already playing')
                key=[x.lower() for x in LABELS].index(arg[5:].lower())
                self.play_clip(key,'operator')
                return 'Operator preview only · '+LABELS[key]
            else:raise ValueError(HELP)
            self.log('button_access',control=arg,board=self.board())
            return 'Keys '+('on' if g['enabled'] else 'off')+(' · sound' if g['audio'] else ' · muted')
        if cmd in (':good',':bad') and arg.isdecimal() and int(arg) in self.traces:
            step=int(arg)
            key,phi=self.traces.pop(step)
            value=1. if cmd==':good' else -1.
            w=g['weights'][key]
            prior=float(w@phi)
            # Normalized delta rule on the selected movement. A reply alone
            # never supplies a target, and unnumbered speech marks stay separate.
            w.add_(phi,alpha=(value-prior)/math.sqrt(1+g['marks'][key]))
            g['marks'][key]+=1
            self.log('button_credit',point=step,key=key,value=value,before=prior,after=float(w@phi))
            return f'Marked button {LABELS[key]} at {step}'
        if line==':share off':self.traces.clear()
        return super().control(line)

    @torch.no_grad()
    def label_map(self):
        # Give the hand a starting relation to familiar words. As in paired
        # naming, all spellings start with identical private copies of the live
        # state. No practice targets, public writing, optimizer or RNG changes.
        net=self.l.net
        names=[x.encode() for x in LABELS]
        n=len(names)
        state=tuple(t.detach().expand(-1,n,-1) if i==0 else t.detach().expand(n,*t.shape[1:])
                    for i,t in enumerate(self.l.state))
        features=self.purpose.current+[0.]*8+[0.,0.,0.,1.]+[0.]*8+[-.5,1.,0.,0.]
        x=net.table.new_tensor([features]*n)
        empty=x.new_zeros(n,self.cfg.width)
        totals=torch.zeros_like(empty)
        for i in range(max(map(len,names))):
            b=torch.tensor([word[i] if i<len(word) else -1 for word in names],device=x.device)
            state,_=net(x,b,state,empty,b.new_zeros(n,1,dtype=torch.bool),empty,
                        x.new_zeros(n,1),float(self.s['recall']))
            totals.add_(state[2]*(b>=0)[:,None])
        means=totals/x.new_tensor(list(map(len,names)))[:,None]
        self.keys['directions']=F.normalize(means-means.mean(0),dim=1)
        self.log('button_map',labels=LABELS,dimensions=self.cfg.width)

    def touch(self,module,inputs,out):
        out=super().touch(module,inputs,out)
        if self.touch_index is None or len(out)!=1:return out
        # Proprioception during the audible label's digital echo. No microphone.
        return out+self.keys['directions'][self.touch_index]*math.sqrt(self.cfg.width/len(LABELS))

    def tick(self):
        if self.player and self.player[0].poll() is not None:self.finish_audio()
        g=self.keys
        self.touch_index=None
        outside=False
        if self.inbox:
            src,byte,first=self.inbox[0][:3]
            outside=src=='outside' and g['enabled']
            if src=='outside' and first:
                g['waiting']=None
                g['new']=g['enabled']
                g.pop('arriving',None)
                if outside:g['arriving']=dict(total=torch.zeros_like(g['center']),count=0)
            if src=='echo' and g['contact']:
                self.touch_index=g['contact']['key']
        ok=super().tick()
        # Follow the actual sensory lane, including a numbered reply to a key
        # while a different publication is pending. No message text is retained.
        if ok and outside and 'arriving' in g:
            seen=g['arriving']
            seen['total'].add_(self.l.state[2][0].detach())
            seen['count']+=1
            if byte==10:
                avg=seen['total']/seen['count']
                g['messages']+=1
                if 'mean' not in g:g['mean']=avg.clone()
                g['mean'].lerp_(avg,1/g['messages'])
                g.update(signal=self.l.steps,change=avg-g['mean'])
                del g['arriving']
        if ok and self.touch_index is not None:
            g['contact']['left']-=len(self.l.unpack(byte))
            if not g['contact']['left']:
                self.log('button_sensed',key=self.touch_index,point=g['contact']['point'])
                g['contact']=None
        return ok

    @torch.no_grad()
    def gesture(self,p,occasion):
        g=self.keys
        if 'directions' not in g:self.label_map()
        z=self.l.state[2].detach()
        # Use numerical state only. No prompt search or inspection of a draft.
        # Compare changes against the hand's own running means. Raw common
        # activation previously saturated the same keys across different turns.
        context=F.normalize(z[0]-g['center'],dim=0)
        if 'change' in g:context=context+F.normalize(g['change'],dim=0)
        phi=F.normalize(context,dim=0)
        cost=self.cfg.expect_cost if g['waiting'] is not None else 0.
        key=self.select_button(phi,cost,occasion)
        g['offers']+=1
        if key==len(LABELS):return None
        step=self.l.steps
        cue=dict(anchor=z.cpu(),mix=p['forward_mix'].detach().cpu())
        cue['digest']=cue_hash(cue)
        self.purpose.active[step]=cue
        if self.points is not None:self.points[step]=cue
        self.traces[step]=(key,phi)
        g['waiting']=step
        g['pressed'][key]+=1
        word=LABELS[key]
        echo=(word+'\n').encode()
        g['contact']=dict(point=step,key=key,left=len(echo))
        self.push('echo',echo)
        self.log('button_press',key=key,label=word,digest=cue['digest'],echo_bytes=len(echo))
        print(f'Ada key  [ {word} ]  [{step}]  · exploring')
        self.play_clip(key,'learner')
        return word

    def select_button(self,phi,cost,occasion):
        g=self.keys
        base=g['directions']@phi
        learned=g['weights']@phi
        logits=(base+learned)/self.cfg.temperature
        # Rest has the same initial mass as all six neutral keys together.
        probs=torch.cat((logits-cost,logits.new_tensor([math.log(len(LABELS))]))).softmax(0)
        key=int(torch.multinomial(probs,1))
        self.log('button_choice',occasion=occasion,prior=g['waiting'],base=base.tolist(),
                 learned=learned.tolist(),probabilities=probs.tolist(),selected=key,
                 options=(*LABELS,'rest'),signal=g.get('signal'))
        return key

    def motor(self,p,receiving):
        g=self.keys
        free=(g['enabled'] and self.player is None and not receiving and not self.inbox
              and not self.s['draft'] and not self.panel['mode']
              and (not self.l.lesson or self.l.needs_keys())
              and not self.l.study and not (self.task and self.task['active'])
              and self.s['job'].get('phase') not in ('offered','opened','staged'))
        decision=super().motor(p,receiving)
        action=decision['action']
        if free and not decision['guided'] and action in ('wait','reconsider'):
            g['quiet']+=1
            g['center'].lerp_(self.l.state[2][0].detach(),1/(g['quiet']+1))
        # Writing always wins. Offer a free hand on the first available wait
        # after listening, and independently on spontaneous reconsideration.
        if free and not decision['guided'] and (action=='reconsider' or (g['new'] and action=='wait')):
            g['new']=False
            decision['button']=self.gesture(p,action)
        return decision
