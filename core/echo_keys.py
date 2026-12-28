"""Echo Keys. A partner scores one attempt. The hand sees only neural traces."""
import torch
from torch.nn import functional as F

NAMES=('low','middle','high')
HELP="""
:echo low high          Send a written phrase, then play one key per word
:echo listen high low   Keep the phrase until :echo go or :play pause
:echo try low low       Play without updating the echo hand
:echo                   Show progress without revealing the phrase
Normal play choices remain available. A switch ends an unfinished attempt.
"""

def report(panel):
    skill=panel.get('ear',{})
    q=panel.get('round')
    return dict(rounds=skill.get('rounds',0),updates=skill.get('updates',0),
                coefficients=skill['weights'].numel() if skill else 0,
                phase=q['phase'] if q else 'off',played=len(q['keys']) if q else 0)

def start(life,arg):
    g=life.panel
    if arg=='go':
        if g.get('round',{}).get('phase')!='held':
            raise ValueError('No held phrase')
        g['round']['phase']='play'
        life.log('echo_release',start=g['round']['start'])
        return 'Echo keys ready'
    parts=arg.casefold().split()
    if life.cfg.preview or life.pad or g.get('mode') or any(item[0]=='outside' for item in life.inbox):
        raise ValueError('Use a live visit between messages with the notebook and game put away')
    hold=parts[:1]==['listen']
    learn=parts[:1]!=['try']
    names=parts[int(hold or not learn):]
    if not names or any(s not in NAMES for s in names):
        raise ValueError(HELP)
    life.control(':play chimes')    # Same activity checks as the free instrument.
    if 'ear' not in g:
        trail=life.l.state[7]
        g['ear']=dict(weights=trail.new_zeros(3,2*(trail.shape[-1]-1)),rounds=0,updates=0)
    # Only the partner's scorekeeper consults the expected keys after play.
    g['scorecard']=[NAMES.index(w) for w in names]
    g['round']=dict(start=life.l.steps,phase='listen',hold=hold,learn=learn,
                    frames=[],traces=[],keys=[],probabilities=[])
    line=' '.join(names)
    life.log('echo_offer',text=line,hold=hold,learn=learn)
    life.push('outside',(line+'\n').encode())
    return 'Echo · written cue queued'

@torch.no_grad()
def hear(life,byte):
    # Called AFTER the ordinary outside byte has entered H, C and Trail.
    # Spaces/newline mark boundaries. No byte values or labels in the readout.
    r=life.panel['round']
    if byte not in (32,10):
        r['frames'].append(life.l.state[7][0,0,:-1].detach().clone())
        return
    frames=torch.stack(r['frames'])
    r['frames'].clear()
    # Within-word change removes the sustained component of the stream.
    midpoint=frames.mean(0)
    phi=F.normalize(torch.cat((frames[0]-midpoint,frames[-1]-midpoint)),dim=0)
    r['traces'].append(phi)
    life.log('echo_trace',start=r['start'],index=len(r['traces'])-1,vector=phi.tolist())
    if byte==10:
        r['phase']='held' if r['hold'] else 'play'
        life.log('echo_heard',start=r['start'],phase=r['phase'],count=len(r['traces']))
        if r['hold']:print('Echo · holding · :echo go')

def scores(weights,traces,index):
    return weights@traces[index]

def cancel(life,by):
    g=life.panel
    if 'round' in g:
        r=g.pop('round')
        del g['scorecard']
        life.log('echo_abandoned',start=r['start'],keys=r['keys'],by=by)

@torch.no_grad()
def commit(life,key,probs):
    g=life.panel
    r=g['round']
    r['keys'].append(key)
    r['probabilities'].append(probs.detach().clone())
    if len(r['keys'])<len(r['traces']):return
    # Wait for the entire attempt before evaluating or updating any key.
    expected=g.pop('scorecard')
    hits=[a==b for a,b in zip(r['keys'],expected,strict=True)]
    ear=g['ear']
    weights=ear['weights']
    if r['learn'] and not life.cfg.preview:
        # Signed policy gradient from the sampled moves. Never show the
        # unplayed target to the hand. Only echo coefficients are updated.
        for phi,p,k,hit in zip(r['traces'],r['probabilities'],r['keys'],hits,strict=True):
            grad=-p
            grad[k]+=1.
            weights.add_(torch.outer(grad,phi),alpha=(1. if hit else -1.)/life.cfg.temperature)
            ear['updates']+=1
    ear['rounds']+=1
    life.log('echo_complete',start=r['start'],expected=expected,keys=r['keys'],hits=hits,
             updates=ear['updates'],rounds=ear['rounds'],norm=float(weights.norm()))
    life.result_contact('echo',r['start'],1 if all(hits) else -1)
    print('Echo · played',' '.join(NAMES[k] for k in r['keys']),'·',sum(hits),'of',len(hits),'·',life.l.steps)
    del g['round']
    life.switch(None,'instrument')
