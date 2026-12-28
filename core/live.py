"""Single user-facing entry point for the integrated learner."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid

BASE=Path(__file__).resolve().parent
os.chdir(BASE)
sys.path.insert(0,str(BASE.parent/'operations'))
import torch
import desk
from hardware import Sensors
from learn import Learner
from organism import Life,HELP

ROOT=Path('runs')

def read(p):
    return json.loads(p.read_bytes())

def write(p,v):
    with p.open('x') as f:
        json.dump(v,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    if read(p)!=v:raise ValueError('JSON failed read-back')

def fingerprint(x):
    h=hashlib.sha256()
    def visit(y):
        if isinstance(y,torch.Tensor):
            t=y.detach().cpu().contiguous()
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise ValueError('Nonfinite checkpoint')
            h.update(str((tuple(t.shape),t.dtype)).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(y,dict):
            for k in sorted(y,key=str):
                visit(k)
                visit(y[k])
        elif isinstance(y,(tuple,list)):
            h.update(str((type(y),len(y))).encode())
            for value in y:visit(value)
        else:
            h.update(repr(y).encode()+b'\0')
    visit(x)
    return h.hexdigest()

def hashes(snapshot):
    s=snapshot['learner']
    working=s['state']
    stores=(dict(H_persistent=fingerprint(working[3]),C_persistent=fingerprint(working[4]),
                 H_output=fingerprint(working[5])) if len(working)>=6 else dict(M=fingerprint(working[3])))
    if len(working)>=7:stores['C_thought']=fingerprint(working[6])
    if len(working)==8:stores['attention']=fingerprint(working[7])
    split=8 if 'depth_group' in s else 4
    if 'depth_group' in s:stores['language']=fingerprint(s['language'])
    if 'decoder' in snapshot:
        for part,value in snapshot['decoder'].items():
            stores['decoder_'+part]=fingerprint(value)
    return dict(H=fingerprint(working[0][:split]),C=fingerprint(working[0][split:]),
                feedback=fingerprint(working[1:3]),**stores,
                weights=fingerprint(s['weights']),optimizer=fingerprint(s['adam']),
                stream=fingerprint(snapshot['life']),all=fingerprint(snapshot))

import tempfile
from contextlib import contextmanager
from gravity import Gravity

@contextmanager
def patch_options(path):
    """Only sleep files depend on a reference. Resolve the immutable day
    recorded in this manifest, even if the branch later has a newer head."""
    if path.name!='sleep.pt.zst':
        yield []
        return
    manifest=read(path.parent/'manifest.json')
    cfg=manifest['config']
    parent=manifest['parent']
    if ('sleep_boundary' not in manifest or not cfg.get('consolidate')
            or not all(re.fullmatch('[a-zA-Z0-9_-]+',s or '') for s in (cfg['fork'],parent['run']))):
        raise ValueError('Missing day reference for sleep')
    folder=ROOT/cfg['fork']/parent['run']
    if desk.sha(folder/'verified.json')!=parent['record']:
        raise ValueError('Sleep day receipt mismatch')
    receipt=read(folder/'verified.json')
    base=folder/'state.pt.zst'
    if receipt['hashes']!=manifest['initial'] or desk.sha(base)!=receipt['files']['state.pt.zst']:
        raise ValueError('Sleep day state mismatch')
    with tempfile.NamedTemporaryFile(dir='/dev/shm') as raw:
        subprocess.run(['zstd','-q','-d','-c',str(base)],stdout=raw,check=True)
        yield ['--long=30','--patch-from='+raw.name]

def save_state(path,snapshot,expected):
    # Day saves remain standalone. A night is one lossless difference from
    # its own day. Full state verification still precedes moving the head.
    with tempfile.NamedTemporaryFile(dir='/dev/shm') as temp, patch_options(path) as opts:
        torch.save(snapshot,temp)
        temp.seek(0)
        with path.open('xb') as out:
            subprocess.run(['zstd','-q',*opts,'-c',temp.name],stdout=out,check=True)
            out.flush()
            os.fsync(out.fileno())
    print('Saved bytes',path.stat().st_size)

def read_state(path,device='cpu'):
    if path.suffix=='.zst':
        with tempfile.TemporaryFile(dir='/dev/shm') as temp, patch_options(path) as opts:
            subprocess.run(['zstd','-q','-d',*opts,'-c',str(path)],stdout=temp,check=True)
            temp.seek(0)
            return torch.load(temp,weights_only=True,map_location=device)
    raise ValueError('Expected a compressed checkpoint')

def load_run(d,ptr,device='cpu'):
    if desk.sha(d/'verified.json')!=ptr['record']:
        raise ValueError('Head receipt mismatch')
    rec=read(d/'verified.json')

    state='state.pt.zst'
    if 'sleep.pt.zst' in rec['files']:state='sleep.pt.zst'
    for key in (state,'events.jsonl','manifest.json'):
        if desk.sha(d/key)!=rec['files'][key]:raise ValueError('File mismatch '+key)
    saved=read_state(d/state,device)
    if hashes(saved)!=rec['hashes']:raise ValueError('State mismatch')
    return saved,rec

def config():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--init',action='store_true',help='Create and verify an untrained learner on CPU, then exit')
    parser.add_argument('--fork',help='Create a new live branch from a local save')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--context-pulses',type=int,default=argparse.SUPPRESS,
                        help='Return horizon in actual pulses, set on a new waking fork')
    parser.add_argument('--sleep',nargs='+',type=int,metavar='POINT',
                        help='Consolidate selected answered events from a saved day into a fresh --fork destination')
    parser.add_argument('--affinity',type=float,default=argparse.SUPPRESS)
    parser.add_argument('--confirmation',type=float,default=argparse.SUPPRESS)
    cfg=parser.parse_args()
    for name in ('affinity','confirmation'):
        if hasattr(cfg,name) and (not cfg.fork or cfg.sleep or not 0<=getattr(cfg,name)<=1):
            parser.error('Set a boost in [0,1] only on a new waking fork')
    if hasattr(cfg,'context_pulses') and (cfg.context_pulses<1 or not cfg.fork or cfg.sleep):
        parser.error('--context-pulses requires a positive value and a fresh waking fork')
    if any(not re.fullmatch('[a-zA-Z0-9_-]+',s) for s in (cfg.name,cfg.fork or cfg.name)):
        parser.error('Invalid branch name')
    if sum(map(bool,[cfg.init,cfg.fork,cfg.verify,cfg.preview]))>1:parser.error('Choose one mode')
    if cfg.sleep and (not cfg.fork or len(set(cfg.sleep))!=len(cfg.sleep)):
        parser.error('Sleep needs a new name, --fork DAY and distinct answered points')
    return cfg

def feed(q):
    for line in sys.stdin:
        q.put(line.rstrip('\r\n'))
    q.put(':quit')

def commit(d,head,tag,snap,end,final):
    state='sleep.pt.zst' if 'sleep_boundary' in read(d/'manifest.json') else 'state.pt.zst'
    save_state(d/state,snap,end)
    copy=read_state(d/state)
    if hashes(copy)!=end:raise RuntimeError('Independent reload failed')
    files={k:desk.sha(d/k) for k in ('manifest.json','events.jsonl',state)}
    # The desk stores the three checked sizes as a tuple. Only the JSON
    # receipt represents them as a list. Leave the hashed learner untouched.
    if 'checked_sizes' in final.get('job',{}):
        job=final['job']
        final=dict(final,job=dict(job,checked_sizes=list(job['checked_sizes'])))
    write(d/'verified.json',dict(summary=final,hashes=end,files=files))
    nxt=dict(run=tag,record=desk.sha(d/'verified.json'))
    write(d/'next.json',nxt)
    os.replace(d/'next.json',head)
    assert read(head)==nxt
    print('Saved and verified',d,'· pulse',final['step'],'·',files[state])

def main():
    cfg=config()
    torch.set_num_threads(2)
    branch=ROOT/cfg.name
    head=branch/'head.json'
    if cfg.verify:
        ptr=read(head)
        _,receipt=load_run(branch/ptr['run'],ptr)
        print(json.dumps(receipt,indent=2))
        return
    branch.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (cfg.init or cfg.fork) and head.exists():
        raise SystemExit('Branch already exists. Choose a new name or omit --init to resume.')
    files=[Path('../ada'),Path('defaults.json'),Path('trail-school.txt'),
           *Path('.').glob('*.py'),*Path('../operations').rglob('*.py'),
           *Path('early/life-skills').glob('*.txt')]
    src={str(f):desk.sha(f) for f in sorted(files)}
    if cfg.init:
        ptr=None
        prior=dict(config=read(Path('defaults.json')),initial_step=0)
    else:
        parent=ROOT/(cfg.fork or cfg.name)
        if not (parent/'head.json').exists():
            raise SystemExit('No saved learner. Create one with --name NAME --init first.')
        ptr=read(parent/'head.json')
        path=parent/ptr['run']
        prior=read(path/'manifest.json')
        if prior['source']!=src:
            raise ValueError('Source differs from the saved learner. Restore its checkout or initialize a new branch.')
    options=prior['config'].copy()
    options.update(vars(cfg))
    options.setdefault('context_pulses',512)
    options.setdefault('affinity',.10)
    options.setdefault('confirmation',.05)
    options.update(crossing=True,notebook=True,rhythm=True,balance=True,choices=True,kinds=True,voices=True,listening=True,perspective=True,ongoing=True,follow=True,verbs=True,times=True,moments=True,degrees=True,vocabulary=True,direct=True,relations=True,gravity=True,lexical=False,classroom=False,
                   expression_control=True,expand=False,consolidate=bool(cfg.sleep),text_slots=None)
    cfg=argparse.Namespace(**options)
    torch.manual_seed(cfg.seed)
    if cfg.init:
        sensor=None
        device='cpu'
        old=dict(learner={},life=None)
    else:
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,name',
                                    '--format=csv,noheader'],text=True).strip()
        if gpu:raise SystemExit('GPU in use. Save and close the other session first. '+gpu)
        if not torch.cuda.is_available():raise SystemExit('CUDA required')
        torch.backends.cuda.matmul.allow_tf32=True
        torch.cuda.set_device(0)
        props=torch.cuda.get_device_properties(0)
        device=props.name
        sensor=Sensors(str(props.uuid))
        old,rec=load_run(path,ptr,'cuda')
        for ref in rec['summary']['notebook']['topics'].values():desk.saved_page(ref)
        if 'history' not in old['learner']['language']['gravity']:
            raise ValueError('Unexpected temporal graph')
    tag=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]
    d=branch/('preview-'+tag if cfg.preview else tag)
    d.mkdir()
    journal=(d/'events.jsonl').open('x',buffering=1)
    def record(event,**info):
        row=dict(event=event,step=learner.steps,ns=time.monotonic_ns())
        row.update(info)
        journal.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')

    from inflection import InflectedLearner
    from notebook import HELP as NOTES_HELP
    from trail import TrailStudio, HELP as TRAIL_HELP
    learner=InflectedLearner(cfg,old['learner'],record)
    life=TrailStudio(cfg,learner,sensor,d,record,old['life'])
    def snapshot():
        return dict(learner=learner.export(),life=life.snapshot())
    if not cfg.init:
        initial=hashes(snapshot())
        if initial!=rec['hashes']:raise ValueError('Loaded optimizer, stream or model changed')
    life.connect()
    del old
    if not cfg.init and hashes(snapshot())!=initial:raise ValueError('Attaching roots changed the inherited learner')
    decoder_count=0
    def manifest(params):
        return dict(source=src,device=device,parameters=params,decoder_parameters=decoder_count,
          config=vars(cfg),parent=ptr,initial=initial,initial_step=learner.steps,
          rate=learner.optim.param_groups[0]['lr'],pytorch=str(torch.__version__))

    if cfg.sleep:
        # Reuse the learner's existing graph update, without waking the pulse,
        # consuming observations, growing a layer or changing either chamber.
        summary=rec['summary'].copy()
        # A quiet wait may start a new private draft before :quit lands.
        # Its pending pen bytes must travel with the recurrent state untouched.
        if (prior['config'].get('consolidate') or any(row[0]!='pen' for row in life.inbox)
            or summary['pending_replies'] or summary['left'] or summary['job']
            or summary['play']['mode'] or summary['notebook']['session']
            or life.s['trail']['current'] or life.s['trail']['series']
            or life.s.get('guide') or life.s.get('teaching') is not None or learner.lesson):
            raise ValueError('Sleep requires a quiet day save with all activities closed')
        traces=life.s.get('associations',[])
        selected=set(cfg.sleep)
        study=[t for t in traces if t['point'] in selected]
        keep=[t for t in traces if t['point'] not in selected]
        if (len(study)!=len(selected) or {t['point'] for t in study}!=selected
                or min(selected)<=prior['initial_step'] or max(selected)>learner.steps):
            raise ValueError('Choose distinct completed replies from this day only')
        if sensor.read()['raw']['gpu_C']>=cfg.thermal:
            raise SystemExit('Thermal stop. Parent preserved.')
        sensor.close()
        write(d/'manifest.json',dict(manifest(prior['parameters']),sleep_boundary=prior['initial_step']))
        original=learner.net.edges.detach().clone()
        change=learner.consolidate(study)
        # Restore the old values in a temporary view. The entire remaining
        # snapshot, down to the RNG and both recurrent stores, must match.
        original[:,:,0].copy_(learner.net.edges.detach()[:,:,0])
        check=snapshot()
        check['learner']['weights']['edges']=original
        if hashes(check)!=initial:raise ValueError('Sleep modified unrelated state')
        if keep:life.s['associations']=keep
        else:life.s.pop('associations')
        summary['shared_exchanges']=len(keep)
        snap=snapshot()
        end=hashes(snap)
        if end['weights']==initial['weights']:raise ValueError('No graph update')
        record('consolidated',**change,retained=[t['point'] for t in keep])
        record('stop',reason='consolidated',summary=summary)
        journal.close()
        print('Consolidated',json.dumps(change))
        commit(d,head,tag,snap,end,summary)
        return

    slots=cfg.attention_slots
    if cfg.grow and not (cfg.init or cfg.consolidate or cfg.expand or cfg.preview):
        before_growth=initial
        boundary=prior.get('sleep_boundary',prior['initial_step'])
        if sensor.read()['raw']['gpu_C']>=cfg.thermal:
            raise SystemExit('Thermal stop. Parent preserved.')
        if life.s.get('addressed') or learner.study or life.s.get('guide') or life.s.get('teaching') is not None or getattr(learner,'lesson',None):
            change=dict(added=0,reason='unfinished exchange or practice')
        else:
            change=learner.develop(life.s.get('associations',[]),boundary)
        # Remove only the newly appended tensors and empty Adam group from
        # a temporary view. Everything else must still match the parent.
        if change['added']:
            check=snapshot()
            core=check['learner']
            last=len(learner.net.contrasts)-1
            prefix=f'contrasts.{last}.'
            core['weights']={k:v for k,v in core['weights'].items() if not k.startswith(prefix)}
            core['adam']=dict(core['adam'],param_groups=core['adam']['param_groups'][:-1])
            if hashes(check)!=before_growth:
                raise ValueError('Growth changed existing learner state')
            del check,core,life.s['associations']
        record('growth',**change,after=hashes(snapshot()),boundary=boundary)
        print('Growth check ·',change['reason'],'· added',change['added'],'trainable parameters')
    if cfg.reciprocal:
        learner.net.reciprocal=True
        branches=sum(len(b.regions) for b in learner.net.contrasts)
        # The reciprocal path becomes active after experience grows a contrast.
        print('Grown connections ·',branches,'· both directions')
        record('reciprocal_enabled',branches=branches,inherited=prior['config']['reciprocal'])

    learner.net.flow.scaled=cfg.scaled
    learner.net.flow.native=True
    learner.net.flow.inner=True
    if cfg.init:
        life.s['expression_control']=dict(previous=[0.]*6,last=None)
    life.purpose.start()
    if bool(slots)!=(learner.attention_group is not None):
        raise ValueError('Observation trail and manifest disagree')
    if cfg.attention_slots:
        if not slots:
            learner.attach_attention()
            learner.state=(*learner.state,learner.net.attention.blank())
        trail=learner.net.attention
        trail.enabled=not cfg.without_attention
        record('attention_start',inherited=bool(slots),enabled=trail.enabled,
               slots=trail.slots,group=learner.attention_group,trail=fingerprint(learner.state[7]),
               parameters=sum(p.numel() for p in trail.parameters()))
        print('Ordered neural observations',trail.slots,'· read',trail.enabled)
    if cfg.preview and cfg.buttons:life.s['buttons']['audio']=False

    learner.gravity=Gravity(life)
    print('Shared concepts · :concepts [word] ·',learner.gravity.concepts.describe(''))
    from turns import Turns
    life.turns=Turns(life)
    print('Action memory ·',cfg.context_pulses,'pulses · :turns')
    print('Independent expression · :timing STEP speak|private|wait')
    learner.gravity.s.update(previous_temp=None,direction=0)
    record('membrane_start',**learner.gravity.report())
    print('Gravity · byte input · spoken forms from outside writing · :gravity',learner.gravity.report())
    if cfg.bench:life.announce()
    params=sum(t.numel() for t in learner.net.parameters())
    assert all(t.requires_grad for t in learner.net.parameters())
    if cfg.init:
        # Only construct the modules and empty stores. No tick, sample or lesson.
        snap=snapshot()
        initial=hashes(snap)
        write(d/'manifest.json',manifest(params))
        final=life.status()
        net=learner.net
        parts={}
        for name,weight in net.named_parameters():
            group=name.partition('.')[0]
            parts[group]=parts.get(group,0)+weight.numel()
        final['architecture']=dict(parameters=params, by_module=parts, H=len(net.h), C=len(net.c),
            width=net.d, state_shapes=[list(x.shape) for x in learner.state],
            regional_edges=list(net.edges.shape), contrasts=len(net.contrasts),
            concepts=learner.gravity.concepts.describe(''))
        print(json.dumps(final['architecture'],indent=2))
        record('initialized',summary=final)
        journal.close()
        commit(d,head,tag,snap,initial,final)
        return
    write(d/'manifest.json',manifest(params))
    print('Ada · integrated ·',params,'trainable ·',device)
    if cfg.maturing_edges:
        print('Graph · support discounts the applied edge step')
    print('Live',d,'·',('resumed' if ptr else 'random initialization'),'· pulse',learner.steps)
    if cfg.preview:
        print('Preview · no optimizer or saved changes · :quit ends the session')
        torch.set_grad_enabled(False)
    elif not cfg.expand:print('Plain writing enters the stream. :help for controls. :quit saves.')
    q=queue.Queue()
    stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_: stop.set())
    reason='signal'

    threading.Thread(target=feed,args=(q,),daemon=True).start()
    print('Echo Keys · :echo low high · :echo listen · :echo go')
    print('Ready')
    while not stop.is_set():
        try:
            line=q.get_nowait()
        except queue.Empty:
            line=None
        if line is not None:
            record('input',text=line)
            if line==':quit':
                reason='quit'
                break
            if line:
                try:
                    if cfg.preview and line.split(' ',1)[0] in (':shelf',':offer',':bench',':guide',':good',':bad'):
                        raise ValueError('Preview keeps file and credit controls closed')

                    word,_,arg=line.partition(' ')
                    if word==':turns':answer=json.dumps(life.turns.status())
                    elif word==':concepts':answer=json.dumps(learner.gravity.concepts.describe(arg.strip()))
                    elif word==':gravity':answer=learner.gravity.control(arg)
                    elif word==':listen':answer=learner.gravity.listen(arg)
                    elif word==':voice':answer=learner.gravity.contacts.perspective.teach(arg)
                    elif word==':label':answer=learner.gravity.contacts.teach(arg)
                    elif word==':join':answer=learner.gravity.contacts.verbs.teach(arg)
                    elif word==':when':answer=learner.gravity.contacts.moments.teach(arg)
                    elif word==':need':
                        if arg and life.pad:raise ValueError('Close the notebook before changing the goal')
                        answer=learner.gravity.contacts.moments.goal(arg)
                    elif word==':help':
                        answer=TRAIL_HELP+NOTES_HELP+' · :timing STEP speak|private|wait · :listen FROM TO TEXT · :voice PULSE CHANNEL TOPIC ... *WORD [tail] · :join PULSE ROLE WORD [DETAIL] · :join PULSE frequency WORD CHANNEL · :join PULSE absence WORD CONTRAST · :gravity verbs · :when PULSE CHANNEL ROLE TIME BASE · roles 0 previous, 1 result, 2 current, 3 opening. :need N sets the distinct question goal for pages. :gravity moments shows learning. Use :label PULSE CHANNEL TOPIC WORD or :label PULSE CHANNEL TOPIC [modifier] *word [noun]. Join topic words with +. :gravity degrees shows learning. :gravity senses shows recent measurements. Plain writing teaches words. ? marks questions. :concepts [word] · :turns · :gravity [word|*|history|kinds|voices|patterns|balance] inspects links. :scene :status :buttons :play :pace :auto :offer :withdraw :guide :share :reply :good :bad :clear :quit'
                    elif word in (':study',':stream',':tokens',':words',':show',':refer',':pairs',':contrast',':compare',':follow',':mend',':ground',':tone',':tone-ground'):
                        raise ValueError('Use ordinary writing for the listening graph')
                    else:answer=life.control(line)
                    record('operator',result=answer)
                    print(answer)
                except ValueError as e:
                    record('declined',why=str(e))
                    print('Unavailable',e)
        if not life.tick():
            print('Thermal stop. Previous head retained.')
            journal.close()
            sensor.close()
            return
    sensor.close()
    if cfg.buttons and not cfg.consolidate:life.finish_audio()
    learner.finish(force=True)
    life.detach()
    final=life.status()
    record('stop',reason=reason,summary=final)
    journal.close()
    snap=snapshot()
    end=hashes(snap)
    if cfg.preview:
        if end['weights']!=initial['weights'] or end['optimizer']!=initial['optimizer'] or read(head)!=ptr:
            raise ValueError('Preview failed immutability checks')

        write(d/'preview.json',dict(summary=final,initial=initial,after=end,head=ptr))
        print('Preview ended · saved head unchanged',d)
        return
    commit(d,head,tag,snap,end,final)

if __name__=='__main__':
    main()
