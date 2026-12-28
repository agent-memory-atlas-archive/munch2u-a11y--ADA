"""Live I/O. Operator controls never arise from text, the draft or a book."""
import collections
import hashlib
import json
import math
import subprocess
import time
import torch
from torch.nn import functional as F
import desk
import expression_control as gates
from hardware import SCALES
from mind import ACTIONS,EDITS
from learn import rms

HELP="""Ordinary text enters the digital sense. Ada alone chooses when to speak.
:status               Inspect this learner
:share on|off         Number Ada's spontaneous acts for replies during this visit
:reply STEP TEXT      Point to an earlier numbered act while writing normally
:timing STEP speak|private|wait  Teach whether to share, only formulate, or stay quiet
:study N              Add N passes over the authored handwriting primer
:words X | Y          Practise reading and spelling these forms once without a speech target
:offer NAME.txt       Permit one read, one preview and one check on a Books file
:withdraw             Revoke the current offer
:guide read           Demonstrate an available action on the real file
:guide stage blanks   Choose blanks, distinct, questions or shortest for a demonstration
:guide check          Demonstrate checking and delivering the current preview
:show TEXT            Demonstrate writing and publishing, explicitly marked as teaching
:good / :bad          Credit the latest unmarked free publication or file act
:pace SECONDS / :auto Set or release manual measurement pacing
:recall on|off        Change the internal fast read for live operation, writes continue
:clear                Discard an unfinished motor draft
:quit                 Save, reload, verify and exit"""

def pick(logits,options,temperature):
    scores=logits.detach()[0]
    valid=torch.tensor(options,device=scores.device)
    probs=(scores[valid]/temperature).softmax(0)
    n=torch.multinomial(probs,1).item()
    return options[n],float(probs[n])

def next_bytes(buf):
    # Valid printable UTF-8 motor bandwidth. No word list.
    if not buf or buf[-1]<128:
        return list(range(32,127))+list(range(194,245)),True
    idx=len(buf)-1
    while idx>=0 and 128<=buf[idx]<192:
        idx-=1
    lead=buf[idx]
    count=2 if lead<224 else 3 if lead<240 else 4
    if len(buf)-idx==count:
        return list(range(32,127))+list(range(194,245)),True
    lo,hi=128,192
    if idx==len(buf)-1:
        if lead==224:lo=160
        if lead==237:hi=160
        if lead==240:lo=144
        if lead==244:hi=144
    return list(range(lo,hi)),False

class Life:
    def __init__(self,cfg,learner,sensors,root,record,data):
        self.cfg,self.l,self.sensors,self.root,self.log=cfg,learner,sensors,root,record
        self.s=data or dict(interval=cfg.interval,manual=None,recall=True,last=0,
                          draft=[],incoming=[],guide=None,job={},teaching=None,
                          anchor=None,held=None,returning=None,counts={},outcome=None)
        self.inbox=collections.deque(self.s.pop('incoming'))
        self.due=0
        self.measure=None
        self.wake=0
        self.idle=0
        self.stats={}
        # Explicit operator marks keep their old controls. Automatic action
        # traces live in the saved stream independently of this interface.
        self.points=None
        self.purpose=None
        if cfg.purpose:
            from purpose import Purpose
            self.purpose=Purpose(self)

    def snapshot(self):
        return dict(self.s,incoming=list(self.inbox))

    def push(self,source,blob,front=False):
        if not blob:
            return
        if front:
            self.inbox.extendleft((source,b,i==0) for i,b in reversed(list(enumerate(blob))))
        else:
            self.inbox.extend((source,b,i==0) for i,b in enumerate(blob))

    def status(self):
        s,l=self.s,self.l
        memory=(dict(H_persistent_rms=rms(l.state[3]),C_persistent_rms=rms(l.state[4]),
                     difference_rms=rms(l.state[3]-l.state[4]))
                if l.persistence_group is not None else dict(M_rms=rms(l.state[3])))
        if l.thought_group is not None:memory['thought_rms']=rms(l.state[6])
        if l.language is not None:memory['language']=l.language.report()
        if hasattr(l,'lexical'):memory['lexical']=l.lexical.report()
        memory['gravity']=l.gravity.report()
        return dict(step=l.steps,updates=l.updates,practice=l.passes,left=l.study,
                    queued=len(self.inbox),draft_bytes=len(s['draft']),period=s['interval'],
                    manual=s['manual'],recall=s['recall'],**memory,
                    job=s['job'],counts=s['counts'],latest=self.stats,
                    peak_MiB=None if self.cfg.init else round(torch.cuda.max_memory_allocated()/2**20,1),
                    sharing=self.points is not None,points=len(self.points or ()),
                    pending_replies=len(s.get('addressed',{})),
                    shared_exchanges=len(s.get('associations',())),
                    **({'expectations':self.purpose.status()} if self.purpose else {}))

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        s,l=self.s,self.l
        if not line.startswith(':'):
            self.push('outside',(line+'\n').encode())
            return 'Observed writing queued'
        if cmd==':help':
            return HELP+('\n:tokens [["earlier line","outside text",quiet_pulses,"line to practice"], ...] Private BPE page. Empty earlier line or outside text is allowed.' if self.cfg.flow else '')
        if hasattr(l,'lexical'):
            if cmd==':rehearse':
                if not arg.isdecimal():raise ValueError('Use :rehearse PASSES')
                return l.lexical.settle(int(arg))
            if cmd==':stream' and getattr(l.lexical,'_remaining',0):
                raise ValueError('Finish the current rehearsal before another page')
            if cmd==':withdraw':l.lexical.outcome({})
            if cmd in (':clear',':show'):l.lexical.s.pop('developing',None)
        if cmd==':status':
            return json.dumps(self.status(),ensure_ascii=True)
        if cmd==':share' and arg in ('on','off'):
            if arg=='off':
                self.points=None
                if self.purpose:self.purpose.release()
                return 'Shared interval ended'
            if self.points is None:self.points={}
            return 'Shared interval active'
        if cmd==':reply':
            number,_,text=arg.partition(' ')
            cue=(self.points or {}).get(int(number)) if number.isdecimal() else None
            if cue is None and self.purpose and number.isdecimal():
                cue=self.purpose.point(int(number))
            if number.isdecimal():
                cue=cue or self.turns.address(int(number))
                if l.steps-int(number)>=self.turns.limit:
                    raise ValueError('That action is outside the pulse window')
            if not text.strip() or cue is None:
                raise ValueError('Use :reply STEP TEXT for an active numbered event')
            point=int(number)
            data=(text+'\n').encode()
            ids=data
            s.setdefault('addressed',{})[l.steps]=dict(point=point,remaining=len(ids),
                anchor=cue['anchor'].to(l.device),mix=cue['mix'].to(l.device))
            self.inbox.extend(('outside',b,i==0,l.steps) for i,b in enumerate(ids))
            self.log('address',point=point,bytes=len(data),digest=cue['digest'])
            return f'Observed writing queued for {point}'
        if cmd==':stream' and self.cfg.native and not arg:
            return 'Use :stream [[["outside","text"],["say","line"],["pause",5],["say","continuation"]], ...]'
        if (cmd==':tokens' and self.cfg.flow) or (cmd==':stream' and self.cfg.native):
            if self.cfg.preview or l.study or l.lesson or s['guide'] or s['teaching'] is not None:
                raise ValueError('Use a learning session between lessons')
            if self.cfg.native:
                from native import prepare
                l.token_page=prepare(l.net.flow.codec,arg,cmd==':tokens',hasattr(l,"lexical"))
            else:
                from flow import prepare
                l.token_page=prepare(l.net.flow.codec,arg)
            l.study=1
            return 'Token practice queued'
        if cmd==':words':
            return l.practice_words(arg)
        if cmd==':study':
            if l.word_lesson is not None or l.token_page is not None:raise ValueError('Finish the current page first')
            n=int(arg)
            if n<=0:raise ValueError('Choose a positive number of passes')
            l.study+=n
            return f'Handwriting passes pending {l.study}'
        if cmd==':recall' and arg in ('on','off'):
            s['recall']=arg=='on'
            return 'Numerical read '+arg
        if cmd==':auto':
            s['manual']=None
            return 'Learner sets pace'
        if cmd==':pace':
            t=float(arg)
            if not self.cfg.fast<=t<=self.cfg.slow:raise ValueError('Outside configured pace range')
            s['manual']=t
            return 'Manual pace '+arg
        if cmd==':timing':
            number,_,choice=arg.partition(' ')
            if not self.purpose or not number.isdecimal() or choice not in ('speak','private','wait'):
                raise ValueError('Use :timing STEP speak|private|wait with a numbered publication')
            return self.purpose.timing_credit(int(number),choice)
        if cmd in (':good',':bad'):
            if arg:
                if not self.purpose or not arg.isdecimal():
                    raise ValueError('Numbered credit requires a purpose branch and a step')
                return self.purpose.mark(int(arg),1. if cmd==':good' else -1.)
            step=l.mark(1 if cmd==':good' else -1)
            if step is None:raise ValueError('No unmarked free file act or publication')
            return 'Marked step '+str(step)
        if cmd==':withdraw':
            self.inbox=collections.deque(x for x in self.inbox if x[0] not in ('offer','file','preview'))
            s.update(job={},guide=None,anchor=None,outcome=None)
            if self.purpose:self.purpose.withdraw()
            return 'Offer withdrawn'
        if cmd==':offer':
            if s['job'].get('phase') in ('offered','opened','staged'):
                raise ValueError('Withdraw the unfinished offer first')
            job=desk.offer(arg)
            if hasattr(l,'lexical'):l.lexical.outcome({})
            s['job']=job
            if self.purpose:self.purpose.offer()
            self.push('offer',(arg+'\n').encode())
            return 'Available '+arg+' · '+job['sha']
        if l.language is not None and cmd in (':clear',':show',':guide'):
            l.language.cancel()
        if cmd==':clear':
            l.gravity.revised([])
            s.update(teaching=None,guide=None,draft=[])
            if self.purpose:self.purpose.s.pop('voicing',None)
            return 'Draft cleared by operator'
        if s['teaching'] is not None or s['guide']:
            raise ValueError('Demonstration already pending')
        if cmd==':show' and arg:
            l.gravity.revised([])
            s.update(teaching=list(arg.encode()),draft=[])
            if self.purpose:self.purpose.s.pop('voicing',None)
            return 'Teacher demonstration queued'
        if cmd==':guide':
            name,_,op=arg.partition(' ')
            if name not in ACTIONS or name in ('compose','publish','revise','discard'):
                raise ValueError('Use :show for writing')
            if name=='stage' and op not in EDITS:raise ValueError('Choose '+' '.join(EDITS))
            if name!='stage' and op:raise ValueError('Unexpected argument')
            if ACTIONS.index(name) not in self.legal(False,True,ignore_draft=True):
                raise ValueError('This action is unavailable')
            l.gravity.revised([])
            s.update(guide=[name,op or None],draft=[])
            if self.purpose:self.purpose.s.pop('voicing',None)
            return 'Teacher action queued'
        raise ValueError('Unknown control. Use :help')

    def legal(self,receiving,complete,ignore_draft=False):
        s=self.s
        ids=[0,1,2]
        if receiving:
            return ids
        ids.append(3)
        if s['draft'] and not ignore_draft:
            ids.extend((4,6))
            if complete:ids.append(5)
        ids.append(7 if s['held'] is None else 8)
        op={'offered':9,'opened':10,'staged':11}.get(s['job'].get('phase'))
        if op is not None:ids.append(op)
        return ids

    def motor(self,p,receiving):
        s,l=self.s,self.l
        if self.purpose:self.purpose.route=None
        byte=edit=prob=None
        graph=l.language
        form={}
        if graph is not None and receiving:graph.cancel()
        guided=False
        if not receiving and s['teaching'] is not None:
            guided=True
            if s['teaching']:
                idx=3
                byte=s['teaching'].pop(0)
            else:
                idx=5
                s['teaching']=None
        elif not receiving and s['guide']:
            guided=True
            name,edit=s['guide']
            s['guide']=None
            idx=ACTIONS.index(name)
        else:
            alphabet,complete=next_bytes(s['draft'])
            legal=self.legal(receiving,complete)
            if self.purpose:self.purpose.adjust(p,legal,self.cfg.temperature)
            if l.verbal:
                l.gravity.steer(p,s['draft'],legal,alphabet)
            elif 3 in legal:
                # A silent pulse leaves file work, movement, pace and recall
                # in competition. Only the pen's mass moves to free waiting.
                z=p['motor'].detach().clone()/self.cfg.temperature
                z[0,0]=torch.logaddexp(z[0,0],z[0,3])
                p['motor']=z*self.cfg.temperature
                legal.remove(3)
            idx,prob=pick(p['motor'],legal,self.cfg.temperature)
            if idx==3:byte,form=l.gravity.choose(p,s['draft'],alphabet)
            if idx==5:
                # Decide at completion, using the current state. Settle a
                # private draft via the existing non-public discard action
                # before any address, receipt, echo or observer is created.
                v=self.purpose.s['voicing']
                focus=l.gravity.s['utterance']
                trace=s['expression_control']
                x=gates.finish(focus,v['role'],trace['last'])
                public,chance,frame=l.net.expression_control.share.decide(x,l.state)
                trace['last']=[focus['axis'],focus['value']]
                form['completion']=dict(start=v['start'],public=public,chance=chance,
                                        bytes=len(s['draft']),proposal_prob=prob)
                prob*=chance if public else 1.-chance
                if public:v['release_frame']=frame.cpu()
                else:
                    l.gravity.finish(False)
                    idx=6
            if idx==10:
                scores=self.purpose.choose_edit(p) if self.purpose else p['edit']
                op,_=pick(scores,list(range(len(EDITS))),self.cfg.temperature)
                edit=EDITS[op]
        if graph is not None and (idx!=3 or guided):graph.cancel()
        if guided:
            l.teach(p,idx,edit,byte)
        name=ACTIONS[idx]
        cue=None
        if (self.points is not None or self.purpose) and not guided and name in ('publish','read','stage','check'):
            anchor=l.state[2].detach().cpu()
            mix=p['forward_mix'].cpu()
            digest=hashlib.sha256(anchor.numpy().tobytes()+mix.numpy().tobytes()).hexdigest()
            cue=dict(anchor=anchor,mix=mix,digest=digest)
            if self.points is not None:self.points[l.steps]=cue
            self.log('point',action=name,digest=digest)
        if graph is not None and (idx in (4,5,6) or (idx==3 and not s['draft'])):
            graph.state['active'].pop('pen',None)
        if hasattr(l,'lexical') and not guided and name in ('compose','publish','discard'):
            l.lexical.after(name,bytes(s['draft']))
        s['last']=idx
        key=('teacher/' if guided else '')+name
        s['counts'][key]=s['counts'].get(key,0)+1
        if name=='pace':
            value=p['aux'][0,0].sigmoid()
            l.pending_pace=value
            s['interval']=self.cfg.fast+float(value.detach())*(self.cfg.slow-self.cfg.fast)
        elif name=='compose':
            if self.purpose:
                self.purpose.write(p,byte)
                if not s['draft'] and self.open_frame is not None:
                    self.purpose.s['voicing']['verbal_frame']=self.open_frame.cpu()
                if 'form_start' in form:
                    self.purpose.s['voicing'].setdefault('used_forms',[]).append(form['form_start'])
            raw=form.get('emitted',[byte])
            if self.purpose and len(raw)>1:
                v=self.purpose.s['voicing']
                v['form_bytes'].extend(raw[1:])
                v['frames'].extend([v['frames'][-1]]*(len(raw)-1))
            self.push('pen',bytes(raw),True)
            s['draft'].extend(raw)
        elif name=='revise':
            form=l.gravity.undo(s['draft'])
            if self.purpose:
                # Spelling credit belongs to the old wording. A correction
                # inside a draft leaves the original timing decision intact.
                old=self.purpose.s.pop('voicing',{})
                if s['draft'] and 'opening' in old:
                    self.purpose.s['voicing']={k:old[k] for k in ('role','start','opening','verbal_frame') if k in old}
        elif name=='discard':
            s['draft']=[]
            l.gravity.revised([])
            if self.purpose:self.purpose.s.pop('voicing',None)
        elif name=='publish':
            raw=bytes(s['draft'])
            text=raw.decode()
            if not guided:
                from language_graph import WORDS
                self.turns.publication(p,l.gravity.s['utterance'],
                    [w.casefold() for w in WORDS.findall(text)],v['release_frame'])
            l.gravity.finish(True)
            s['draft']=[]
            self.log('publication',text=text,guided=guided,byte_count=len(raw),silent_before=self.idle)
            if self.purpose:self.purpose.publish(cue,guided)
            suffix=f'  [{l.steps}]' if not guided and (self.points is not None or self.purpose) else ''
            print('Teacher' if guided else 'Ada',json.dumps(text,ensure_ascii=True)+suffix)
            self.push('echo',raw+b'\n')
        elif name=='hold':
            s['held']=l.state[2]
        elif name=='resume':
            s['returning']=s['held']
            s['held']=None
        elif name in ('read','stage','check'):
            try:
                receipt,data=desk.act(s['job'],name,edit,l.steps,self.root,guided)
                l.gravity.contacts.patterns.file(receipt)
                source='file' if name=='read' else 'preview'
                self.push(source,data)
                s['outcome']=[1.,float(name!='read'),float(name=='check')]
            except (ValueError,OSError,subprocess.CalledProcessError) as error:
                receipt=dict(action=name,guided=guided,error=str(error))
                s['job']['phase']='refused'
                s['outcome']=[0.,0.,0.]
            self.log('desk',**receipt)
            if self.purpose:self.purpose.result(receipt)
            if hasattr(l,'lexical'):l.lexical.outcome(receipt)
            print('Teacher tool' if guided else 'Ada tool',json.dumps(receipt))
            s['anchor']=l.state[2]
            l.add('effect',F.binary_cross_entropy_with_logits(p['aux'][0,3:6],
                  p['aux'].new_tensor(s['outcome'])))
        if not guided and name in ('publish','read','stage','check'):
            l.remember_action(idx,edit)
        if guided and name!='compose' and name!='publish' and idx<9:
            print('Teacher action',name)
        return dict(action=name,prob=prob,byte=byte,edit=edit,guided=guided,**form,
                    **({'intent':self.purpose.route} if self.purpose and self.purpose.route else {}))

    def tick(self):
        s,l=self.s,self.l
        active=bool(self.inbox or l.study or s['guide'] or s['teaching'] is not None)
        if hasattr(l,'lexical') and getattr(l.lexical,'_remaining',0):active=True
        if not active:
            delay=self.due-time.monotonic()
            if delay>0:
                time.sleep(delay)
        now=time.monotonic()
        fresh=now>=self.due
        if fresh:
            self.measure=self.sensors.read()
            self.due=now+(s['manual'] or s['interval'])
            if self.measure['raw']['gpu_C']>=self.cfg.thermal:
                self.log('thermal_stop',sample=self.measure)
                return False
        sample=self.measure['raw']
        incoming=self.inbox.popleft() if self.inbox else ('quiet',-1,False)
        source,byte,first=incoming[:3]
        address=incoming[3] if len(incoming)==4 else None
        receiving=source in ('outside','file','offer','echo','preview','overheard')
        if source=='outside':
            self.idle=0
        else:
            self.idle+=1
        flags={'outside':1.,'overheard':.875,'file':.5,'preview':.4,'offer':.75,'pen':-.5,'echo':-1.,'quiet':0.}
        stage={'offered':1.,'opened':.5,'staged':-.5,'checked':-1.,'refused':-.75}
        sensory=[sample[k]/scale for k,scale in SCALES.items()]
        features=sensory+[float(fresh)]*8+[float(i==s['last']) for i in range(12)]
        features.extend([flags[source],float(bool(s['draft'])),stage.get(s['job'].get('phase'),0.),
                         float(s['held'] is not None)])
        if first:
            l.hearing=None
        eligible=1. if s['outcome'] or first else .25 if fresh else .08 if receiving else 0.
        if source in ('pen','echo'):
            eligible=0.
        outcome=s['outcome']
        anchor=s['anchor']
        context={}
        self.turns.expire(l.steps+1)
        target=None if address is None else -1
        if address is not None:
            trace=s['addressed'][address]
            if l.steps+1-trace['point']<=self.turns.limit:
                target=trace['point']
                if first:trace['before']=l.sample_association(trace)
                if anchor is None:
                    anchor=trace['anchor']
                    context=dict(reply_to=target,address=address)
        returned=self.turns.before(source,first,target,fresh)
        if anchor is None:anchor=returned
        if self.turns.pending or self.visual is not None:eligible=1.
        intent=s['returning']
        if self.purpose:
            self.purpose.current=sensory
            if source=='outside':
                for index,part in enumerate(l.unpack(byte)):
                    self.purpose.before(source,part,first and index==0,target)
            intent=self.purpose.intent(source,intent)
        if l.language is not None and first and source!='pen':
            l.language.state['active'].pop(source,None)
        past=l.state[6] if l.thought_group is not None else None
        if source=='outside' and first:l.gravity.before=l.gravity.state()
        # The free opening decision sees the last recurrent state plus the
        # current hardware sample. No word selection is needed to make it.
        self.open_frame=None
        l.verbal=True
        control=s['expression_control']
        if source=='quiet' and not s['draft'] and s['teaching'] is None and not l.study and not l.lesson:
            x=gates.opening(control['previous'],bool(l.gravity.s.get('attention')),sample['gpu_busy_pct'])
            l.verbal,chance,self.open_frame=l.net.expression_control.verbalize.decide(x,l.state)
            context['verbal_gate']=dict(open=l.verbal,chance=chance)
        p=l.advance(features,byte,source,fresh,anchor,intent,eligible,float(s['recall']))
        if 'verbal_gate' in context:
            context['verbal_gate'].update(readout='say' in p,inner='inner_rms' in p)
        l.gravity.concepts.sample(p,source,byte,first)
        l.gravity.contacts.sense(source,byte,first,sample,fresh)
        l.gravity.observe(source,byte,first,sample)
        self.turns.sensed()
        if hasattr(l,'lexical') and source=='outside' and byte==10 and 'arriving' in self.purpose.s:
            l.lexical.observe(self.purpose.s['arriving']['seen'])
        if self.purpose:self.purpose.received(source,byte)
        if address is not None:
            trace['remaining']-=1
            if not trace['remaining']:
                if target is not None and target>=0 and 'before' in trace:
                    change=l.sample_association(trace)-trace['before']
                    s.setdefault('associations',[]).append(dict(point=trace['point'],
                        mix=trace['mix'],change=change))
                    self.log('exchange',address=address,point=trace['point'],change=rms(change))
                del s['addressed'][address]
                if not s['addressed']:del s['addressed']
        s.update(returning=None,anchor=None,outcome=None)
        # A pen event is queued at the front. Once observed, let pending
        # external evidence through before the next pen event can preempt it.
        listen=bool(source=='pen' and self.inbox and self.inbox[0][0] in ('outside','file','offer','preview','overheard'))
        decision=self.motor(p,receiving or listen or bool(l.gravity.s['pen_left']))
        self.turns.action(p,decision,l.gravity.contacts.frame)
        l.gravity.contacts.finish(decision)
        if 'focus' in p:
            context['attention']=dict(zip(('occupied','peak_age','older_mass','outside_mass','desk_mass',
                                          'core_rms','word_rms'),p['focus'][0].tolist(),strict=True))
        if self.purpose and self.purpose.route_gain is not None:
            context['purpose_gain']=self.purpose.route_gain
        if listen:context['yield_to_sensor']=True
        if 'inner_rms' in p:context['inner_rms']=float(p['inner_rms'][0])
        if 'continuity' in p:
            context['continuity']=dict(zip(('admission','similarity','slow_alignment'),
                                            p['continuity'][0].tolist(),strict=True))
        if 'reciprocal' in p:
            context['reciprocal']=dict(zip(('active','return_rms','base_reverse_rms','forward_rms'),
                                           p['reciprocal'][0].tolist(),strict=True))
        self.stats=dict(busy=sample['gpu_busy_pct'],degrees=sample['gpu_C'],
                        read=rms(p['read']),write=float(p['write'].detach().mean()))
        if 'persistence' in p:
            fields=('retain','incorporate','release','peer','prime_rms','change_rms')
            self.stats['persistence']={side:dict(zip(fields,values,strict=True))
                for side,values in zip(('H','C'),p['persistence'][0].tolist(),strict=True)}
            context['persistence']=self.stats['persistence']
        if past is not None:
            with torch.no_grad():
                current=l.state[6]
                stats=dict(zip(('write','release','read','change'),p['thought_stats'][0].tolist()))
                stats.update(ready=float(p['readiness'].sigmoid()[0,0]),
                             before=rms(past),after=rms(current),
                             similarity=float(F.cosine_similarity(past,current)[0]))
                self.stats['thought']=stats
                context['thought']=stats
        control['previous']=gates.prior(dict(source=source,action=decision['action'],**context))
        self.log('pulse',sample=self.measure if fresh else None,source=source,observed=byte,
                 eligible=eligible,outcome=outcome,period=s['manual'] or s['interval'],
                 fast_read=s['recall'],read=self.stats['read'],write=self.stats['write'],
                 forecast=p['sensor'][0].detach().tolist() if fresh else None,
                 practice=l.study,**context,**decision)
        l.finish()
        if l.count==0:
            self.detach()
        return True

    def detach(self):
        for k in ('held','anchor','returning'):
            if self.s[k] is not None:
                self.s[k]=self.s[k].detach()
