"""Experience -> growing word graph -> the existing motor. No transcript search.

A receptor has a new opportunity to teach when its value changes between
described experiences. One vote per word per such opportunity, even if a
hundred pulses or many teacher repetitions pass. Marked questions can
activate a route, but cannot testify that its sensory value is present.
"""
from collections import deque
from statistics import median
import math
import json
import re
import torch
from torch.nn import functional as F
from language_graph import WORDS
from mind import ACTIONS
from senses import Contacts
from voices import Voices
from concepts import Concepts
import telling

def add(table, key):
    table[key] = table.get(key, 0) + 1

def new_graph():
    return dict(version=1, forms={}, axes={'activity':dict(n=0,visits={},terms={})}, edges={}, transitions={}, starts={}, ends={},
                heard=0, observations=0, last={}, field={}, utterance=None, pen_left=0,
                cue=[], line=[], echo=None, previous_temp=None, direction=0)

def force(n, hits, base):
    # Signed excess over the ordinary occupancy of this receptor. A word
    # consistently present on both sides of a contrast has zero attraction.
    return (hits-n*base)/math.sqrt(n*base*(1-base)+0.25)

class Gravity:
    def __init__(self, life):
        self.life, self.l = life, life.l
        self.cfg=life.cfg
        self.log = life.log
        self.s = self.l.language.state.setdefault('gravity',new_graph())
        if self.s['version'] != 1:
            raise ValueError('Unrecognized gravity graph')
        self.threshold = life.cfg.resistance
        self.reading = {}
        self.intervals=deque(maxlen=life.cfg.unroll)
        self.sample_id=None
        # A compact nonlinguistic trace. Each value is a numeric receptor
        # location. There is no transcript or preassigned word in this store.
        self.history=self.s.setdefault('history',dict(current=0,previous=0,episode=0,
            entry=0,moves=0,phase=None,visits={},terms={},links={},voted={}))
        self.contacts=Contacts(self)
        self.voices=Voices(self)
        self.concepts=Concepts(self)
        self.bind()

    def bind(self):
        # A word can reach several concepts. Compete inside one measured
        # distinction at a time. The label index is a view of the shared graph.
        def winner(pairs):
            if len(pairs)==1:return pairs[0]
            scores=[(e['hits']*self.concepts.scores(w,e)[2],e['mass']) for w,e in pairs]
            top=max(scores)
            if scores.count(top)==1:return pairs[scores.index(top)]

        labels={}
        for w,edges in self.concepts.s['labels'].items():
            if w in self.history['links']:continue
            axes={}
            for e in edges:
                if self.concepts.grounded(w,e):axes.setdefault(e['axis'],[]).append((w,e))
            for axis,pairs in axes.items():
                best=winner(pairs)
                if best:labels.setdefault((axis,best[1]['value']),[]).append(best)
        self.direct={}
        for candidates in labels.values():
            best=winner(candidates)
            if best:self.direct.setdefault(best[0],[]).append(best[1])
        self.log('direct_links',selected=self.direct)

    def report(self, word=''):
        s=self.s
        def public_link(edge):
            # Keep numeric keys in the trained graph. JSON object keys are strings.
            if edge is None:return None
            return dict(edge,subjects={str(k):v for k,v in edge['subjects'].items()})
        if word:
            w=word.casefold()
            if w not in s['forms']:return {'heard':False}
            n=s['forms'][w]
            return dict(relation=public_link(self.history['links'].get(w)),heard=n['heard'],described=n['count'],edges=self.direct.get(w,[]),associations=self.concepts.s['labels'].get(w,[]),
                        next=s['transitions'].get(w,{}),ends=s['ends'].get(w,0))
        return dict(vocabulary=len(s['forms']),lines=s['heard'],observations=s['observations'],
                    grounded=len(self.direct),links=sum(map(len,self.concepts.s['labels'].values())),
                    resistance=self.threshold,field=s['field'],active=self.reading,
                    episode=self.history['episode'],phase=self.history['phase'],
                    relations={w:public_link(e) for w,e in self.history['links'].items()})

    def control(self,arg):
        if arg=='senses':return json.dumps(self.contacts.s['latest'])
        if arg=='voices':return json.dumps(self.voices.links())
        if arg=='kinds':return json.dumps(self.contacts.s.get('kinds',{}))
        if arg=='patterns':return json.dumps(self.contacts.patterns.counts())
        if arg=='balance':return json.dumps(self.contacts.balance.report())
        if arg=='verbs':return json.dumps(self.contacts.verbs.data)
        if arg=='moments':return json.dumps(self.contacts.moments.data)
        if arg=='degrees':return json.dumps(self.contacts.degrees.data)
        if arg=='history':return json.dumps(self.history,ensure_ascii=False)
        if arg=='*':return json.dumps(self.direct,ensure_ascii=False)
        return json.dumps(self.report(arg),ensure_ascii=False)

    @torch.no_grad()
    def state(self):
        # Use actual H output, C and slow thought. No selected word or question
        # can change the recorded frame from before the first incoming byte.
        return F.normalize(torch.stack([self.l.state[i][0] for i in (5,1,6)]),dim=-1)

    def receptors(self,sample):
        s=self.s
        life=self.life
        temp=sample['gpu_C']
        # The interval is measured between physical samples, never read
        # from a pacing command. A training update routinely delays one
        # sample per unroll. Measure typical cadence across that same span.
        # H still processes every actual interval, including long pauses.
        stamp=life.measure['monotonic_ns']
        if self.sample_id!=stamp:
            dt=sample['elapsed_s']
            self.intervals.append(dt)
            self.sample_id=stamp
        # A new cycle starts at wake without inferring a change during downtime.
        previous=s['previous_temp']
        if previous is None or abs(temp-previous)>=2:
            s['direction']=0 if previous is None else (1 if temp>previous else -1)
            s['previous_temp']=temp
        # Numerical locations of the live instruments. No target text, file
        # contents, control names, prompt-derived values or simulated signals.
        from play import GAMES
        phase=life.s['job'].get('phase')
        stages=('offered','opened','staged','checked','refused')
        mode=life.panel['mode']
        return dict(period=round(median(self.intervals)/.04),
                    switch=int(life.frame['flags'][0]), position=life.frame['position'],
                    activity=1+GAMES.index(mode) if mode in GAMES else 0,
                    desk=1+stages.index(phase) if phase in stages else 0,
                    heat=int(temp//4), change=s['direction'], load=int(sample['gpu_busy_pct']//20))

    def track(self,channel,progress):
        # Preserve the most recent active identity across absences, including
        # across saves. Two completed moves on one uninterrupted board supply
        # successive observations of the same activity. A repeated selection
        # alone does not count as a move, a break or a new episode.
        h=self.history
        phase=h['phase']
        changed=channel!=h['current']
        if changed:
            if h['current']:
                h['previous']=h['current'] if progress>h['entry'] else 0
            interrupted=h['current']==0
            h.update(current=channel,entry=progress,moves=progress,phase=None)
            if channel:
                h.update(episode=h['episode']+1,voted={},
                         phase=int(interrupted and h['previous']==channel))
        if channel:
            if progress<h['moves']:raise ValueError('Play counter regressed')
            h['moves']=progress
            if progress-h['entry']>=2:h['phase']=2
        if changed or phase!=h['phase']:
            self.log('time_contact',**self.contact())
        return self.contact()

    def contact(self):
        return {k:self.history[k] for k in
                ('current','previous','episode','entry','moves','phase')}

    def associate_time(self,keys,witness):
        # Compare the temporal condition of the *same named sense* across
        # episodes, learning lexical position as well as the association.
        # Only already grounded subjects identify the relevant observation.
        event=witness['time']
        h=self.history
        phase=event['phase']
        if phase is None:return
        anchors=[i for i,w in enumerate(keys) if any(
            e['axis']=='activity' and e['value']==event['current']
            for e in self.direct.get(w,()))]
        if len(anchors)!=1:return
        j=anchors[0]
        # No new episode can begin while a line owns the sensory channel,
        # except via operator intervention. Credit only an intact witness.
        if event['episode']!=h['episode'] or event['current']!=h['current']:return
        if phase not in h['voted']:
            h['voted'][phase]={}
            add(h['visits'],phase)
        seen=h['voted'][phase]
        for i,w in enumerate(keys):
            if i==j or w in seen:continue
            seen[w]=True
            node=h['terms'].setdefault(w,{})
            group=node.setdefault(phase,dict(subjects={},before=0,after=0))
            add(group['subjects'],event['current'])
            add(group,'before' if i<j else 'after')
        links={}
        for w,groups in h['terms'].items():
            n=sum(g['before']+g['after'] for g in groups.values())
            for v,g in groups.items():
                count=g['before']+g['after']
                pull=force(n,count,h['visits'][v]/sum(h['visits'].values()))
                # A single activity cannot distinguish a property of that
                # activity from a reusable relationship.
                if count<3 or len(g['subjects'])<2 or pull<=self.threshold:continue
                if w not in links or links[w]['mass']<pull:
                    links[w]=dict(phase=v,mass=pull,hits=count,**g)
        h['links']=links
        self.log('time_lesson',point=witness['step'],contact=event,
                 anchor=keys[j],visits=h['visits'],links=links)

    @torch.no_grad()
    def relation(self,focus):
        # Use the same state affinity as the ordinary lexical competition.
        # The relation can modify its own subject only. It neither triggers
        # the motor nor overrides the choice of a different subject.
        if focus['axis']!='activity' or not focus['value']:return None
        phase=self.history['phase']
        choices=[]
        for w,edge in self.history['links'].items():
            if edge['phase']!=phase or w==focus['word']:continue
            center=F.normalize(self.s['forms'][w]['center'],dim=-1)
            sim=float((center*self.state()).sum(-1).mean())
            pull=(edge['mass']-self.threshold)*(1+.5*sim)
            choices.append(dict(word=w,pull=pull,before=edge['before'],after=edge['after'],
                                known_pair=focus['value'] in edge['subjects']))
        return max(choices,key=lambda t:t['pull'],default=None)

    def listen(self,arg):
        """Two other parties. Only the sensory bytes go to the learner."""
        parts=arg.split(maxsplit=2)
        if (len(parts)!=3 or not all(WORDS.fullmatch(w) for w in parts[:2])
            or parts[0].casefold()==parts[1].casefold() or not parts[2].strip()):
            raise ValueError('Use :listen FROM TO TEXT with two different names')
        speaker,other,text=parts
        self.life.push('overheard',f'{speaker} to {other}. {text}\n'.encode())
        return 'Overheard writing queued'

    @torch.no_grad()
    def observe(self,source,byte,first,sample):
        s=self.s
        s['field']=self.receptors(sample)
        contact=self.track(s['field']['activity'],self.life.panel['seen'])
        for axis,value in list(s['last'].items()):
            if s['field'].get(axis)!=value:del s['last'][axis]
        if source=='pen' and s['pen_left']:
            s['pen_left']-=1
        if source=='overheard':
            # Ordinary next-byte learning and lexical recognition already ran
            # in advance(). Reactivate known concepts without treating an
            # observer as the addressee or attributing a report to this body.
            if first:s['listening']=dict(start=self.l.steps,raw=[])
            if byte!=10:
                s['listening']['raw'].extend(self.l.unpack(byte))
                return
            turn=s.pop('listening')
            header,_,text=bytes(turn['raw']).decode().partition('. ')
            speaker,_,other=header.split()
            keys=[w.casefold() for w in WORDS.findall(text)]
            self.concepts.language(keys,source,speaker=speaker)
            self.contacts.kinds.message(speaker)
            self.voices.observe(speaker,other,text)
            self.log('overheard',start=turn['start'],speaker=speaker,other=other,words=keys,
                     known=[w for w in keys if w in s['forms']])
            return
        if source!='outside':return
        if first:
            self.voices.pending=None
            s['line']=[]
            c=self.contacts.s
            c['started']+=1
            s['witness']=dict(step=self.l.steps,field=s['field'].copy(),time=contact,frame=self.before,
                              event=c['pending'].pop(c['started'],None),prior=c['latest'].copy())
            # The two most recent physical samples, including unchanged
            # ones. Never compare temperatures across a restart.
            prior=s['witness']['prior']
            self.contacts.balance.witness(prior)
            prior.pop('delta',None)
            if self.contacts.thermal:prior['delta']=self.contacts.thermal
            if 'object' in prior:prior['visible']=self.contacts.kinds.visible(prior['object'])
        if byte!=10:
            s['line'].extend(self.l.unpack(byte))
            return
        text=bytes(s['line']).decode()
        s['line']=[]
        witness=s.pop('witness')
        words=WORDS.findall(text)
        if not words:return
        s['heard']+=1
        query='?' in text
        keys=[word.casefold() for word in words]
        for w,word in zip(keys,words):
            node=s['forms'].setdefault(w,dict(spelling=word,heard=0,count=0))
            node['heard']+=1
        # Reverse activation uses only paths that existed BEFORE this line.
        # Do not use the word's own spelling as a positive sensory witness.
        self.concepts.language(keys,source,speaker=0,teaching=witness['event'] is not None)
        if witness['event'] is None:self.life.turns.heard(keys,witness['step'],query)
        if witness['event'] is not None:
            self.contacts.contrast(keys,witness['event'])
        else:
            self.contacts.kinds.message()
            if not query and not self.life.cfg.preview:self.contrast(keys,witness)
        if witness['event'] and witness['event'].get('trail'):query=False
        # The complete line has already entered both chambers and reactivated
        # its associations. Scope the report to the last question, as when
        # overhearing dialogue. Keep the same pre-message sensory witness.
        asked=[]
        if query:
            for clause in re.findall(r'[^.!?]+\?',text):
                terms=WORDS.findall(clause)
                if terms:asked=[w.casefold() for w in terms]
        s['cue']=list(dict.fromkeys(asked))
        s['cue_step']=self.l.steps
        m=self.contacts.moments
        if not query:m.data['reference']=None
        s['attention']=(telling.attend(self,asked,witness['prior'])
                        or self.contacts.verbs.attend(asked,witness['prior'])) if asked else None
        if s['attention']:
            s['attention']['start']=witness['step']
            self.log('contact_question',**s['attention'])
        self.log('gravity_heard',words=keys,question=query,asked=asked,point=witness['step'],
                 field=witness['field'],contact=witness['time'],grounded=len(self.direct),forms=len(s['forms']))

    def contrast(self,keys,witness):
        s=self.s
        s['observations']+=1
        self.associate_time(keys,witness)
        for w in dict.fromkeys(keys):
            node=s['forms'][w]
            if w in self.direct and 'center' in node:continue
            node['count']+=1
            frame=witness['frame']
            if 'center' not in node:node['center']=frame.clone()
            else:node['center'].lerp_(frame,1/node['count'])
        add(s['starts'],keys[0])
        add(s['ends'],keys[-1])
        for a,b in dict.fromkeys(zip(keys,keys[1:])):
            add(s['transitions'].setdefault(a,{}),b)
        # Continue learning co-occurrences on the shared external board.
        # A statement is never a measurement of Ada's internal condition.
        # A board episode casts at most one vote for a given word.
        board=witness['time']
        if board['current'] and board['episode']==self.history['episode']:
            axis=s['axes']['activity']
            episode=board['episode']
            if axis.get('episode')!=episode:
                axis.update(episode=episode,seen={},n=axis['n']+1)
                add(axis['visits'],board['current'])
            for word in dict.fromkeys(keys):
                if word in axis['seen']:continue
                axis['seen'][word]=True
                add(axis['terms'].setdefault(word,{}),board['current'])
            self.recompute()
        else:self.bind()

    def recompute(self):
        s=self.s
        old=self.concepts.s['labels']
        edges={}
        for name,axis in s['axes'].items():
            for w,hist in axis['terms'].items():
                n=sum(hist.values())
                for v,hits in hist.items():
                    strength=force(n,hits,axis['visits'][v]/axis['n'])
                    if hits<3 or strength<=self.threshold:continue
                    edges.setdefault(w,[]).append(dict(axis=name,value=v,mass=strength,hits=hits))
        prev={(w,e['axis'],e['value']) for w in old for e in old[w]}
        now={(w,e['axis'],e['value']) for w in edges for e in edges[w]}
        if prev!=now:
            self.log('gravity_change',grew=sorted(now-prev),released=sorted(prev-now))
        self.concepts.s['labels']=edges
        self.concepts.index()
        self.bind()

    def neighbours(self,w):
        t=self.s['transitions']
        return {k for k,n in t.get(w,{}).items() if n>self.threshold} | {
            k for k,v in t.items() if v.get(w,0)>self.threshold}

    def topics(self,keys):
        s=self.s
        if keys and s.get('attention'):return {s['attention']['axis']:2}
        result={}
        for k in keys:
            if k in self.history['links']:result['activity']=2
            for word in {k}|self.neighbours(k):
                for edge in self.direct.get(word,[]):
                    a=edge['axis']
                    if not a.startswith('@'):result[a]=max(result.get(a,0),2 if word==k else 1)
        return result

    def activate(self,keys,source):
        self.concepts.language(keys,source)

    @torch.no_grad()
    def candidate(self):
        s=self.s
        topics=self.topics(s['cue'])
        self.reading={}
        choices=[]
        for w,edges in self.direct.items():
            if w in self.history['links']:continue
            for edge in edges:
                a=edge['axis']
                if a.startswith('@'):
                    if a not in topics or s['attention']['value']!=edge['value']:continue
                elif s['field'][a]!=edge['value']:continue
                if topics and a not in topics:continue
                # Habituation is local to a relation. Fresh evidence can
                # solicit speech in silence. A pertinent question renews it.
                if a not in topics and s['last'].get(a)==edge['value']:continue
                choices.append((w,edge))
        if not choices:return None
        # The current neural route competes against measured events.
        # An inherited label with no fresh observation gets neutral alignment.
        ancestors=self.concepts.nodes
        mix=self.concepts.mix
        missing=torch.zeros_like(mix)
        paths=torch.stack([ancestors.get(e['node'],{}).get('mix',missing)
                           for _,e in choices])
        def center(x):return (x-x.mean(-1,keepdim=True)).flatten(-2)
        similarity=F.cosine_similarity(center(paths),center(mix)[None],dim=1).tolist()
        unweighted={}
        for (w,e),sim in zip(choices,similarity):
            a=e['axis']
            pull=(e['mass']-self.threshold)*(1+0.5*sim)*(1+topics.get(a,0))
            unweighted[w]=max(pull,unweighted.get(w,0))
            affinity,verification,factor=self.concepts.scores(w,e)
            raw=pull
            pull*=factor
            if pull>self.reading.get(w,{}).get('pull',0):
                self.reading[w]=dict(axis=a,value=e['value'],node=e['node'],pull=pull,
                    base=raw,alignment=sim,factor=factor,affinity=affinity,confirmation=verification)
        w=max(self.reading,key=lambda k:self.reading[k]['pull'])
        previous=max(unweighted,key=unweighted.get)
        self.log('structure_choice',original=previous,selected=w,choices=self.reading)
        result=dict(word=w,**self.reading[w])
        if result['axis'].startswith('@'):result['point']=s['attention']['point']
        return result

    def continuations(self,focus):
        # Only adjacent transitions are stored. The focus has priority over
        # the choice of optional neighbouring words. No phrase bank.
        s=self.s
        used=focus['used']
        target=focus['word']
        # An expression can revisit a word in a later clause. Keep the
        # contacts fixed as the pen moves, using the existing motor to
        # continue, revise, publish or abandon the utterance.
        if 'telling' in focus:
            return focus['telling'][used[-1] if used else ''].copy()
        if focus.get('joined'):
            parts=focus['joined']
            return {parts[len(used)] if len(used)<len(parts) else '':1.}
        t=s['transitions']
        detail=focus.get('detail')
        if detail:
            # Take the observed word order from local edges. No lookup of
            # phrases. The motor can still pause, revise, or discard a draft.
            if target not in used:
                if 'marker' in detail and not used:return {detail['marker']:1.}
                if 'prefix' in detail and detail['prefix'] not in used:
                    return {detail['prefix']:detail['hits']}
                return {target:1.}
            if 'tail' in detail and used[-1]==target:return {detail['tail']:detail['tail_hits']}
            return {'':1.}
        link=focus.get('relation')
        bound=self.history['links']
        if target not in used:
            if used:
                paths={target:1.}
                # A grounded prefix may share ordinary intervening words
                # with other learned expressions. Traverse only supported
                # paths back to the selected subject.
                if link and used[0]==link['word']:
                    paths[target]+=t.get(used[-1],{}).get(target,0)
                    for w,n in t.get(used[-1],{}).items():
                        two=min(n,t.get(w,{}).get(target,0))
                        if two>self.threshold and w not in used and w not in self.direct and w not in bound:
                            paths[w]=two
                return paths
            paths={target:1.+s['starts'].get(target,0)}
            for w,out in t.items():
                if (w not in bound and w not in self.direct and out.get(target,0)>self.threshold
                    and s['starts'].get(w,0)>self.threshold):
                    paths[w]=min(out[target],s['starts'][w])
            if link and link['before']:
                paths[link['word']]=link['before']*(1+link['pull'])
            return paths
        prev=used[-1]
        paths={'':1.+s['ends'].get(prev,0)}
        for w,n in t.get(prev,{}).items():
            if w in used or w in bound or n<=self.threshold:continue
            if w in self.direct and not any(s['field'].get(e['axis'])==e['value'] for e in self.direct[w]):continue
            paths[w]=float(n)
        if link and link['after'] and prev==target and link['word'] not in used:
            paths[link['word']]=link['after']*(1+link['pull'])
        return paths

    @torch.no_grad()
    def steer(self,p,draft,legal,alphabet):
        s=self.s
        compose=ACTIONS.index('compose')
        publish=ACTIONS.index('publish')
        if compose not in legal:return
        focus=s['utterance']
        if not draft:
            choice=self.candidate()
            if choice is None:
                legal.remove(compose)
                return
            focus=dict(**choice,used=[],start=self.l.steps,contact=self.contact(),
                       relation=self.relation(choice))
            if choice['axis'].startswith('@path_'):
                if not s['attention'].get('telling'):
                    legal.remove(compose)
                    return
                focus['telling']=s['attention']['telling']
            elif choice['axis'].startswith('@'):
                parts=self.contacts.verbs.expression(s['attention'])
                if parts:focus['joined']=parts
                focus['detail']=self.contacts.degrees.modify(choice,s['attention'])
                marker=s['attention'].get('marker')
                if marker:focus['detail']['marker']=marker
        if not focus:
            # An interrupted teacher demonstration has no learned intent.
            legal.remove(compose)
            return
        p['target']=focus
        paths=self.continuations(focus)
        end=paths.pop('',0.)
        p['paths']=paths
        motor=p['motor'].detach().clone()
        temp=self.life.cfg.temperature
        if not draft:
            # Strong evidence raises speech readiness, preserving competition
            # with waiting, reconsideration, pacing and real file work.
            motor[0,compose]+=temp*math.log1p(focus['pull'])
        else:
            # Compose and publish share the core's speech probability,
            # even at a boundary with only one legal speech alternative.
            # Keep all nonverbal actions, including revision and discard.
            mass=(motor[0,[compose,publish]]/temp).logsumexp(0)
            if end and paths:
                share=motor.new_tensor([sum(paths.values()),end]).log()
                motor[0,[compose,publish]]=temp*(mass+share.log_softmax(0))
            else:
                keep,drop=(publish,compose) if end else (compose,publish)
                self.log('gravity_boundary',action=ACTIONS[keep],
                         before=float((motor[0,legal]/temp).softmax(0)[legal.index(keep)]),
                         after=float((motor[0,legal]/temp).softmax(0)[[legal.index(keep),legal.index(drop)]].sum()))
                legal.remove(drop)
                motor[0,keep]=temp*mass
        p['motor']=motor

    def choose(self,p,draft,alphabet):
        focus=p['target']
        paths=p['paths']
        keys=list(paths)
        prob=p['motor'].new_tensor(list(paths.values())).log().div(self.life.cfg.temperature).softmax(0)
        w=keys[int(torch.multinomial(prob,1))]
        focus['used'].append(w)
        self.s['utterance']=focus
        raw=((' ' if draft else '')+self.s['forms'][w]['spelling']).encode()
        self.s['pen_left']=len(raw)
        return raw[0],dict(emitted=list(raw),gravity=dict(word=w,focus=focus.copy(),paths=paths))

    def finish(self,public):
        s=self.s
        focus=s['utterance']
        if focus:
            s['last'][focus['axis']]=focus['value']
            if public:self.log('gravity_spoken',**focus)
            # The draft consumes its old opportunity only once. Never claim a
            # new question that arrived during composition was answered.
            if s.get('cue_step',0)<=focus['start'] and focus['axis'] in self.topics(s['cue']):
                if public and focus['axis'].startswith('@') and 'telling' not in focus:
                    self.contacts.verbs.remember(focus,s.get('attention'))
                s['cue']=[]
                s['attention']=None
        self.revised([])

    def revised(self,draft):
        self.s['utterance']=None

    def undo(self,draft):
        focus=self.s['utterance']
        if not focus or not focus['used']:
            draft.clear()
            self.revised([])
            return {}
        w=focus['used'].pop()
        n=len(self.s['forms'][w]['spelling'].encode())+int(bool(focus['used']))
        del draft[-n:]
        if not draft:self.revised([])
        return dict(retracted=w)

    def info(self):
        return self.report()
