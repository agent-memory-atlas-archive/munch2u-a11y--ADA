"""Grounded extension of the joint speaker. Teacher labels refer to finished
local events. No label lookup by prompt, file name or intended reply."""
import hashlib
import json
import math
import re
from collections import Counter
import torch
from torch.nn import functional as F
from language_graph import LanguageGraph, WORDS, context
from expression import Expression
from pair_lesson import ReadingStudio
from mind import REGIONS, ACTIONS

# Physical provenance and participant slots. None of these are surface words.
ROLES={'publish':{'name':'local','agent':'local'},
       'reply':{'recipient':'local'},
       'read':{'action':'desk','object':'desk'}}
HELP="""
:refer STEP ROLE FORM   Teach a form for a completed contact in this visit.
  publish supports name and agent, reply supports recipient,
  read supports action and object. Use distinct contacts for support.
:roots                  Report the participating branches and current forms
:roots FORM             Inspect one spelling and its supporting branches
"""

def sha(raw):return hashlib.sha256(raw).hexdigest()

def new_store():
    return dict(version=1,children=[],anchors={},inflight={},edges=[],pending=None,lex={},events=0)

def unit(x):
    return F.normalize(x.detach().reshape(REGIONS,-1).float().cpu(),dim=-1)

def parents(child):
    # Each row is a running resultant of unit directions. Its squared length
    # gives the mean cosine agreement of DISTINCT observations in that region.
    n=len(child['seen'])
    if n<2:return None
    c,h=[((child[k].square().sum(1)-n)/(n*(n-1))).clamp(-1,1) for k in ('cause','effect')]
    # Paths have to agree independently. Do not count one region twice.
    quality=torch.minimum(c[:,None],h[None,:]).fill_diagonal_(-1)
    a,b=divmod(int(quality.argmax()),REGIONS)
    if quality[a,b]<=0:return None
    return dict(C=a,H=b,agreement=[float(c[a]),float(h[b])])

def activation(child,cause,effect):
    pair=child['parents']
    if not pair:return 0.
    a,b=pair['C'],pair['H']
    return max(0.,min(float(F.cosine_similarity(x[i],child[k][i],dim=0))
            for x,i,k in [(cause,a,'cause'),(effect,b,'effect')]))

def project(child,device):
    # Send the two learned parent directions back into their specific regions.
    # This drives the sensory chamber. It cannot initiate a motor action.
    pair=child['parents']
    x=torch.zeros_like(child['effect'])
    for label,source in [('H','effect'),('C','cause')]:
        i=pair[label]
        x[i]=F.normalize(child[source][i],dim=0)
    return F.normalize(x.flatten(),dim=0).to(device)*(.08*math.sqrt(x.numel()))

class RootGraph(LanguageGraph):
    def __init__(self,saved,device):
        self.index_by_node={}
        self.matching=False
        self.spelling=False
        super().__init__(saved,device)
        self.r=self.state['roots']
        if self.r['version']!=1:raise ValueError('Unknown concept store')
        for ch in self.r['children']:
            for k in ('cause','effect'):ch[k]=ch[k].cpu()
        self.refresh()

    def index(self,n):
        self.index_by_node[id(n)]=len(self.forms)
        super().index(n)

    @staticmethod
    def needed(raw):
        # A direct observation is a stronger unit of evidence than a line
        # repeated on a page. Each additional word doubles the requirement.
        return 2**(1+raw.count(b' '))

    def refresh(self):
        self.bound={}
        self.by_form={}
        for e in self.r['edges']:
            i=e['form']
            self.by_form.setdefault(i,[]).append(e)
        for i in sorted(self.by_form,key=lambda i:len(self.forms[i])):
            raw=self.forms[i]
            if b' ' in raw and not all(self.ids[w] in self.bound for w in raw.split()):continue
            for e in self.by_form[i]:
                child=self.r['children'][e['child']]
                if child['parents'] and len(e['seen'])>=self.needed(raw):
                    self.bound.setdefault(i,[]).append(e)
        self.prefixes_bound={self.forms[i][:j] for i in self.bound for j in range(1,len(self.forms[i])+1)}
        self.revision+=1

    def eligible(self,n):
        if n['kind']=='part':return super().eligible(n)
        if self.matching or self.spelling:return False
        return self.index_by_node[id(n)] in self.bound and n['count']>n['against']

    def teach(self,raw,frames,example):
        # Ordinary private reading can still teach spelling. It cannot create
        # evidential support for a concept, or automatically fuse phrases.
        self.spelling=True
        try:super().teach(raw,frames,example)
        finally:self.spelling=False

    def route(self,k):
        child=self.r['children'][k]
        raw=project(child,self.device)
        anchor=self.r['anchors'][child['root']]['signal'].to(self.device)
        return F.normalize(raw+anchor,dim=0)*(.08*math.sqrt(raw.numel()))

    def describe(self,i):
        if i is None:return dict(node=None)
        return dict(node=i,form=self.forms[i].decode(),required=self.needed(self.forms[i]),
                    active=i in self.bound,paths=[dict(root=e['root'],role=e['role'],
                    child=e['child'],support=len(e['seen']),parents=self.r['children'][e['child']]['parents'])
                    for e in self.by_form.get(i,[])])

    def report(self):
        return dict(super().report(),roots=dict(contacts=self.r['events'],children=len(self.r['children']),
             converged=sum(bool(c['parents']) for c in self.r['children']),
             active=[self.forms[i].decode() for i in self.bound],
             automatic=dict(Counter(n['kind'] for n in self.nodes if self.eligible(n)))))

    def ensure(self,raw,key,example):
        # Construct missing spellings once. Byte leaves remain valid by ID,
        # including one-byte words. No experience votes for its own parts.
        if raw in self.ids:
            i=self.ids[raw]
            if i>=256 and b' ' not in raw and self.nodes[i-256]['kind']=='part':
                self.nodes[i-256]['kind']='word'
                self.index_word(raw)
            return i
        def make(part,kind):
            if part in self.ids:return self.ids[part]
            if b' ' in part:
                a,b=part.rsplit(b' ',1)
                left=make(a,'phrase' if b' 'in a else 'word')
                right=make(b,'word')
            else:
                mid=len(part)//2
                left=make(part[:mid],'part')
                right=make(part[mid:],'part')
            i=self.link(left,right,kind,key,example)
            self.nodes[i-256]['count']=0
            return i
        for w in raw.split():make(w,'word')
        return make(raw,'phrase' if b' 'in raw else 'word')

    @torch.no_grad()
    def bind(self,event,role,label):
        family=event['family']
        if role not in ROLES[family]:raise ValueError('Use a participant of this contact')
        if not label or not all(WORDS.fullmatch(w) for w in label.split(' ')):
            raise ValueError('Use whole words separated by one space')
        raw=label.encode()
        root=ROLES[family][role]
        witness=event['evidence']
        # The teacher identifies the participant, never a numbered region.
        # Actor names and subject forms share a child. A recipient connects to
        # the same local origin via its own, differently witnessed branch.
        # Object categories require explicit designation. Files with different
        # labels cannot merge just because they were both opened.
        i=self.ensure(raw,event['key'],witness)
        facet=family if role!='object' else 'object/'+str(i)
        children=self.r['children']
        k=next((j for j,c in enumerate(children) if c['facet']==facet and c['root']==root),None)
        if k is None:
            k=len(children)
            children.append(dict(root=root,facet=facet,family=family,parents=None,seen={},
                        cause=torch.zeros_like(event['cause']),effect=torch.zeros_like(event['effect'])))
        c=children[k]
        edge=next((e for e in self.r['edges'] if (e['child'],e['role'],e['form'])==(k,role,i)),None)
        if edge is None:
            edge=dict(root=root,role=role,child=k,form=i,seen={})
            self.r['edges'].append(edge)
        if witness in edge['seen']:raise ValueError('This contact already supports that link')
        edge['seen'][witness]=event['point']
        if witness not in c['seen']:
            c['seen'][witness]=event['point']
            c['cause'].add_(event['cause'])
            c['effect'].add_(event['effect'])
            c['parents']=parents(c)
        # Shared nonverbal origin. The sender and addressee traces use the
        # same root. For the desk, share the operation, never the object label.
        members=[j for j,v in enumerate(children) if v['root']==root and v['parents']]
        if members:
            cause=torch.stack([F.normalize(children[j]['cause'],dim=1) for j in members]).mean(0)
            self.r['anchors'][root]=dict(children=members,signal=F.normalize(cause.flatten(),dim=0))
        if i>=256:
            n=self.nodes[i-256]
            n['count']+=1
            n['diverse'] |= len(edge['seen'])>1
            n['key'].lerp_(event['key'],1/math.sqrt(n['count']))
        self.refresh()
        return self.describe(i)

    @torch.no_grad()
    def listen(self,source,byte):
        # Delay word recognition until its boundary. "me" inside "time"
        # cannot activate the recipient link. No text history is searched.
        self.matching=True
        try:part=super().listen(source,byte)
        finally:self.matching=False
        if byte<0:return part
        streams=self.r['lex']
        stream=streams.setdefault(source,dict(start=True,paths=[]))
        values=stream['paths']
        sep=byte<128 and not(chr(byte).isalnum() or byte==39)
        matches=[self.ids[v] for v in values if self.ids.get(v) in self.bound] if sep else []
        before=values+([b''] if stream['start'] and not sep else [])
        stream['paths']=[v+bytes([byte]) for v in before if v+bytes([byte]) in self.prefixes_bound]
        stream['start']=sep
        if byte==10:streams.pop(source,None)
        if not matches:return part
        i=max(matches,key=lambda i:len(self.forms[i]))
        # In quoted or external speech, first person belongs to its speaker.
        children=sorted({e['child'] for e in self.bound[i]
                         if source in ('pen','echo') or e['role'] not in ('agent','recipient')})
        if not children:return part
        signal=torch.stack([self.route(k) for k in children]).mean(0)
        if part is None:self.state['recognized']+=1
        if hasattr(self,'record'):
            self.record('reference_read',source=source,form=i,children=children,rms=float(signal.square().mean().sqrt()))
        return i,signal

class RootStudio(ReadingStudio):
    def connect(self):
        data=self.l.language.state
        data.setdefault('roots',new_store())
        self.graph=RootGraph(data,self.l.device)
        self.graph.record=self.log
        self.l.language=self.graph
        self.l.expression=Expression(self.graph)
        self.r=self.graph.r
        self.notes={}
        self.outputs={}
        self.emitting=False
        self.route_due=False
        self.l.net.sense.register_forward_hook(self.reenter)
        print('Shared references · :roots · completed contacts only')

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        if cmd==':help':return super().control(line)+HELP
        if cmd==':roots':
            g=self.graph
            return json.dumps(g.describe(g.ids.get(arg.encode())) if arg else
                              [g.describe(i) for i in g.by_form],ensure_ascii=True)
        if cmd==':refer':
            if self.cfg.preview:raise ValueError('Preview cannot teach references')
            fields=arg.split(None,2)
            if len(fields)!=3 or not fields[0].isdecimal():raise ValueError('Use :refer STEP ROLE FORM')
            point,role,label=fields
            e=self.notes.get(int(point))
            if not e:raise ValueError('Use the step of a completed contact in this visit')
            result=self.graph.bind(e,role,label)
            self.l.gravity.concepts.index_roots()
            self.log('reference_bound',point=e['point'],role=role,evidence=e['evidence'],result=result)
            return json.dumps(result)
        return super().control(line)

    def reenter(self,module,inputs,out):
        # Only the first live sense call of a pulse can consume this route.
        if not self.route_due:return out
        self.route_due=False
        prior=self.r['pending']
        if prior is None:return out
        self.r['pending']=None
        signal=prior['signal'].to(out.device)
        self.log('reference_effect',at=self.l.steps+1,point=prior['point'],
                 routes=prior['routes'],rms=float(signal.square().mean().sqrt()))
        row=out[:1]+signal
        return torch.cat((row,out[1:]),0) if len(out)>1 else row

    def start_contact(self,source,family,point,cause,raw,guided=False):
        # A compact action witness and a numerical accumulator for the actual
        # return. Retain no message or file text in the concept store.
        row=dict(family=family,point=point,remaining=len(raw),evidence=sha(raw),guided=guided,
                 cause=cause,expected=bytes(32),received=bytes(32),count=0,
                 effect=torch.zeros_like(self.l.state[5]).detach())
        for b in raw:row['expected']=hashlib.sha256(row['expected']+bytes([b])).digest()
        self.r['inflight'].setdefault(source,[]).append(row)

    def push(self,source,blob,front=False):
        # The motor event already has an exact byte receipt. One sensed
        # newline witnesses publication. Keep key labels and files intact.
        if (self.cfg.flow and self.emitting and source=='echo' and
                ACTIONS[self.s['last']]=='publish' and self.s['buttons'].get('contact') is None):
            self.log('publication_feedback',size=len(blob)-1,sha=sha(blob[:-1]),pulses=1)
            blob=b'\n'
        super().push(source,blob,front)
        if not self.emitting or not blob:return
        last=ACTIONS[self.s['last']]
        if source=='echo':
            if last=='publish' and not self.guided and self.s['buttons'].get('contact') is None:
                self.start_contact(source,'publish',self.l.steps,unit(self.l.state[1]),blob)
        if source=='file' and last=='read':
            job=self.s['job']
            if job.get('opened')==self.l.steps and sha(blob)==job['sha']:
                self.start_contact(source,'read',self.l.steps,unit(self.l.state[1]),blob,self.guided)

    def tick(self):
        self.route_due=True
        self.incoming=self.inbox[0] if self.inbox else ('quiet',-1,False)
        src,b,first=self.incoming[:3]
        width=len(self.l.net.flow.codec.forms[b]) if src=='pen' and self.cfg.flow else 1
        if first and (src!='pen' or len(self.s['draft'])==width):
            self.r['lex'].pop(src,None)
        if src=='outside' and first and len(self.incoming)==4:
            address=self.incoming[3]
            ref=self.s['addressed'][address]
            point=ref['point']
            if point in self.outputs:
                data=b''.join(self.l.unpack(t[1]) for t in self.inbox if len(t)==4 and t[3]==address)
                self.start_contact(src,'reply',point,self.outputs[point],data)
        return super().tick()

    def motor(self,p,receiving):
        self.sense_contact(p)
        self.emitting=True
        self.guided=bool(self.s['guide'] or self.s['teaching'] is not None)
        try:return super().motor(p,receiving)
        finally:self.emitting=False

    @torch.no_grad()
    def sense_contact(self,p):
        src,b,first=self.incoming[:3]
        queue=self.r['inflight'].get(src)
        if not queue:return
        if src=='outside' and len(self.incoming)!=4:return
        if src=='echo' and self.s['buttons'].get('contact'):return
        event=queue[0]
        if not event['count'] and not first:return
        raw=self.l.unpack(b)
        event['effect'].add_(self.l.state[5],alpha=len(raw))
        event['count']+=len(raw)
        for part in raw:
            event['received']=hashlib.sha256(event['received']+bytes([part])).digest()
        event['remaining']-=len(raw)
        if event['remaining']<0:raise ValueError('Contact crossed the evidence boundary')
        if event['remaining']:return
        queue.pop(0)
        if event['expected']!=event['received']:
            self.log('reference_mismatch',point=event['point'])
            return
        event['cause']=event['cause'].cpu()
        event['effect']=unit(event['effect'])
        event['key']=context(self.l.state,p)[0].cpu()
        family=event['family']
        if family=='publish':self.outputs[event['point']]=event['cause']
        self.r['events']+=1
        self.notes[self.l.steps]=event
        self.log('contact',source=src,family=family,point=event['point'],evidence=event['evidence'],
                 size=event['count'],guided=event['guided'])
        print('Contact',family,self.l.steps,'· from',event['point'])
        signals=[];routes=[]
        for k,c in enumerate(self.r['children']):
            if c['family']!=family:continue
            # Never infer a document category from the open operation alone.
            if c['facet'].startswith('object/') and event['evidence'] not in c['seen']:continue
            strength=activation(c,event['cause'],event['effect'])
            if not strength:continue
            signals.append(strength*self.graph.route(k))
            routes.append(dict(child=k,strength=strength,**c['parents']))
        if signals:
            self.r['pending']=dict(point=event['point'],routes=routes,signal=torch.stack(signals).mean(0))
