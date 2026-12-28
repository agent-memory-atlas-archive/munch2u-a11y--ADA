"""Nonverbal features of actual contacts. No word list, files or journal reads."""
from collections import OrderedDict
from mind import ACTIONS,EDITS
from language_graph import WORDS
from degrees import Degrees,caption
from moments import Moments
from verbs import Verbs
from perspective import Perspective
from kinds import Kinds
from patterns import Patterns
from balance import Balance

def sign(x):return int(x>0)-int(x<0)

class Contacts:
    def __init__(self,g):
        self.g=g
        self.s=g.s.setdefault('contacts',dict(latest={},pending={},started=0,topics={},row=[],page=[]))
        self.degrees=Degrees(self.s)
        self.moments=Moments(self)
        self.verbs=Verbs(self)
        self.perspective=Perspective(self)
        self.kinds=Kinds(self)
        self.patterns=Patterns(self)
        self.balance=Balance(self)
        self.thermal=None
        self.scales={}
        self.recent=OrderedDict()
        self.frame={}
        self.prior=None
        self.origin=None

    def board(self,b,a,mode,hit,scores):
        # Only completed moves. Never report a future target to the hand.
        f=self.frame
        self.kinds.board(mode)
        self.moments.group=(mode,a['moves'],('tone','shift','place','caught','stop','gap','compare','tilt','attempt','ability'))
        if mode=='chimes':
            f['tone']=a['key']
            self.verbs.board(mode,a)
            if b['key'] is not None:
                change=a['key']-b['key']
                f['pitch']=sign(change)
                f['rise']=sign(change)
                self.scales['rise']=['difference',abs(change)/2]
                if change:f['jump']=abs(change)
            return
        x,y=b['x'],a['x']
        f['shift']=sign(y-x)
        f['stop']=int(y==x and a['key']!=1)
        self.perspective.hand(scores,a['key'],x,y)
        f['place']=abs(2-y)
        f['caught']=int(hit)
        self.verbs.board(mode,a)
        # Only Lantern shows the target. Use its pre-move location.
        if mode=='lantern':
            f['offset']=-1 if f['stop'] else abs(y-b['lights'][0])
        # The movement just completed had a visible target in Lantern.
        # Sums exposes the two groups, never a hidden answer.
        if mode=='lantern':
            target=b['lights'][0]
            f['distance']=sign(abs(y-target)-abs(x-target))
            f['gap']=min(2,abs(y-target))
            self.scales['gap']=['extent',abs(y-target)/4]
        else:
            u,v=b['lights']
            f['compare']=sign(u-v)

    def button(self,i,j,click):
        self.frame.update(touch=int(click),key=i)
        if not click:self.frame['wrap']=int(j<i)

    def line(self,line):
        f=self.frame
        text=line.strip()
        words=WORDS.findall(text)
        f['count']=len(words)
        f['amount']=0 if not words else 1 if len(words)<=2 else 2 if len(words)<=5 else 3
        f['fill']=int(bool(text))
        if text:
            f['end']={'.':1,'?':2,'!':3,',':4,':':5}.get(text[-1],0)
            f['inset']=int(line[0].isspace())
            f['pairing']={('(',')'):1,('[',']'):2,('"','"'):3}.get((text[0],text[-1]),0)
            f['layout']=1 if text.startswith('- ') else 2 if text.startswith('# ') else 0
            f['case']=1 if text.isupper() else 2 if text.islower() else 3 if text.istitle() else 0
            f['wide']=int('  ' in text)
            f['size']=int(len(text)>12)
            # Distance from the old short/long boundary, in line units.
            self.scales['size']=['extent',min(1.,abs(len(text)-12.5)/12.5)]
            f['forms']=2*int(any(c.isalpha() for c in text))+int(any(c.isdigit() for c in text))
        if words:
            f['twice']=int(len(words)>len(set(w.casefold() for w in words)))
            f['tail']=1 if words[-1].isdigit() else 2 if words[-1].isalpha() else 0
        rows=self.s['page']
        if rows:
            old=rows[-1]
            f['match']=int(old==line)
            change=len(line)-len(old)
            spaces=line.count(' ')-old.count(' ')
            f['length']=sign(change)
            f['room']=sign(spaces)
            # Normalize by one short line or the spaces in a five-word line.
            self.scales['length']=['difference',min(1.,abs(change)/12)]
            self.scales['room']=['difference',min(1.,abs(spaces)/4)]
        rows.append(line)

    def sense(self,source,byte,first,sample,fresh):
        f=self.frame
        if source!=self.origin:
            f['lane']=('quiet','outside','pen','echo','offer','file','preview','overheard').index(source)
            self.origin=source
        if fresh:
            self.balance.sense(sample)
            f['heat']=int(sample['gpu_C']//4)
            f['use']=0 if sample['gpu_busy_pct']==0 else 1 if sample['gpu_busy_pct']<30 else 2
            if self.prior:
                f['delta']=sign(sample['gpu_C']-self.prior['gpu_C'])
                self.thermal=dict(point=self.g.l.steps,value=f['delta'],
                                  temperatures=[self.prior['gpu_C'],sample['gpu_C']])
                f['watts']=sign(round(sample['gpu_W'])-round(self.prior['gpu_W']))
            self.prior=sample
        if source not in ('file','preview'):return
        s=self.s
        if first:s.update(row=[],page=[],page_start=self.g.l.steps)
        if byte!=10:s['row'].extend(self.g.l.unpack(byte))
        q=self.g.life.inbox
        last=not q or q[0][0]!=source or q[0][2]
        if byte==10 or last:
            self.line(bytes(s['row']).decode(errors='replace').rstrip('\r'))
            s['row']=[]
            if source=='file':
                # A page can evoke grounded words. It cannot speak to Ada,
                # issue a control, or create a first-person observation.
                self.g.activate([w.casefold() for w in WORDS.findall(s['page'][-1])],'file')
            if not self.g.life.pad:
                self.moments.page(s['page'])
            self.moments.group=(s['page_start'],len(s['page']),
                ('size','amount','count','fill','end','case','wide','layout','forms','tail','supply','available','lack'))
        if last:
            rows=s['page']
            f['rows']=len(rows)
            f['blank']=int(any(not row.strip() for row in rows))
            f['repeat']=int(len(set(rows))<len(rows))
            f['asked']=int(any(row.rstrip().endswith('?') for row in rows))
            s['page']=[]

    def finish(self,decision):
        f=self.frame
        self.verbs.desk(decision)
        self.kinds.desk(decision)
        job=self.g.life.s['job']
        if (decision['action']=='check' and job.get('phase')=='checked'
            and not decision['guided'] and not job['read_guided']):
            source,kept,count=job['checked_sizes']
            # A notebook can gather several extracts. Its live card supplies
            # the count, while line coverage describes just this edit.
            if not self.g.life.pad or ('route' in f and 'available' in f):
                f['destination']=int(bool(self.g.life.pad))
                if source:f['coverage']=int(kept>0)+int(kept==source)
                self.moments.bind_result(f,count)
        self.patterns.sense(f)
        f['action']=ACTIONS.index(decision['action'])
        if decision['action']=='stage':
            job=self.g.life.s['job']
            if job.get('phase')=='staged':f['edit']=EDITS.index(job['edit'])
        # Register a run of an unchanged input only at its first contact.
        # Separate moves, different lines and physical clicks are events.
        self.g.concepts.experience(f)
        for k in ('action','use','delta','watts','heat'):
            if k in f and self.s['latest'].get(k,{}).get('value')==f[k]:del f[k]
        if not f:return
        step=self.g.l.steps
        records={}
        for k,v in f.items():
            rec=dict(point=step,value=v)
            if k in self.scales:rec['scale']=self.scales[k]
            self.moments.pair(rec,k)
            self.verbs.enrich(k,rec,f)
            self.perspective.enrich(k,rec,f)
            self.kinds.enrich(k,rec,f)
            self.patterns.enrich(k,rec,f)
            self.balance.enrich(k,rec)
            self.moments.opening(rec,k)
            records[k]=rec
            self.s['latest'][k]=rec
        self.moments.group=None
        self.recent[step]=(f,self.g.state().detach(),set(),self.scales,records)
        if len(self.recent)>self.g.cfg.attention_slots:self.recent.popitem(last=False)
        self.g.log('contact_frame',values=f,scales=self.scales)
        self.scales={}
        self.frame={}

    def teach(self,arg):
        if self.g.cfg.preview:raise ValueError('Preview is read only')
        point,channel,subject,terms,index=caption(arg.split())
        if point not in self.recent:raise ValueError('Contact unavailable or outside the live observation window')
        f,center,claimed,scales,_=self.recent[point]
        if channel not in f or channel in claimed:raise ValueError('Missing or already described contact')
        if index and channel not in scales:raise ValueError('No measured magnitude on that channel')
        claimed.add(channel)
        event=dict(point=point,channel=channel,value=f[channel],frame=center,
                   split=len(subject),anchor=index)
        if channel in scales:event['scale']=scales[channel]
        return self.queue(event,subject+terms)

    def queue(self,event,words):
        life=self.g.life
        ticket=self.s['started']+1+sum(int(i[0]=='outside' and i[2]) for i in life.inbox)
        self.s['pending'][ticket]=event
        life.push('outside',(' '.join(words)+'.\n').encode())
        return 'Label queued'

    def expose(self,terms,frame):
        for term in terms:
            n=self.g.s['forms'][term]
            n['count']+=1
            if 'center' not in n:n['center']=frame.clone()
            else:n['center'].lerp_(frame,1/n['count'])

    def contrast(self,keys,point):
        if point.get('trail'):
            from telling import learn
            return learn(self.g,keys,point)
        if 'link' in point:return self.verbs.learn(keys,point)
        if 'role' in point:return self.moments.learn(keys,point)
        g=self.g
        s=g.s
        pos=point['split']
        subject=' '.join(keys[:pos])
        terms=keys[pos:]
        i=point['anchor']
        w=terms[i]
        prefix=terms[0] if i and not point.get('voice') else ''
        tail=terms[-1] if len(terms)>i+1 else ''
        self.degrees.learn(point,w,prefix,tail)
        name='@'+point['channel']
        value=point['value']
        # A teacher points to a channel on one particular pulse. The observed
        # value comes from Ada. The teacher cannot set the value or an edge.
        a=s['axes'].setdefault(name,dict(n=0,visits={},terms={}))
        a['n']+=1
        visits=a['visits']
        visits[value]=visits.get(value,0)+1
        counts=a['terms'].setdefault(w,{})
        counts[value]=counts.get(value,0)+1
        topics=self.s['topics'].setdefault(subject,{})
        topics[name]=topics.get(name,0)+1
        self.expose(terms,point['frame'])
        if point.get('voice'):self.perspective.learn(point,terms)
        s['observations']+=1
        g.log('description',point=point['point'],channel=point['channel'],value=value,
              subject=subject,word=w,prefix=prefix,tail=tail,scale=point.get('scale'))
        g.recompute()

    def query(self,keys):
        hit=max(self.matches(keys),default=None)
        return hit[2] if hit else None

    def matches(self,keys):
        # A familiar topic can bring its last measurement to attention.
        # Capture it BEFORE the incoming question alters the sensory stream.
        topics=self.s['topics']
        # Prefer a more specific topic the teacher actually used, with
        # input order as the tie-breaker among equally specific topics.
        for k in topics:
            words=k.split()
            start=next((i for i,t in enumerate(keys) if t==words[0] and keys[i:i+len(words)]==words),None)
            if start is None:continue
            vals=topics[k]
            best=max(vals.values())
            winners=[name for name,n in vals.items() if n==best]
            if best>=3 and len(winners)==1:
                # A question-initial auxiliary cannot safely identify an
                # action. Prefer a more specific measured topic if present.
                if winners[0]=='@deed':
                    if start==0 and len(keys)>len(words):continue
                    yield 0,-start,winners[0]
                else:yield len(words),-start,winners[0]
