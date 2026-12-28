"""Evidence for first-person reports. No text, speech or task scores feed the hand."""
from language_graph import WORDS
from degrees import increment
from moments import winner

class Perspective:
    def __init__(self,c):
        self.c=c
        self.g=c.g

    def supports(self,ch):
        return ch in ('tilt','attempt','ability','pick','plan','lack','tempo','ease','route','gain','destination','coverage')

    def pick(self,index):
        # Called only on the learner's own switch, never the operator's offer.
        self.c.frame['pick']=index

    def hand(self,scores,key,x,y):
        f=self.c.frame
        best=max(scores)
        if scores.count(best)==1:f['tilt']=scores.index(best)-1
        else:self.c.s['latest'].pop('tilt',None)
        f['attempt']=key-1
        # A deliberate stay says nothing about whether movement was possible.
        f['ability']=0 if key==1 else (1 if x!=y else -1)

    def enrich(self,ch,r,f):
        if ch=='pick':
            old=self.c.s['latest'].get(ch)
            if old:r['older']={k:v for k,v in old.items() if k!='older'}
        if ch=='tilt':r['other']=f['attempt']

    def teach(self,arg):
        if self.g.cfg.preview:raise ValueError('Preview is read only')
        parts=arg.split()
        if len(parts)<4 or not parts[0].isdecimal():
            raise ValueError('Use :voice PULSE CHANNEL TOPIC ... *WORD [tail]')
        pt,ch,topic,*terms=parts
        pt=int(pt)
        if not self.supports(ch) or pt not in self.c.recent:raise ValueError('Need a recent supported contact')
        f,center,used,_,_=self.c.recent[pt]
        marks=[i for i,t in enumerate(terms) if t.startswith('*')]
        if len(marks)!=1 or len(terms)>marks[0]+2:raise ValueError('Mark one anchor and at most one tail')
        i=marks[0]
        terms[i]=terms[i][1:]
        words=topic.split('+')
        if not all(WORDS.fullmatch(w) for w in words+terms):raise ValueError('Use words')
        if ch not in f or ch in used:raise ValueError('Missing or already described contact')
        used.add(ch)
        event=dict(point=pt,channel=ch,value=f[ch],frame=center,
                   split=len(words),anchor=i,voice=True)
        return self.c.queue(event,words[:-1]+[words[-1]+'.']+terms)

    def learn(self,event,terms):
        # Edges point back from the anchor, scoped to the measured value.
        # Count once per actual move, switch or complete line. No phrase storage.
        links=self.c.s.setdefault('leads',{}).setdefault(event['channel'],{}).setdefault(event['value'],{})
        i=event['anchor']
        for prev,word in zip(['']+terms[:i],terms[:i+1]):
            increment(links.setdefault(word,{}),prev)
        self.g.log('voice_edges',point=event['point'],axis=event['channel'],terms=terms,anchor=i)

    def clause(self,ch,v):
        terms=self.c.verbs.words(ch,v)
        if not terms:return []
        links=self.c.s.get('leads',{}).get(ch,{}).get(v,{})
        path=[terms[0]]
        while True:
            word=winner(links.get(path[-1],{}))
            if word is None or word in path:return []
            if not word:return path[::-1]+terms[1:]
            path.append(word)

    def join(self,parts):
        number,role,word=parts
        if not number.isdecimal() or not WORDS.fullmatch(word):raise ValueError('Use :join PULSE contrast WORD')
        pt=int(number)
        if pt not in self.c.recent:raise ValueError('Observation expired')
        f,center,used,_,_=self.c.recent[pt]
        if 'tilt' not in f or f['tilt']==f['attempt'] or ('link',role) in used:
            raise ValueError('Need a new contrast on a single move')
        a=self.clause('tilt',f['tilt'])
        b=self.clause('attempt',f['attempt'])
        if not a or not b:raise ValueError('Ground both observations first')
        used.add(('link',role))
        event=dict(point=pt,frame=center,channel='tilt',value=f['tilt'],link=role,
                   index=len(a),attr='attempt',cue=word.casefold())
        return self.c.queue(event,a+[word]+b)

    def expression(self,ch,r):
        terms=self.clause(ch,r['value'])
        if not terms:return
        if ch=='tilt' and r['value']!=r['other']:
            word=self.c.verbs.link('contrast')
            other=self.clause('attempt',r['other'])
            if word and other:terms+= [word]+other
        return ([r['marker']] if r.get('marker') else [])+terms
