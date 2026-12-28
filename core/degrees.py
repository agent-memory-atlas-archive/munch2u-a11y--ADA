"""Learn optional neighbours of names for measured quantities.

Store support and the interval occupied by each modifier, never the caption.
Empty modifiers provide ordinary examples. Scales are shared across channels
in the same family. The topic and the base word remain local to the channel.
"""
from language_graph import WORDS

def caption(parts):
    if len(parts)<4 or not parts[0].isdecimal():
        raise ValueError('Use :label PULSE CHANNEL TOPIC [modifier] *word [noun]')
    point,channel,topic,*terms=parts
    subject=topic.split('+')
    marked=[i for i,t in enumerate(terms) if t.startswith('*')]
    if len(terms)==1 and not marked:marked=[0]
    if len(marked)!=1:raise ValueError('Mark one base word with *')
    i=marked[0]
    terms[i]=terms[i].removeprefix('*')
    if (i>1 or len(terms)-i>2 or not all(WORDS.fullmatch(t) for t in subject+terms)):
        raise ValueError('Use a topic and a word with an optional modifier and noun')
    return int(point),channel,subject,terms,i

def increment(d,k):
    d[k]=d.get(k,0)+1

class Degrees:
    def __init__(self,state):
        self.data=state.setdefault('degrees',dict(bands={},tails={}))

    def learn(self,point,stem,prefix,tail):
        channel=point['channel']
        value=point['value']
        endings=self.data['tails'].setdefault(channel,{}).setdefault(value,{})
        increment(endings,tail)
        if 'scale' not in point:return
        family,x=point['scale']
        if x==0:return
        bands=self.data['bands'].setdefault(family,{})
        b=bands.setdefault(prefix,dict(n=0,lo=x,hi=x,stems={}))
        b.update(n=b['n']+1,lo=min(x,b['lo']),hi=max(x,b['hi']))
        increment(b['stems'].setdefault(channel,{}),stem)

    def modify(self,focus,attention):
        channel=focus['axis'][1:]
        endings=self.data['tails'].get(channel,{}).get(focus['value'],{})
        result={}
        if endings:
            w=max(endings,key=endings.get)
            n=endings[w]
            if w and n>=3 and 2*n>sum(endings.values()):
                result.update(tail=w,tail_hits=n)
        w=self.grade(attention)
        if w is None:return result
        family,x=attention['scale']
        b=self.data['bands'][family][w]
        hits=b['stems'].get(channel,{}).get(focus['word'],0)
        result.update(prefix=w,scale=[family,x],hits=b['n'],pair_hits=hits)
        return result

    def grade(self,attention):
        if 'scale' not in attention:return None
        family,x=attention['scale']
        bands=self.data['bands'].get(family,{})
        # A physical zero difference is not an instance of a graded change.
        if not x or bands.get('',{}).get('n',0)<3:return None
        distances={k:max(0,b['lo']-x,x-b['hi']) for k,b in bands.items()}
        best=min(distances.values())
        winners=[k for k,d in distances.items() if d==best]
        if len(winners)!=1 or not winners[0]:return None
        w=winners[0]
        b=bands[w]
        # Require reuse across different base words before productive transfer.
        if b['n']<3 or len({s for v in b['stems'].values() for s in v})<2:return None
        return w
