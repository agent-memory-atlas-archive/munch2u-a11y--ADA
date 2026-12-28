"""Learn byte pair merges from local classroom text. Never cross word boundaries."""
from collections import Counter
import re
WORDS=re.compile(rb"[A-Za-z0-9']+|.",re.S)
def merge(tokens,pair,i):
    out=[];j=0
    while j<len(tokens):
        if tokens[j:j+2]==pair:out.append(i);j+=2
        else:out.append(tokens[j]);j+=1
    return tuple(out)

class Codec:
    def __init__(self,pairs):
        self.pairs=[tuple(x)for x in pairs]
        self.forms=[bytes([i])for i in range(256)]
        self.ranks={}
        for a,b in self.pairs:
            self.ranks[a,b]=len(self.forms)
            self.forms.append(self.forms[a]+self.forms[b])
        self.ids={s:i for i,s in enumerate(self.forms)}
        assert len(self.ids)==len(self.forms)

    @classmethod
    def fit(cls,lines,minimum):
        words=Counter(tuple(w)for s in lines for w in WORDS.findall(s) if len(w)>1)
        rules=[]
        while True:
            pairs=Counter()
            for w,k in words.items():
                for p in zip(w,w[1:]):pairs[p]+=k
            if not pairs or max(pairs.values())<minimum:break
            best=max(pairs,key=lambda p:(pairs[p],p))
            words={merge(w,best,256+len(rules)):k for w,k in words.items()}
            rules.append(best)
        return cls(rules)

    def word(self,s):
        ids=tuple(s)
        while len(ids)>1:
            rank=min((self.ranks[p]for p in zip(ids,ids[1:])if p in self.ranks),default=None)
            if rank is None:break
            ids=merge(ids,self.pairs[rank-256],rank)
        return ids
    def encode(self,s):
        return [i for w in WORDS.findall(s) for i in self.word(w)]
    def decode(self,ids):
        return b''.join(self.forms[i]for i in ids)
