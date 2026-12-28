"""Learn a first person construction from overheard questions and answers.

Keep word-to-channel counts and small grammatical links. Other speakers
cannot supply Ada's measurements, preferences or action history.
"""
import re
from language_graph import WORDS
from degrees import increment
from moments import winner


class Voices:
    def __init__(self,g):
        self.g=g
        self.pending=None

    def links(self):
        return self.g.contacts.s.get('voices',{})

    def observe(self,speaker,other,text):
        clauses=[s.strip() for s in re.findall(r'[^.!?]+[.!?]?',text) if s.strip()]
        last,self.pending=self.pending,None
        if not clauses:return
        if clauses[-1].endswith('?'):
            self.pending=(other.casefold(),speaker.casefold(),set(WORDS.findall(clauses[-1].casefold())))
        if self.g.cfg.preview or not last or last[:2]!=(speaker.casefold(),other.casefold()):return
        if clauses[0].endswith('?'):return
        words=WORDS.findall(clauses[0])
        reply=[w.casefold() for w in words]
        if len(reply)<3 or reply[0]!=self.g.contacts.verbs.link('agent'):return
        agent,cue=reply[:2]
        if cue not in last[2] or cue in self.g.direct or cue in self.g.contacts.s['topics']:return

        # Match a grounded name, optionally preceded by a determiner
        # and a narrower name witnessed on the same kind of instrument.
        for i,description in enumerate(reply[2:],2):
            for e in self.g.direct.get(description,[]):
                axis,value=e['axis'],e['value']
                if axis not in ('@use','@delta','@watts','@object','@speaker','@part','@adjust'):continue
                pre=reply[2:i]
                tail=reply[i+1:]
                child=None
                place=None
                if axis=='@part' and tail:
                    if len(tail)!=2 or tail[0] in self.g.direct:continue
                    venues=[e['value'] for e in self.g.direct.get(tail[1],[]) if e['axis']=='@kind']
                    if len(venues)!=1:continue
                    place=venues[0]
                    if winner(self.g.contacts.patterns.paired('part',place))!=value:continue
                if axis=='@adjust':
                    if len(pre)!=1 or len(tail)!=1 or tail[0] not in last[2]:continue
                    if self.g.contacts.query(tail)!='@tempo':continue
                elif axis=='@object':
                    if tail or len(pre)>2:continue
                    if pre:
                        kinds=[k['value'] for k in self.g.direct.get(pre[-1],[]) if k['axis']=='@kind']
                        if kinds:
                            if len(kinds)!=1 or self.g.contacts.kinds.parent(kinds[0])!=value:continue
                            child=kinds[0]
                            pre=pre[:-1]
                    if len(pre)>1 or (pre and pre[0] in self.g.direct):continue
                elif pre:continue
                # A comparative needs a previously learned time relation.
                timing=None
                if (axis=='@delta' and value and len(tail)==2
                    and self.g.contacts.moments.roles().get(tail[1])==0):
                    timing=tail
                row=self.g.contacts.s.setdefault('voices',{}).setdefault(cue,{}).setdefault(
                    axis,dict(speakers={},values={},subjects={}))
                increment(row['speakers'],speaker.casefold())
                increment(row['values'],value)
                increment(row['subjects'],agent)
                if place is not None:
                    increment(row.setdefault('places',{}),place)
                    increment(row.setdefault('connectors',{}),tail[0])
                if axis=='@adjust':
                    increment(row.setdefault('articles',{}),pre[0])
                    increment(row.setdefault('topics',{}),tail[0])
                if axis=='@object':
                    increment(row.setdefault('articles',{}),pre[0] if pre else '')
                    increment(row.setdefault('specific',{}).setdefault(value,{}),int(child is not None))
                if timing:
                    increment(row.setdefault('comparisons',{}),' '.join(timing))
                    increment(row.setdefault('changes',{}),value)
                # Overheard function words become pronounceable without
                # assigning them a physical reading or copying a sentence.
                for w,spelling in zip(reply,words):
                    node=self.g.s['forms'].setdefault(w,dict(spelling=spelling,heard=0,count=0))
                    node['heard']+=1
                self.g.log('observed_link',speaker=speaker,other=other,cue=cue,axis=axis,
                           word=description,value=value,child=child,comparison=timing,place=place)
                return

    def attend(self,keys,latest,explicit):
        c=self.g.contacts
        for cue in reversed(keys):
            evidence=self.links().get(cue,{})
            axis=winner({a:sum(row['values'].values()) for a,row in evidence.items()})
            if not axis:continue
            row=evidence[axis]
            if len(row['speakers'])<2 or len(row['values'])<2:continue
            if axis=='@adjust':
                # The example supplies grammar only. Evaluate Ada's own
                # observed outcomes in this exact physical context.
                if winner(row['topics']) not in keys or not explicit or explicit['axis']!='@tempo':continue
                subject=winner(row['subjects'])
                if not subject or not winner(row['articles']):continue
                return dict(self.g.contacts.balance.prefer(latest),subject=subject,predicate=cue)
            if explicit and explicit['axis'] not in (axis,'@deed'):return explicit
            if explicit and explicit['axis']=='@deed' and keys[-1] in c.s['topics']:return explicit
            subject=winner(row['subjects'])
            if not subject:continue
            rec=latest.get(axis[1:])
            absent=dict(axis=axis,value=None,point=None,missing_pair=True)
            if not rec:return absent
            roles=c.moments.roles()
            earlier=any(roles.get(w)==0 for w in keys)
            if earlier:
                # An older observation must belong to the same episode.
                # Avoid using the present-tense predicate for it.
                if 'older' not in rec:return absent
                marker=next(w for w in keys if roles.get(w)==0)
                return dict(axis=axis,marker=marker,**rec['older'])
            if axis=='@object' and not latest.get('visible'):return absent
            return dict(axis=axis,subject=subject,predicate=cue,
                        **{k:v for k,v in rec.items() if k!='older'})
        return explicit

    def expression(self,att,body):
        axis=att['axis']
        row=self.links()[att['predicate']][axis]
        parts=[att['subject'],att['predicate']]
        if axis=='@adjust':
            return parts+[winner(row['articles'])]+body+[winner(row['topics'])]
        if axis=='@object':
            article=winner(row.get('articles',{}))
            if article:parts.append(article)
            child=att['kind']
            value=att['value']
            if (winner(row.get('specific',{}).get(value,{}))
                and self.g.contacts.kinds.parent(child)==value):
                parts.extend(self.g.contacts.verbs.words('kind',child))
        parts.extend(body)
        if axis=='@part':
            relation=self.g.contacts.patterns.connector(att)
            kind=self.g.contacts.verbs.base('kind',att['kind'])
            if relation and kind:parts.extend([relation,kind])
        if axis=='@delta' and att['value'] and 'temperatures' in att and len(row.get('changes',{}))>=2:
            comparison=winner(row.get('comparisons',{}))
            if comparison:parts.extend(comparison.split())
        return parts
