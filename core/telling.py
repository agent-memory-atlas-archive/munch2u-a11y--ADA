"""Induce local grammatical transitions from descriptions of measured events.

The label graph sees no renderer, game rules, menu names or answer key.
A caption can ground a term only by contrast across multiple actual events.
"""
from degrees import increment
from language_graph import WORDS
from collections import defaultdict

def learn(g,keys,event):
    state=g.contacts.s.setdefault('descriptions',{})
    n=event['split']
    topic=' '.join(keys[:n])
    body=keys[n:]
    links=state.setdefault(topic,{})
    for a,b in zip(['']+body,body+['']):
        increment(links.setdefault(a,{}),b)
    g.contacts.expose(set(body),event['frame'])
    # Count a word only once per experience, including several captions.
    # The experience supplies numerical values. The teacher supplies no slots.
    for name,value in event['values'].items():
        a=g.s['axes'].setdefault('@'+name,dict(n=0,visits={},terms={}))
        if a.get('point')!=event['point']:
            a.update(point=event['point'],seen={},n=a['n']+1)
            increment(a['visits'],value)
        for w in body:
            if w not in a['seen']:
                increment(a['terms'].setdefault(w,{}),value)
                a['seen'][w]=1
    g.s['observations']+=1
    g.recompute()
    g.log('trail_lesson',point=event['point'],topic=topic,words=body)

def associations(g):
    return {w:[e for e in entries if e['axis'].startswith('@path_')]
            for w,entries in g.direct.items() if any(e['axis'].startswith('@path_') for e in entries)}

def attend(g,keys,latest):
    point=g.life.trail_point()
    if point is None:return
    topics=g.contacts.s.get('descriptions',{})
    # Prefer the longest learned topic actually present in this question.
    found=[t for t in topics if (' '+t+' ') in (' '+' '.join(keys)+' ')]
    if not found:return
    topic=max(found,key=lambda t:len(t.split()))
    labels=associations(g)
    if any(len(v)!=1 for v in labels.values()):return
    roles={w:v[0]['axis'] for w,v in labels.items()}
    # Pool adjacent edges through their induced roles. Function words remain
    # lexical. No example sequence or positions are copied into the response.
    edges=defaultdict(dict)
    for w,out in topics[topic].items():
        src=roles.get(w,w)
        for b,n in out.items():
            dst=roles.get(b,b)
            edges[src][dst]=edges[src].get(dst,0)+n
    # Use the same learned time roles as other paired sensory contacts.
    # First check that the witness belongs to this board, then select one
    # whole observation. Never substitute current features for missing ones.
    times=g.contacts.moments.roles()
    role=next((times[k] for k in keys if k in times),None)
    current=point
    scene={}
    for ch in set(roles.values()):
        rec=latest.get(ch[1:])
        if not rec or rec['point']!=current:return
        if role==0:
            rec=rec.get('older')
            if not rec:return dict(axis=ch,point=None,value=None,missing_pair=True,role=role,topic=topic)
        scene[ch]=rec
    points={rec['point'] for rec in scene.values()}
    if len(points)!=1:return
    point=points.pop()
    names={}
    for w,row in labels.items():
        ch=roles[w]
        if row[0]['value']==scene[ch]['value']:names[ch]=w
    route={};agenda=[''];anchor=None
    while agenda:
        src=agenda.pop()
        if src in route:continue
        if src.startswith('@'):
            if src not in names:return
            if not anchor:anchor=src
        links={b:n for b,n in edges[src].items() if n>=3}
        if not links:return
        route[src]=links
        agenda.extend(b for b in links if b)
    if not anchor or not any('' in out for out in route.values()):return
    # Only accept acyclic descriptions so each reachable branch terminates.
    done=set()
    def check(w,seen):
        if w in seen:return False
        if w in done:return True
        if not all(check(b,seen|{w}) for b in route[w] if b):return False
        done.add(w)
        return True
    if not check('',set()):return
    flow={names.get(src,src):{names.get(dst,dst):n for dst,n in out.items()}
          for src,out in route.items()}
    return dict(axis=anchor,point=point,value=scene[anchor]['value'],telling=flow,
                topic=topic,role=role,current=current)
