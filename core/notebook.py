"""A topic notebook on the existing four-edit desk. No text becomes a command.

The operator names a topic, available pages and the quantity needed. The
learner samples a source with the shelf motor and operates the normal desk.
Only checked question cards can contribute. The saved policy has counts,
not words, filenames, expected answers or a copy of the event log.
"""
import json
import re
from pathlib import Path

import torch
import desk
from inflection import InflectedStudio
from school.actions import put_new

HELP=':need N then :notebook TOPIC [BOOK.txt ...] · :notebook · :notebook more · :notebook close'


def unique(data):
    result={}
    for line in data.decode().splitlines():
        text=line.strip()
        if not text.endswith('?') or not text[:-1].strip():continue
        key=' '.join(text.casefold().split())
        result.setdefault(key,text)
    return result


def pack(lines):
    return ''.join(x+'\n' for x in lines.values()).encode()


def write_page(folder,name,data):
    receipt=put_new(folder/name,data)
    return dict(path=str(folder/name),sha=receipt['sha'])


def read_page(ref):
    return desk.saved_page(ref) if ref else b''


class NotebookStudio(InflectedStudio):
    def announce(self):
        super().announce()
        self.s.setdefault('notebooks',dict(topics={},policy={},session=None))
        print('Question notebook · '+HELP)

    @property
    def library(self):
        return self.s['notebooks']

    @property
    def pad(self):
        return self.library['session']

    def summary(self):
        pad=self.pad
        session=None if pad is None else {k:pad[k] for k in
            ('topic','phase','need','count','card','pages','review','reason') if k in pad}
        return dict(session=session,topics=self.library['topics'],policy=self.library['policy'])

    def status(self):
        status=super().status()
        if 'notebooks' in self.s:status['notebook']=self.summary()
        return status

    def control(self,line):
        cmd,_,arg=line.partition(' ')
        if cmd==':notebook':
            args=arg.split()
            if not args:return json.dumps(self.summary())
            if self.cfg.preview:raise ValueError('Preview is read only')
            if args==['close']:
                if not self.pad:raise ValueError('No open notebook')
                return self.control(':withdraw')
            if args==['more']:
                if not self.pad or self.pad['phase']!='rest':raise ValueError('No paused search')
                self.pad['phase']='look'
                self.log('notebook_resume',topic=self.pad['topic'])
                return 'Search available again'
            topic,*names=args
            if not re.fullmatch('[a-zA-Z0-9_-]+',topic) or topic in ('more','close'):
                raise ValueError(HELP)
            n=self.l.gravity.contacts.moments.data['need']
            if not n:raise ValueError('Set :need N first')
            if (self.pad or self.s['job'] or self.task or self.panel['mode'] or self.s['guide']
                or self.s['teaching'] is not None or self.l.study):
                raise ValueError('Close the other instrument first')
            pages={name:desk.offer(name)['sha'] for name in dict.fromkeys(names)}
            # Freeze the prior edition. Do not silently read new entries back
            # as old knowledge in the same search.
            saved=self.library['topics'].get(topic)
            if not pages and not saved:raise ValueError('Offer a page for a new notebook')
            self.library['session']=dict(topic=topic,phase='look',pages=pages,review=saved,
                need=n,count=0,card=None,started=self.l.steps)
            c=self.l.gravity.contacts
            for k in ('supply','available','lack','route','gain'):c.s['latest'].pop(k,None)
            c.moments.data['reference']=None
            self.log('notebook_open',**self.pad)
            return 'Notebook open · '+topic
        if self.pad:
            if cmd==':withdraw':
                self.log('notebook_close',**self.summary())
                self.library['session']=None
                for k in ('supply','available','lack'):self.l.gravity.contacts.s['latest'].pop(k,None)
            elif cmd in (':play',':shelf',':bench',':offer',':guide',':show'):
                raise ValueError('Use :notebook close first')
        return super().control(line)

    @torch.no_grad()
    def browse(self,p):
        pad=self.pad
        # Blank card and partly filled card have different opportunities.
        context='more' if pad['count'] else 'start'
        stats=self.library['policy'].get(context,{})
        options=[]
        if pad['review']:options.append('review')
        if pad['pages']:options.append('explore')
        if not options:
            pad['phase']='empty'
            return
        bias={name:stats[name]['total']/(1+stats[name]['visits']) for name in options if name in stats}
        choice=self.choose('notebook source',options+['rest'],p,bias)
        if choice=='rest':
            pad['phase']='rest'
            self.log('notebook_rest',context=context)
            print('Ada notebook · rest')
            return
        if choice=='review':
            ref=pad['review']
            pad['review']=None
            job=dict(name=pad['topic']+'.txt',saved=ref,sha=ref['sha'],phase='offered')
        else:
            name=self.choose('notebook page',pad['pages'],p)
            job=dict(name=name,sha=pad['pages'].pop(name),phase='offered')
        pad.update(phase='work',route=choice,context=context,selected=self.l.steps)
        self.s['job']=job
        # Reuse the original private, nontextual task signal across pages.
        self.purpose.offer()
        if 'signal' in pad:self.purpose.bind(pad['signal'])
        self.push('offer',(job['name']+'\n').encode())
        self.log('notebook_source',context=context,route=choice,**job)
        print('Ada notebook ·',choice,job['name'])

    def file_checked(self):
        pad=self.pad
        job=self.s['job']
        topic=pad['topic']
        d=Path(job['result'])
        receipt=json.loads((d/'receipt.json').read_bytes())
        output=(d/'result.txt').read_bytes()
        if (receipt['input_sha']!=job['sha'] or receipt['step']!=self.l.steps
            or receipt['result']['sha']!=desk.digest(output) or receipt['guided']
            or receipt['edit']!=job['edit'] or job['read_guided']):
            raise ValueError('Card is missing its check')
        # Keep archival deduplication separate from what was actually
        # opened today. Unread old pages cannot satisfy a present need.
        old=self.library['topics'].get(topic)
        archive=unique(read_page(old))
        active=unique(read_page(pad['card']))
        if len(active)!=pad['count']:raise ValueError('Working card changed')
        extracted=unique(output) if job['edit']=='questions' else {}
        fresh={k:v for k,v in extracted.items() if k not in archive}
        for k,v in extracted.items():active.setdefault(k,v)
        delta=len(active)-pad['count']
        archive.update(fresh)
        folder=self.root/f'notebook-{self.l.steps}'
        folder.mkdir()
        note=write_page(folder,'notes.txt',pack(archive)) if fresh else old
        card=write_page(folder,'card.txt',pack(active))
        # Measured reduction of missing rows per source line consumed.
        # Ignoring cost would reward reading a large pile for a single line.
        rows=len((Path(job['path'])/'input.txt').read_bytes().decode().splitlines())
        helped=min(delta,pad['need']-pad['count'])
        utility=helped/max(1,rows) if helped else -1.
        data=dict(topic=topic,choice=pad['selected'],route=pad['route'],context=pad['context'],
                  checked=job['result'],checked_sha=desk.sha(d/'receipt.json'),prior=old,
                  working=pad['card'],card=card,notebook=note,added=len(fresh),gain=delta,
                  need=pad['need'],count=len(active),lines=rows,utility=utility)
        proof=write_page(folder,'receipt.json',json.dumps(data,indent=2).encode())
        if note:self.library['topics'][topic]=note
        stats=self.library['policy'].setdefault(pad['context'],{})
        row=stats.setdefault(pad['route'],dict(visits=0,total=0.))
        row['visits']+=1
        row['total']+=utility
        pad.update(card=card,count=len(active))
        c=self.l.gravity.contacts
        c.frame.update(route=int(pad['route']=='review'),gain=int(delta>0))
        # Pair consecutive checks within this opening of the notebook.
        # The contact's point is still the real pulse. Pages take many pulses.
        pad['checks']=pad.get('checks',0)+1
        c.moments.group=(pad['started'],pad['checks'],('supply','available','lack'))
        c.moments.page(list(active.values()))
        pad['phase']=('ready' if len(active)>=pad['need'] else
                      'look' if pad['pages'] or pad['review'] else 'empty')
        self.log('notebook_checked',receipt=proof,phase=pad['phase'],**data)
        print('Ada notebook ·',topic,pad['phase'],len(active),'of',pad['need'],'·',card['path'])

    def motor(self,p,receiving):
        decision=super().motor(p,receiving)
        pad=self.pad
        if not pad or self.cfg.preview or decision['guided']:return decision
        try:
            if pad['phase']=='work':
                if self.s['job']['phase']=='refused':raise ValueError('Desk refused a page')
                if decision['action']=='check':
                    signal=(self.purpose.s['goal'] or {}).get('signal')
                    if signal and 'signal' not in pad:pad['signal']=signal
                    self.file_checked()
            elif (pad['phase']=='look' and decision['action']=='wait' and not receiving
                  and not self.inbox and not self.s['draft']):
                # As in Play, the secondary hand is available on a free wait.
                self.browse(p)
        except (OSError,ValueError) as error:
            pad.update(phase='error',reason=str(error))
            self.log('notebook_error',reason=str(error))
            print('Notebook unavailable',error)
        return decision
