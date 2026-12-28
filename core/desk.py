"""Only operator-offered shelf items. No execution of model text or host writes to sources."""
import hashlib
import json
import re
from pathlib import Path
from school.actions import isolated, put_new

SHELF = Path(__file__).resolve().parent.parent/'Books'
def digest(data):
    return hashlib.sha256(data).hexdigest()

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def book(name):
    p = SHELF / name
    if (not re.fullmatch(r'[\w-]+\.txt',name) or SHELF.is_symlink() or
            p.is_symlink() or not p.is_file()):
        raise ValueError('Offer one existing plain .txt name in Books')
    return p

# These four motor operations are fixed. Only the choice comes from the network.
PROGRAM = b"""import sys
from pathlib import Path
rows = Path('input.txt').read_bytes().decode().splitlines()
op = sys.argv[1]
if op == 'blanks':
    rows = [s for s in rows if s.strip()]
elif op == 'distinct':
    rows = list(dict.fromkeys(rows))
elif op == 'questions':
    rows = [s for s in rows if s.rstrip().endswith('?')]
elif op == 'shortest':
    rows = sorted(rows,key=len)
else:
    raise ValueError(op)
sys.stdout.buffer.write(''.join(x+'\\n' for x in rows).encode())
"""

def check_rows(data, edit):
    rows = data.decode().splitlines()
    seen = set()
    if edit=='distinct':
        return [r for r in rows if not (r in seen or seen.add(r))]
    if edit=='blanks':
        return [r for r in rows if r and not r.isspace()]
    if edit=='questions':
        return [r for r in rows if r.strip()[-1:]=='?']
    if edit=='shortest':
        return [x[1] for x in sorted(enumerate(rows),key=lambda t:(len(t[1]),t[0]))]
    raise ValueError(edit)

def offer(name):
    return dict(name=name, sha=sha(book(name)), phase='offered')

def saved_page(ref):
    # Only known immutable editions in this launcher's own runs. Neither
    # the operator nor the speaker can pass a path as a notebook reference.
    if not re.fullmatch(r'runs/[a-zA-Z0-9_-]+/[0-9]{8}-[0-9]{6}-[0-9a-f]{8}/notebook-[0-9]+/(notes|card)\.txt',ref['path']):
        raise ValueError('Invalid notebook location')
    path=Path(ref['path'])
    if any(p.is_symlink() for p in [path,*path.parents]) or not path.is_file():
        raise ValueError('Missing notebook page')
    data=path.read_bytes()
    if digest(data)!=ref['sha']:raise ValueError('Notebook changed')
    return data

def act(job, action, edit, step, root, guided):
    data=saved_page(job['saved']) if 'saved' in job else book(job['name']).read_bytes()
    if digest(data)!=job['sha']:
        raise ValueError('Source changed. Offer the file again.')
    info=dict(name=job['name'], input_sha=job['sha'], step=step, guided=guided, action=action)
    if action=='read' and job['phase']=='offered':
        data.decode()
        job.update(phase='opened',opened=step,read_guided=guided)
        return dict(info,bytes=len(data)),data
    if action=='stage' and job['phase']=='opened':
        dest=root/('edit-'+str(step))
        dest.mkdir()
        receipt=dict(info,edit=edit,read_step=job['opened'],read_guided=job['read_guided'],
                     source=put_new(dest/'input.txt',data),code=put_new(dest/'program.py',PROGRAM))
        out,proc=isolated(dest,['/usr/bin/python3','-I','-S','-B','program.py',edit])
        if proc['returncode'] or digest(out)!=proc['output_sha']:
            raise ValueError('Unverified sandbox result')
        receipt.update(process=proc,preview=put_new(dest/'preview.txt',out))
        saved=put_new(dest/'stage.json',json.dumps(receipt,indent=2).encode())
        job.update(phase='staged',edit=edit,path=str(dest),stage_sha=saved['sha'])
        return dict(info,stage=saved,folder=str(dest),edit=edit,rows=len(out.decode().splitlines())),out
    if action=='check' and job['phase']=='staged':
        p=Path(job['path'])
        stage=json.loads((p/'stage.json').read_bytes())
        out=(p/'preview.txt').read_bytes()
        expected=check_rows(data,job['edit'])
        if (sha(p/'stage.json')!=job['stage_sha'] or stage['edit']!=job['edit'] or
            stage['input_sha']!=job['sha'] or (p/'input.txt').read_bytes()!=data or
            (p/'program.py').read_bytes()!=PROGRAM or digest(out)!=stage['preview']['sha'] or
            out!=''.join(row+'\n' for row in expected).encode()):
            raise ValueError('Read-back mismatch')
        dest=root/('checked-'+str(step))
        dest.mkdir()
        receipt=dict(info,folder=str(dest),stage=job['path'],stage_sha=job['stage_sha'],
                     edit=job['edit'],rows=len(expected),result=put_new(dest/'result.txt',out))
        proof=put_new(dest/'receipt.json',json.dumps(receipt,indent=2).encode())
        # Only a successful readback can pair the source with the final output.
        job.update(phase='checked',result=str(dest),
                   checked_sizes=(len(data.decode().splitlines()),len(expected),
                                  len({s.strip().casefold() for s in expected if s.rstrip().endswith('?')})))
        return dict(receipt,receipt=proof),b''
    raise ValueError('Out of sequence')
