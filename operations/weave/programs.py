"""Compile only the editor's validated expressions. The host never evaluates learner code."""
import hashlib
import json
import subprocess
from pathlib import Path

from school.actions import isolated, put_new
from .editor import expression

def pack(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()

def fingerprint(x):
    return hashlib.sha256(pack(x)).hexdigest()

def lines_ok(rows):
    return isinstance(rows, list) and all(isinstance(t, str) and
        (t + '\n').splitlines() == [t] for t in rows)

def checked(rows):
    if not lines_ok(rows):
        raise ValueError('Use a JSON list of strings with one line per string')
    return rows

def render(steps):
    if not steps:
        raise ValueError('No program')
    src = ['"""A Weave text program. Supply UTF-8 filenames in order or pipe text on stdin."""',
           'import json', 'from pathlib import Path', 'import sys', '']
    for i, step in enumerate(steps, 1):
        expr, _ = expression(step)
        src += [f'def step_{i}(lines):', '    return ' + expr, '']
    src += ['def transform(lines):']
    for i in range(1, len(steps)+1):
        src += [f'    lines = as_lines(step_{i}(lines))']
    src += ['    return lines']
    return ('\n'.join(src) + r'''


def as_lines(result):
    if isinstance(result, (str, bytes, set, dict)):
        raise TypeError('expected an ordered sequence of lines')
    rows = list(result)
    if any(not isinstance(t, str) or (t + '\n').splitlines() != [t] for t in rows):
        raise ValueError('invalid output lines')
    return rows


if __name__ == '__main__':
    paths = sys.argv[1:]
    if paths[:1] == ['--examples']:
        batch = json.loads(Path(paths[1]).read_bytes())
        print(json.dumps([transform(lines) for lines in batch]))
    else:
        rows = []
        for p in paths:
            rows.extend(Path(p).read_bytes().decode('utf-8').splitlines())
        if not paths:
            rows = sys.stdin.buffer.read().decode('utf-8').splitlines()
        sys.stdout.buffer.write(''.join(t + '\n' for t in transform(rows)).encode('utf-8'))
''').encode()

def run(desk, steps, sources=None, batch=None):
    """Use the exact same module for examples, full input and export."""
    desk.mkdir()
    source = render(steps)
    receipt = dict(folder=str(desk), program=put_new(desk/'program.py', source), inputs=[])
    args = ['/usr/bin/python3','-I','-S','-B','program.py']
    if batch is not None:
        receipt['inputs'].append(put_new(desk/'examples.json', pack(batch)))
        args.extend(['--examples','examples.json'])
    else:
        for i, blob in enumerate(sources):
            name = f'input-{i}.txt'
            receipt['inputs'].append(put_new(desk/name, blob))
            args.append(name)
    try:
        output, proof = isolated(desk, args)
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.decode(errors='replace').strip()
        if 'program.py' not in msg:
            raise
        receipt.update(status='error', error=msg.splitlines()[-1], process=dict(
            argv=args, returncode=exc.returncode, stderr=put_new(desk/'error.txt', exc.stderr)))
        return None, receipt
    if proof['returncode'] or hashlib.sha256(output).hexdigest()!=proof['output_sha']:
        raise RuntimeError('Missing or invalid program result')
    name = 'actual.json' if batch is not None else 'result.txt'
    receipt.update(status='written',process=proof,output=put_new(desk/name,output))
    if batch is not None:
        rows = json.loads((desk/name).read_bytes())
        if len(rows)!=len(batch) or not all(lines_ok(lines) for lines in rows):
            raise RuntimeError('Invalid example run')
    else:
        rows = (desk/name).read_bytes().decode().splitlines()
        if ''.join(line+'\n' for line in rows).encode()!=output:
            raise RuntimeError('Output readback mismatch')
    if (desk/'program.py').read_bytes()!=source:
        raise RuntimeError('Program changed during execution')
    return rows, receipt
