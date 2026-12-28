"""The workbench uses only these three primitives from the workshop."""
import hashlib
import subprocess


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def isolated(desk,argv):
    # No shell, inherited environment, network, user home or writable host mount.
    cmd=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
         '--cap-drop','ALL','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
         '--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp',
         '--ro-bind',str(desk.resolve()),'/desk','--chdir','/desk','--',*argv]
    proc=subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return proc.stdout,dict(argv=argv,returncode=proc.returncode,output_sha=digest(proc.stdout))


def put_new(path,blob):
    with path.open('xb') as f:
        f.write(blob)
    if path.read_bytes()!=blob:
        raise ValueError('Write did not persist')
    return dict(file=path.name,sha=digest(blob))
