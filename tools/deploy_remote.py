#!/usr/bin/env python3
"""Deploy RI-BRT code to a Linux SSH server using Paramiko SFTP.

Usage:
  python tools/deploy_remote.py --host 10.214.65.116 --user wuwenyi \
    --local C:/Users/lenovo/Desktop/RI-BRT/code --remote ~/RI-BRT/code

Password is requested interactively and is not stored.
"""
import argparse, getpass, os, pathlib, stat, posixpath, sys
import paramiko

SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', 'checkpoints', 'logs'}
SKIP_SUFFIX = {'.ckpt', '.pth', '.pt', '.bin', '.zip', '.7z', '.rar'}

def sftp_mkdirs(sftp, path):
    parts=[]
    while path not in ('', '/'):
        parts.append(path); path=posixpath.dirname(path)
    for p in reversed(parts):
        try: sftp.stat(p)
        except FileNotFoundError: sftp.mkdir(p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--host', required=True); ap.add_argument('--user', required=True)
    ap.add_argument('--local', default=str(pathlib.Path.cwd()))
    ap.add_argument('--remote', default='~/RI-BRT/code')
    ap.add_argument('--password', default=None)
    args=ap.parse_args()
    password=args.password or getpass.getpass('SSH password: ')
    local=pathlib.Path(args.local).resolve()
    ssh=paramiko.SSHClient(); ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(args.host, username=args.user, password=password, look_for_keys=False, allow_agent=False, timeout=15)
    stdin, stdout, stderr=ssh.exec_command('python3 - <<PY\nimport os\nprint(os.path.expanduser(%r))\nPY' % args.remote)
    remote=stdout.read().decode().strip() or args.remote.replace('~', f'/home/{args.user}', 1)
    sftp=ssh.open_sftp(); sftp_mkdirs(sftp, remote)
    n=0
    for root, dirs, files in os.walk(local):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel=pathlib.Path(root).relative_to(local).as_posix()
        rdir=remote if rel=='.' else posixpath.join(remote, rel)
        sftp_mkdirs(sftp, rdir)
        for fn in files:
            lp=pathlib.Path(root)/fn
            if lp.suffix.lower() in SKIP_SUFFIX: continue
            rp=posixpath.join(rdir, fn)
            sftp.put(str(lp), rp)
            if fn.endswith('.sh'):
                try: sftp.chmod(rp, 0o755)
                except Exception: pass
            n+=1
    print(f'Uploaded {n} files to {args.user}@{args.host}:{remote}')
    sftp.close(); ssh.close()
if __name__=='__main__': main()

