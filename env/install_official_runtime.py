#!/usr/bin/env python3
"""Install the official SGLang Inkling runtime (image lmsysorg/sglang:dev-inkling-2-small) into a directory of a pod whose
image you cannot change (e.g. a Coyote / Kueue hold pod).

If you can start a container from the image itself, you do not need this script: run serve/serve_c1_best.sh inside
lmsysorg/sglang:dev-inkling-2-small@sha256:121d70fa... directly.

What it does: pulls the pinned linux/amd64 manifest's layers from Docker Hub (78 layers, 15.7 GB), checks every layer's
sha256, unpacks them in order with OCI whiteout handling into <root>/rootfs (34 GB), and writes <root>/official.env.
It creates NO links: the image's venv uses absolute paths (/opt/sglang, /opt/python, /sgl-workspace), so
env/switch_runtime.sh points those paths at <root>/rootfs before serving.

  python3 env/install_official_runtime.py [--root /mnt/ephemeral/sglang-official] [--digest sha256:...]
  (or: bash run.sh install, which takes both from config/c1_best.env)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = 'lmsysorg/sglang'
MANIFEST = 'sha256:121d70faa8b6c454f0b565205ca10ec1e3c12fa8e76c2f4395a13dadf21bbb11'  # dev-inkling-2-small (nightly-dev-20261115-7b5fb39b), linux/amd64
LINKS = ['/opt/sglang', '/opt/python', '/root/miles', '/root/Megatron-LM', '/sgl-workspace']


def token():
    url = f'https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull'
    return json.load(urllib.request.urlopen(url, timeout=60))['token']


def get(url, tok, accept=None):
    req = urllib.request.Request(url, headers={'Authorization': f'Bearer {tok}', **({'Accept': accept} if accept else {})})
    return urllib.request.urlopen(req, timeout=300)


def say(**v):
    print(json.dumps(dict(v, time=time.strftime('%H:%M:%SZ', time.gmtime()))), flush=True)


def download(layer, dest, tok_box):
    want = layer['digest'].split(':', 1)[1]
    if dest.exists() and dest.stat().st_size == layer['size']:
        return dest
    for attempt in range(5):
        try:
            h = hashlib.sha256()
            tmp = dest.with_suffix('.part')
            with get(f'https://registry-1.docker.io/v2/{REPO}/blobs/{layer["digest"]}', tok_box[0]) as r, tmp.open('wb') as f:
                while chunk := r.read(8 << 20):
                    h.update(chunk)
                    f.write(chunk)
            if h.hexdigest() != want:
                raise IOError(f'digest mismatch for {layer["digest"]}')
            tmp.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001 -- token expiry (401), transient network
            say(event='layer_retry', digest=layer['digest'][:19], attempt=attempt, error=repr(e)[:200])
            tok_box[0] = token()
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f'could not download {layer["digest"]}')


def remove(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def apply_layer(tgz, rootfs):
    """Unpack one layer: whiteouts delete what lower layers put there, an opaque marker empties its directory."""
    with tarfile.open(tgz, 'r|gz') as tar:
        for m in tar:
            name = m.name.lstrip('./').lstrip('/')
            if not name:
                continue
            parent, base = os.path.split(name)
            if base == '.wh..wh..opq':
                d = rootfs / parent
                if d.is_dir():
                    for child in d.iterdir():
                        remove(child)
                continue
            if base.startswith('.wh.'):
                target = rootfs / parent / base[len('.wh.'):]
                if target.exists() or target.is_symlink():
                    remove(target)
                continue
            if m.ischr() or m.isblk() or m.isfifo():
                continue
            target = rootfs / name
            if (target.exists() or target.is_symlink()) and not (m.isdir() and target.is_dir() and not target.is_symlink()):
                remove(target)
            m.name = name
            if m.islnk():
                m.linkname = m.linkname.lstrip('./').lstrip('/')
            tar.extract(m, rootfs, set_attrs=True, filter='fully_trusted')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/mnt/ephemeral/sglang-official')
    ap.add_argument('--digest', default=MANIFEST, help='linux/amd64 manifest digest of the image (config/c1_best.env)')
    args = ap.parse_args()
    root = Path(args.root)
    layers_dir, rootfs = root / 'layers', root / 'rootfs'
    layers_dir.mkdir(parents=True, exist_ok=True)
    done = root / 'rootfs.done'
    tok_box = [token()]
    manifest = json.load(get(f'https://registry-1.docker.io/v2/{REPO}/manifests/{args.digest}', tok_box[0],
                             'application/vnd.oci.image.manifest.v1+json'))
    layers = manifest['layers']
    config = json.load(get(f'https://registry-1.docker.io/v2/{REPO}/blobs/{manifest["config"]["digest"]}', tok_box[0]))
    (root / 'image-config.json').write_text(json.dumps(config))
    if done.exists() and done.read_text().strip() != args.digest:
        raise SystemExit(f'{root} holds {done.read_text().strip()}, not {args.digest}: use another --root')
    if not done.exists():
        say(event='download', layers=len(layers), gb=round(sum(l['size'] for l in layers) / 1e9, 1))
        with ThreadPoolExecutor(8) as pool:
            paths = list(pool.map(lambda l: download(l, layers_dir / (l['digest'].split(':')[1] + '.tgz'), tok_box), layers))
        say(event='downloaded')
        if rootfs.exists():
            shutil.rmtree(rootfs)
        rootfs.mkdir()
        for i, p in enumerate(paths):
            apply_layer(p, rootfs)
            if i % 20 == 0:
                say(event='applied', layer=i, of=len(paths))
        done.write_text(args.digest + '\n')
        shutil.rmtree(layers_dir)
        say(event='rootfs_ready')
    links = [l for l in LINKS if (rootfs / l.lstrip('/')).exists()]
    env = {k: v for k, v in (e.split('=', 1) for e in config['config'].get('Env', []))}
    libdirs = [rootfs / 'usr/lib/x86_64-linux-gnu', rootfs / 'usr/local/lib', rootfs / 'usr/local/cuda/lib64']
    lines = [
        f'export VIRTUAL_ENV=/opt/sglang',
        f'export PATH=/opt/sglang/bin:{rootfs}/usr/local/bin:$PATH',
        'export CUDA_HOME=/usr/local/cuda',
        'export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}' + ':'.join(str(d) for d in libdirs),
        f'export SGLANG_OFFICIAL_ROOT={rootfs}',
    ] + [f'export {k}={json.dumps(v)}' for k, v in env.items()
         if k in ('FLASHINFER_VERSION', 'SGLANG_RUST_BUILD_MODE', 'GDRCOPY_HOME', 'UV_PYTHON_INSTALL_DIR')]
    (root / 'official.env').write_text('\n'.join(lines) + '\n')
    say(event='installed', env=str(root / 'official.env'), links_to_switch=links)


if __name__ == '__main__':
    sys.exit(main())
