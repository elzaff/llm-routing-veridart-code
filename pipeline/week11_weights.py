"""Fetch one pinned Qwen3 checkpoint at a time into Week 11's private directory."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import requests

MODELS = {
    'qwen3-1.7b-think': ('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
    'qwen3-4b-original-think': ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
    'qwen3-8b-think': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
}
ROOT = Path('runs/week11')


def fetch(model_id: str) -> Path:
    repo, revision = MODELS[model_id]
    return fetch_revision(ROOT, repo, revision)


def fetch_revision(root: Path, repo: str, revision: str) -> Path:
    folder = root / 'weights' / revision
    folder.mkdir(parents=True, exist_ok=True)
    response = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=30)
    response.raise_for_status()
    info = response.json()
    if info['sha'] != revision:
        raise ValueError('Unexpected revision')
    for entry in info['siblings']:
        name = entry['rfilename']
        if not name.endswith(('.json', '.safetensors', '.txt')) or Path(name).name != name:
            continue
        path = folder / name
        if path.exists() and path.stat().st_size == entry['size']:
            continue  # Only atomically published, verified files are reused.
        part = folder / (name + '.part')
        if shutil.disk_usage(folder).free < entry['size'] + 20 * 2**30:
            raise OSError('Preserving 20 GiB of disk space for other users')
        print('Downloading', repo, name, flush=True)
        if not part.exists() or part.stat().st_size != entry['size']:
            subprocess.run([
                'curl.exe', '-fsSL', '--retry', '4', '--retry-delay', '10', '--connect-timeout', '25',
                '--speed-time', '90', '--speed-limit', '1024', '--limit-rate', '8M', '-C', '-',
                '-o', str(part), f'https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true',
            ], check=True)
        if part.stat().st_size != entry['size']:
            raise OSError(f'Incomplete download: {name}')
        if 'lfs' in entry:
            with part.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            if digest != entry['lfs']['sha256']:
                part.unlink()
                raise ValueError(f'Invalid checksum: {name}')
        part.replace(path)
    return folder


if __name__ == '__main__':
    print(fetch(sys.argv[1]))
