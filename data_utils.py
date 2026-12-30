import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get('EVOCODE_DATA', '~/data/evocode')).expanduser()


def download(directory, url, sha256):
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / url.split('/')[-1]
    partial = archive.with_suffix('.part')
    source = archive if archive.exists() else partial
    if source == partial:
        subprocess.run(['curl', '-fL', '--retry', '3', '-C', '-', '-o', partial, url], check=True)
    with source.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != sha256:
        raise ValueError(f'Checksum mismatch: {source}. Remove it and retry.')
    if source == partial:
        partial.rename(archive)
    return archive
