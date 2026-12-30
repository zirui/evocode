import gzip
from pathlib import Path

import numpy as np

from data_utils import ROOT, download

out = ROOT / 'diffusion'
out.mkdir(parents=True, exist_ok=True)
base = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
cache = Path.home() / 'data/mnist'
rng = np.random.default_rng(42)
for prefix, split, images_sha, labels_sha in [
    ('train', 'dev', '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
     '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'),
    ('t10k', 'test', '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
     'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'),
]:
    arrays = []
    for kind, offset, digest in [('images-idx3', 16, images_sha), ('labels-idx1', 8, labels_sha)]:
        name = f'{prefix}-{kind}-ubyte.gz'
        path = download(cache if (cache / name).exists() else out, base + name, digest)
        with gzip.open(path) as f:
            arrays.append(np.frombuffer(f.read(), 'u1', offset=offset))
    pixels, labels = arrays
    images = pixels.reshape(-1, 28, 28)
    ids = np.stack([rng.choice(np.flatnonzero(labels == c), 500, replace=False) for c in range(10)])
    np.save(out / f'{split}.npy', images[ids])
    if split == 'dev':
        keep = np.ones(len(labels), bool)
        keep[ids] = False
        np.savez(out / 'train.npz', images=images[keep], labels=labels[keep])
