import argparse
import csv
import subprocess
import tempfile

from data_utils import ROOT

REV = '399c40902f9535fe8506730e3f0efdbcb32bf3bb'
parser = argparse.ArgumentParser()
parser.add_argument('repo', nargs='?', default='https://github.com/ziangit/5kb-robot')
args = parser.parse_args()
root = (ROOT / 'solve_jepa').resolve()
root.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(['git', 'clone', '-q', '--no-checkout', args.repo, tmp], check=True)
    subprocess.run(['git', '-C', tmp, '--work-tree', root, 'restore', '--source', REV, '--',
                    'assets', 'scene.py', 'targets/eye.py', 'targets/letters.py',
                    'targets/results/draw/seeds.csv'], check=True)

# Keep the camera and scorer independent of the reference policy.
eye = root / 'targets/eye.py'
eye.write_text(eye.read_text().replace('from brain import *',
    'from math import atan, cos, degrees, pi; from numpy import array as A'))
letters = root / 'targets/letters.py'
letters.write_text(letters.read_text().replace('import brain as vision', '')
                   .replace('mode,frames=None', 'mode,ctrl,frames=None')
                   .replace('    ctrl=vision.Policy()\n', '')
                   .replace('        for sub,cmd in enumerate(controls):', '''        controls = np.asarray(controls, dtype=float)
        if controls.shape != (5, 16) or not np.isfinite(controls).all():
            raise ValueError('Expected finite (5, 16) controls')
        for sub,cmd in enumerate(controls):'''))

with (root / 'targets/results/draw/seeds.csv').open() as f:
    rows = list(csv.DictReader(f))
for split in ('dev', 'test'):
    with (root / f'{split}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['mode', 'seed'])
        for mode in ('plain', 'push', 'late'):
            seeds = range(240000, 241000) if split == 'dev' else [r['seed'] for r in rows if r['task'] == mode]
            writer.writerows((mode, seed) for seed in seeds)
print(root)
