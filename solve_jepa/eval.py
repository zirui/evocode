# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.6.0"]
# ///
import argparse
import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_utils import ROOT

parser = argparse.ArgumentParser()
parser.add_argument('solution', type=Path)
parser.add_argument('--split', choices=['dev', 'test'], default='dev')
parser.add_argument('--limit', type=int, default=1000, help='episodes per mode')
args = parser.parse_args()
if not 1 <= args.limit <= 1000:
    parser.error('--limit must be between 1 and 1000')

size = args.solution.stat().st_size
if size >= 5000:
    parser.error(f'solution must be < 5000 bytes, got {size}')

root = ROOT / 'solve_jepa'
sys.path[:0] = [str(root), str(root / 'targets')]
import eye, letters, scene

Policy = runpy.run_path(str(args.solution))['Policy']
# Same fixed reset pose for both arms, independent of the submitted policy.
initial = [1.555056565796904, -0.5483589961409749, 0.9602420644019425, 0,
           1.158913258533929, 0.01573976099799257, -0.037, -0.037] * 2
model = scene.make()
cam = eye.Camera(model)
passed = dict.fromkeys(('plain', 'push', 'late'), 0)
metrics = dict.fromkeys(('xy_mm', 'height_err_mm', 'rotation_deg', 'min_peak_mm', 'contacts', 'clips'), 0.)
try:
    with (root / f'{args.split}.csv').open() as f:
        rows = list(csv.DictReader(f))
    for mode in passed:
        seeds = [int(r['seed']) for r in rows if r['mode'] == mode][:args.limit]
        if len(seeds) != args.limit:
            raise ValueError(f'Incomplete split: {mode}')
        for seed in seeds:
            policy = Policy()
            policy.previous = np.array(initial)
            try:
                row = letters.run(model, cam, seed, mode, policy)
            except RuntimeError as exc:
                # Upstream counts infeasible pushes as failures without resampling.
                if str(exc) != f'No safe push for seed {seed}':
                    raise
                print(exc, file=sys.stderr)
                continue
            result = dict(zip(letters.HEADER, row))
            passed[mode] += result['ok']
            for key in metrics:
                metrics[key] += result[key]
finally:
    cam.r.close()

n = 3 * args.limit
reward = sum(passed.values()) / n
report = dict(task='solve_jepa', solution=args.solution.name, split=args.split, n=n, bytes=size,
              reward=reward, success_rate=reward, passed=passed)
if args.split == 'dev':
    report['mean'] = {k: round(v / n, 3) for k, v in metrics.items()}
print(json.dumps(report))
