"""Run a reviewed, trusted candidate. This is not a sandbox."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from data import sequences


def evaluate(path, split='dev'):
    source = path.read_bytes()
    if len(source) >= 500:
        raise ValueError('candidate must be <500 bytes')
    scope = {}
    exec(compile(source, str(path), 'exec'), scope)
    predict = scope['predict']
    model = mj.MjModel.from_xml_path(str(Path(__file__).with_name('hand.xml')))
    sim = mj.MjData(model)
    lo, hi = model.jnt_range.T
    # Each digit has five reference sites; omit the auxiliary second site.
    sites = np.arange(1, 26).reshape(5, 5)[:, [0, 2, 3, 4]]
    errors = {}
    start = perf_counter()
    frames = 0
    for name, points in sequences(split):
        prev = np.zeros(22)
        robot = np.empty((len(points), 5, 4, 3))
        for i, p in enumerate(points):
            q = np.asarray(predict(p.copy(), prev.copy()), dtype=float)
            if q.shape != (22,) or not np.isfinite(q).all():
                raise ValueError(f'{name} frame {i}: expected 22 finite angles')
            prev = np.clip(q, lo, hi)
            sim.qpos[:] = prev
            mj.mj_forward(model, sim)
            robot[i] = sim.site_xpos[sites] * 1000
        delta = robot - points[:, 1:].reshape(robot.shape)
        tips = delta[:, :, -1]
        terms = [tips, delta[:, :, :-1], tips[:, 1:] - tips[:, :1], np.diff(tips, axis=0)]
        errors.setdefault(name, []).append([np.linalg.norm(x, axis=-1).mean() for x in terms])
        frames += len(points)
    means = {k: np.mean(v, axis=0) for k, v in errors.items()}
    metrics = np.mean(list(means.values()), axis=0)
    weights = [.5, .2, .3, 1.]
    return dict(split=split, bytes=len(source), frames=frames, seconds=round(perf_counter()-start, 3),
                reward=round(float(100 / (1 + metrics @ weights / 20)), 4),
                **dict(zip(('tip_mm', 'joint_mm', 'opposition_mm', 'motion_mm_per_frame'), metrics.round(4))),
                loss_by_gesture={k: round(float(v @ weights), 4) for k, v in means.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=Path, nargs='?', default=Path(__file__).with_name('solution.py'))
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.candidate, args.split), allow_nan=False))
