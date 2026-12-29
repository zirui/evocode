import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np

model = mj.MjModel.from_xml_path('revo3_ball_scene.xml')
dt = model.opt.timestep
policy = Path('controller.py')


def evaluate(code, seconds=3, offset=(0, 0, 0), view=False):
    assert len(code.encode()) < 103 and model.nu == 21
    step = compile(code, 'controller.py', 'exec')
    d = mj.MjData(model)
    d.qpos[-7:-4] += offset
    origin = model.qpos0[-7:-4]
    ball = d.body('ball')
    geom = model.geom('ball_geom').id
    scope = {'d': d}
    if view:
        import mujoco.viewer as viewer
        import time
        window = viewer.launch_passive(model, d)
        window.cam.lookat[:] = origin
        window.cam.distance = .36
        start = time.monotonic()
    air = 0
    turns = 0.
    peak = 0.
    for i in range(round(seconds / dt)):
        exec(step, scope)
        mj.mj_step(model, d)
        peak = max(peak, float(np.linalg.norm(ball.xpos - origin)))
        if peak >= .07 or not np.isfinite(ball.xpos).all() or d.time <= i * dt:
            if view:
                window.close()
            return dict(score=-10, dropped=True)
        air += int(geom not in d.contact.geom)
        # World-frame angular velocity, not the magnitude of back-and-forth motion.
        if i >= round(.4 / dt):
            turns += float(ball.cvel[2]) * dt / (2 * np.pi)
        if view and i % 8 == 0:
            if not window.is_running():
                break
            window.sync()
            time.sleep(max(0, start + d.time - time.monotonic()))
    if view:
        window.close()
    return dict(score=turns - air*dt, turns=turns, air_frames=air, peak_mm=1000*peak)


def search(rounds):
    rng = random.Random(42)
    alphabet = [i for i in range(33, 127) if i not in (39, 92)]
    best = -float('inf')
    with Pool(6) as pool, open('history.jsonl', 'w') as log:
        for generation in range(rounds):
            candidates = []
            for _ in range(24):
                if generation == 0:
                    x = bytearray(rng.choices(alphabet, k=21))
                    for j in (0, 9, 13, 17):
                        x[j] = rng.randint(33, 38)
                else:
                    x = parent.copy()
                    for j in rng.sample(range(21), rng.randint(1, 4)):
                        x[j] = rng.choice(alphabet)
                candidates.append(bytes(x))
            codes = [f'from numpy import*\nx=array([*{b!r}])\nd.ctrl=x/80-.4+.3*sin(x+16*d.time)\n' for b in candidates]
            for x, code, result in zip(candidates, codes, pool.map(evaluate, codes)):
                print(json.dumps(dict(generation=generation, code=code, **result)), file=log)
                if result['score'] > best:
                    best = result['score']
                    parent = bytearray(x)
                    policy.write_text(code)
                    print(generation, x, result, flush=True)
            log.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['search', 'test', 'view'])
    parser.add_argument('--rounds', type=int, default=30)
    args = parser.parse_args()
    if args.mode == 'search':
        search(args.rounds)
    elif args.mode == 'view':
        evaluate(policy.read_text(), 20, view=True)
    else:
        print('Static:', evaluate('d.ctrl=.5', 20))
        print('Low amplitude:', evaluate(Path('low_amplitude.py').read_text(), 20))
        code = policy.read_text()
        nominal = evaluate(code, 20)
        print(policy.stat().st_size, 'bytes, nominal:', nominal, flush=True)
        offsets = np.random.default_rng(7).uniform(-.003, .003, (10, 3))
        with Pool(5) as pool:
            trials = pool.starmap(evaluate, [(code, 20, p) for p in offsets])
        for offset, result in zip(offsets, trials):
            print('offset (mm):', offset * 1000, result)
        if any(result.get('turns', 0) < 1 for result in [nominal, *trials]):
            raise SystemExit('Failed: dropped ball or less than one net turn')
