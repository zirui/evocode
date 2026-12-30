import json
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist


def evaluate(args, directory):
    start = perf_counter()
    source = args.solution.read_bytes()
    if len(source) >= 400:
        raise ValueError(f'{len(source)} bytes; maximum is 399')
    code = compile(source.decode('utf8'), str(args.solution), 'exec')
    rng = np.random.default_rng(101 if args.split == 'dev' else 202)
    n = 100
    samples = np.empty((10, n, 28, 28))
    for c, batch in enumerate(samples):
        for i in range(n):
            env = {'c': c, 'X': rng.normal(0, 8, 21)}
            exec(code, env)
            x = np.asarray(env['X'])
            if x.shape != (28, 28) or x.dtype.kind not in 'fiu' or not ((0 <= x) & (x <= 1)).all():
                raise ValueError(f'digit {c}, sample {i}: expected real 28x28 X in [0,1]')
            batch[i] = x

    if args.grid:
        grid = samples[:, :10].transpose(0, 2, 1, 3).reshape(280, 280)
        Image.fromarray((grid * 255).astype('u1')).save(args.grid, 'PNG')

    reference = np.load(directory / f'{args.split}.npy') / 255
    losses = []
    for fake, real in zip(samples, reference, strict=True):
        pooled = np.vstack((fake, real)).reshape(-1, 14, 2, 14, 2).mean((2, 4))
        points = pooled.reshape(len(pooled), -1)
        d = cdist(points, points, 'sqeuclidean')
        k = (np.exp(-d / 12) + np.exp(-d / 35)) / 2
        losses.append(k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean())
    reward = 1 - np.mean(losses) / 2
    print(json.dumps(dict(task=args.task, split=args.split, solution=str(args.solution),
                          metric='reward', score=reward, reward=reward, mmd2_by_digit=losses,
                          n=10 * n, source_bytes=len(source), train_s=0,
                          eval_s=round(perf_counter() - start, 3))))
