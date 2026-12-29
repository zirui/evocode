import gzip
from pathlib import Path

import numpy as np
import mnist
import mnist_min


def load(split):
    root = Path.home() / 'data/mnist'
    with gzip.open(root / f'{split}-images-idx3-ubyte.gz') as f:
        images = np.frombuffer(f.read(), 'u1', offset=16).reshape(-1, 28, 28)
    with gzip.open(root / f'{split}-labels-idx1-ubyte.gz') as f:
        return images, np.frombuffer(f.read(), 'u1', offset=8)


def report(path, predictions):
    correct = np.count_nonzero(predictions == truth)
    print(f'{path.name}: {path.stat().st_size} bytes, {correct}/{len(truth)} ({correct/len(truth):.2%})')


train, labels = load('train')
test, truth = load('t10k')
for model in (mnist, mnist_min):
    report(Path(model.__file__), model.predict(train, labels, test))

for path in sorted(Path(__file__).parent.glob('mnist[0-9]*.py')):
    code = compile(path.read_bytes(), str(path), 'exec')
    predictions = []
    for image in test:
        env = {'X': image}
        exec(code, env)
        predictions.append(env['p'])
    report(path, np.array(predictions))
