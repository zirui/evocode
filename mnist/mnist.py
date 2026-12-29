import numpy as np


def features(images):
    # Pool eight edge directions on a 7 x 7 grid with triangular weights.
    centers = np.arange(1.5, 28, 4, dtype='f')[:, None]
    pool = (4 - abs(centers - np.arange(28, dtype='f'))).clip(0)
    y, x = np.gradient(images.astype('f'), axis=(1, 2))
    threshold = 0.7 * np.hypot(x, y)
    edges = []
    for a in np.arange(8) * np.pi / 4:
        strength = (x * np.cos(a) + y * np.sin(a) - threshold).clip(0)
        edges.append(pool @ strength @ pool.T)
    h = np.sqrt(np.hstack(edges)).reshape(len(images), -1)
    return h / np.linalg.norm(h, axis=1, keepdims=True).clip(1)


def predict(train, labels, test):
    X = np.vstack([features(b) for b in np.array_split(train, 60)])
    Y = np.eye(10, dtype='f')[labels]
    # Vote by cosine similarity, emphasizing the closest matches.
    return np.concatenate([((features(b) @ X.T) ** 128 @ Y).argmax(1)
                           for b in np.array_split(test, 40)])
