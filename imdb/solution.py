import json

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def train(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    y = np.array([2 * r['label'] - 1 for r in rows])
    words = CountVectorizer(
        binary=True, ngram_range=(1, 3), min_df=2, token_pattern=r"[\w']+|[!?]"
    )
    X = words.fit_transform(r['text'] for r in rows)

    # Favor distinctive phrases, discount ubiquitous ones.
    pos, neg = X.T @ (y > 0), X.T @ (y < 0)
    contrast = abs(np.log((pos + 1) / (neg + 1)))
    credit = contrast ** 1.5 / (100 + pos + neg)

    # One pass: spend fewer votes on reviews already backed by earlier ones.
    votes = np.zeros_like(credit)
    power = y / np.sqrt(np.maximum(X @ credit, 1e-12))
    for p, ids in zip(power, np.split(X.indices, X.indptr[1:-1])):
        support = max(0, p * votes[ids].sum())
        votes[ids] += p * credit[ids] / (1 + (4 * support) ** 2)

    def predict(text):
        tokens = text.split()
        parts = [text, ' '.join(tokens[:15]), ' '.join(tokens[-15:])]
        full, opening, closing = words.transform(parts) @ votes
        return int(full + 0.25 * (opening + closing) > 0)

    return predict
