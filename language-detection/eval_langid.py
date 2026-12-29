import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

data = Path.home() / 'data/langid'


def report(name, pairs):
    actual = Counter(y for y, p in pairs)
    predicted = Counter(p for y, p in pairs)
    hits = Counter(y for y, p in pairs if y == p)
    accuracy = sum(hits.values()) / len(pairs)
    f1 = mean(2 * hits[y] / (actual[y] + predicted[y]) for y in actual.keys() | predicted.keys())
    print(f'{name}: {sum(hits.values())}/{len(pairs)}, Accuracy={accuracy:.2%}, Macro-F1={f1:.2%}')


groups = json.loads((data / 'heldout_2368.json').read_text(encoding='utf-8'))
heldout = {text for rows in groups.values() for _, text in rows}
exclude = set() if '--full' in sys.argv else heldout
if '--mini' in sys.argv:
    from langid_min import detect, train
    with (data / 'Language_Detection.csv').open(encoding='utf-8', newline='') as f:
        rows = csv.reader(f)
        next(rows)
        model = train((s, label) for s, label in rows if s not in exclude)
    names = dict(zip('ar da nl en fr de el hi it kn ml pt ru es sv ta tr'.split(), sorted(model), strict=True))
    names.update(ko='Korean', ja='Japanese', zh='Chinese')
else:
    from langid import detect, train
    model = train(exclude=exclude)
    names = {}
results = []
for name, rows in groups.items():
    pairs = [(names.get(y, y), detect(text, model)) for y, text in rows]
    report(name, pairs)
    results.extend(pairs)
report('total', results)
