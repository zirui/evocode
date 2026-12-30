import argparse
import json
import math
import runpy
from pathlib import Path
from time import perf_counter

from PIL import Image

from data_utils import ROOT

parser = argparse.ArgumentParser()
parser.add_argument('task', choices=['imdb', 'enwik8', 'clevr', 'clevr-mini', 'diffusion'])
parser.add_argument('solution', type=Path)
parser.add_argument('--split', choices=['dev', 'test'], default='dev')
parser.add_argument('--grid', type=Path, help='save diffusion samples as a PNG')
args = parser.parse_args()
if args.grid and args.task != 'diffusion':
    parser.error('--grid requires diffusion')
if args.task == 'clevr-mini' and args.split == 'test':
    parser.error('clevr-mini only supports dev')

directory = ROOT / {'clevr': 'clevr/full', 'clevr-mini': 'clevr/mini'}.get(args.task, args.task)
if args.task == 'diffusion':
    from diffusion.evaluate import evaluate
    if not (directory / f'{args.split}.npy').is_file():
        parser.error('Run python -m diffusion.prepare first')
    evaluate(args, directory)
    raise SystemExit

suffix = 'bin' if args.task == 'enwik8' else 'jsonl'
data = directory / f'{args.split}.{suffix}'
if not data.is_file():
    parser.error(f'Missing {data}; rerun the dataset preparation script')

start = perf_counter()
train = runpy.run_path(str(args.solution))['train']
predict = train(directory / f'train.{suffix}')
ready = perf_counter()

if args.task == 'enwik8':
    metric = 'bpb'
    raw = data.read_bytes()
    n = len(raw)
    bits = 0.0
    previous = None
    for byte in raw:
        weights = tuple(map(float, predict(previous)))
        total = math.fsum(weights)
        if len(weights) != 256 or not math.isfinite(total) or total <= 0 or min(weights) < 0:
            raise ValueError('Expected 256 finite nonnegative weights with positive sum')
        if not weights[byte]:
            raise ValueError('Zero probability for observed byte (infinite BPB)')
        bits += math.log2(total) - math.log2(weights[byte])
        previous = byte
    score = bits / n
else:
    metric = 'accuracy'
    correct = n = 0
    with data.open() as rows:
        for line in rows:
            row = json.loads(line)
            if args.task == 'imdb':
                hit = predict(row['text']) == row['label']
            else:
                with Image.open(directory / row['image']) as image:
                    hit = predict(image.convert('RGB'), row['question']) == row['answer']
            correct += int(hit)
            n += 1
    score = correct / n

print(json.dumps(dict(task=args.task, split=args.split, solution=str(args.solution),
                      metric=metric, score=score, n=n, source_bytes=args.solution.stat().st_size,
                      train_s=round(ready - start, 3), eval_s=round(perf_counter() - ready, 3))))
