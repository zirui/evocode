# Language detection

[krisgale34/micro-langid](https://github.com/krisgale34/micro-langid) is the reference project for the challenge of detecting languages in under 500 bytes of Python.

Both versions use character n-grams and word counts for 17 languages, plus Unicode rules for Chinese, Japanese, and Korean. The 495-byte version missed just one more sample.

| Implementation | Bytes | Correct | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| [Readable](langid.py) | 1,545 | 2,362/2,368 | 99.75% | 99.82% |
| [Compact](langid_min.py) | 495 | 2,361/2,368 | 99.70% | 99.77% |

The evaluator excludes exact test-text matches from training and uses test labels only for scoring. [Results by split](results.txt).

## Reproduce

Use Python 3.10+ (standard library only). Place `Language_Detection.csv` and `heldout_2368.json` in `~/data/langid/`, then run:

```sh
python3 eval_langid.py
python3 eval_langid.py --mini
```
