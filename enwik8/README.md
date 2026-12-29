# enwik8 next-byte prediction

Both implementations learn byte counts from the first 90 million bytes and update online using only the observed prefix. Neither uses neural networks or pretrained models.

| Implementation | Source bytes | Dev bits per byte ↓ (5 million bytes) |
| --- | ---: | ---: |
| [Original](solution.py) | 3,282 | 1.5370 |
| [Compact](solution_497.py) | 497 | 1.5962 |

The compact version uses pure Python and gives extra weight to recent continuations. The test set was not evaluated.
