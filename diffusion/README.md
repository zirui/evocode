# MNIST diffusion in 396 bytes

Six reverse diffusion steps deform a hand-drawn spline into a 28×28 digit. Each version fits in 396 bytes, including imports and control points.

| Version | Change | Dev reward | Test reward |
| --- | --- | ---: | ---: |
| [V1](v1.py) | Hand-drawn control points | 0.87123 | — |
| [V2](v2.py) | Thinner, centered strokes | 0.93569 | — |
| [V3](v3.py) | Revised shapes, less jitter | 0.93055 | — |
| [V4](solution.py) | Restored V2’s digit 6, increased jitter | **0.94675** | **0.94613** |

![V4 test samples, one digit per row](samples.png)

## Run from the repository root

```bash
uv run --locked python -m diffusion.prepare
uv run --locked python eval.py diffusion diffusion/solution.py --grid /tmp/digits.png
uv run --locked python diffusion/check.py  # replay saved scores and test invalid inputs
```

## Rules and scoring

- Submit a standalone Python file under 400 UTF-8 bytes. Given digit `c` and 21 Gaussian samples `X` (mean 0, standard deviation 8), replace `X` with a 28×28 grayscale array in [0, 1].
- Use multistep reverse diffusion and NumPy/SciPy only. No neural networks, fitted ML models, pretrained weights, external data, extra randomness, or shared state. Review candidates before running; the evaluator is not a sandbox.
- Each run compares 100 generated and 500 real images per digit. Dev uses MNIST training images; test uses the official test set. Reserve `--split test` for the final version.
- Reward is `1 − mean(class MMD²) / 2`, not accuracy. Higher is better. Images are average-pooled to 14×14. The kernel averages `exp(-d/12)` and `exp(-d/35)` for squared Euclidean distance `d`, including diagonal pairs. [Per-digit results](results.jsonl).
