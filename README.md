# Can Code Beat Neural Networks?

## [MNIST diffusion in 396 bytes](diffusion/README.md)

A label and Gaussian noise generate a handwritten digit without neural networks or pretrained weights. Across four versions, dev reward rose from **0.87123** to **0.94675**. The final model scored **0.94613** on test. Reward measures distribution similarity, not accuracy.

[Samples](diffusion/samples.png) · [Results](diffusion/results.jsonl)

Run from the repository root with [uv](https://docs.astral.sh/uv/) and curl:

```bash
uv run --locked python -m diffusion.prepare
uv run --locked python eval.py diffusion diffusion/solution.py --grid /tmp/digits.png
```
