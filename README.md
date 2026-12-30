# Can Code Beat Neural Networks?

## [MNIST diffusion in 396 bytes](diffusion/README.md)

Four versions generate handwritten digits from a label and Gaussian noise without neural networks, pretrained weights, or fitted ML models. Dev reward rose from **0.87123** to **0.94675**. The final version scored **0.94613** on held-out test data. Reward measures distribution similarity, not classification accuracy.

[Samples](diffusion/samples.png) · [Results](diffusion/results.jsonl)

```bash
uv run --locked python -m diffusion.prepare
uv run --locked python eval.py diffusion diffusion/solution.py --grid /tmp/digits.png
```
