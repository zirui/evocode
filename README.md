# Can Code Beat Neural Networks?

EvoCode tests how far small, LLM-written programs can go without neural networks or pretrained weights. Iterate on dev feedback, then evaluate the frozen program on test.

Install [uv](https://docs.astral.sh/uv/), Git and curl. Run `uv sync --locked` from the repository root. Data defaults to `~/data/evocode/` (override with `EVOCODE_DATA`).

## [Solve JEPA in 2,867 bytes](solve_jepa/README.md)

Two robot arms arrange four letters from two RGB frames in MuJoCo. The final policy passed **2,999/3,000** test episodes. [Results](solve_jepa/results.jsonl)

```sh
uv run --locked python -m solve_jepa.prepare
uv run solve_jepa/eval.py solve_jepa/solution.py --limit 1
```

## [MNIST diffusion in 396 bytes](diffusion/README.md)

A label and Gaussian noise generate a handwritten digit without neural networks or pretrained weights. Across four versions, dev reward rose from **0.87123** to **0.94675**. The final model scored **0.94613** on test. Reward measures distribution similarity, not accuracy.

[Samples](diffusion/samples.png) · [Results](diffusion/results.jsonl)

Run from the repository root with [uv](https://docs.astral.sh/uv/) and curl:

```bash
uv run --locked python -m diffusion.prepare
uv run --locked python eval.py diffusion diffusion/solution.py --grid /tmp/digits.png
```
