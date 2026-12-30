# Solve JEPA

Two MuJoCo arms have 7.4 seconds to arrange the letters **J E P A** using only RGB. Each policy is a single Python file under 5,000 bytes, with no neural networks or pretrained weights.

## Results

| Policy | Bytes | Split | Plain | Early push | Late push | Success |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [v1](v1.py) | 2,673 | dev | 1,000 | 999 | 999 | 2,998/3,000 |
| [Final](solution.py) | 2,867 | dev | 1,000 | 999 | 999 | 2,998/3,000 |
| Final | 2,867 | test | 1,000 | 999 | 1,000 | **2,999/3,000 (99.97%)** |

Both versions estimate poses from the tabletop edges and colored letters, then use analytic inverse kinematics. The final version delays the second RGB frame from step 201 to 207 and reuses the image transform. Dev success was unchanged. Both rely on known push windows.

The only test failure was an infeasible push (seed `139884901990091`), counted without resampling as in [5 KB Robot](https://github.com/ziangit/5kb-robot/tree/399c40902f9535fe8506730e3f0efdbcb32bf3bb), the source of the benchmark and reference for grasp geometry and kinematics. [Raw results](results.jsonl)

## Reproduce from the repository root

```sh
uv run --locked python -m solve_jepa.prepare  # optionally append a local 5kb-robot checkout
uv run solve_jepa/eval.py solve_jepa/solution.py --limit 1  # one episode per condition
solve_jepa/check.sh > /tmp/jepa.jsonl  # both dev runs and final test
```

On headless Linux, prefix evaluation commands with `xvfb-run -a`. The evaluator runs submitted code without a sandbox.
