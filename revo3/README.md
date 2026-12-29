# Revo3 in-hand sphere rotation

A **91-byte** NumPy controller rotates a sphere in a 21-DoF BrainCo Revo3 hand in MuJoCo. Each joint uses one byte for both its resting angle and oscillation phase.

![Revo3 rotating a sphere in MuJoCo with the 91-byte controller](demo.gif)

| Controller | Net turns in 20 s | No-contact steps / 10,000 |
|---|---:|---:|
| Static (`d.ctrl=.5`) | −0.001 | 26 |
| [Low amplitude](low_amplitude.py) (0.22) | 3.61 | 26 |
| [Final](controller.py) (0.30) | **11.62** | 42 |

The final controller passed **10/10** trials with initial offsets of ±3 mm per axis (10.30–12.28 turns). Passing requires at least one net turn and ball displacement below 70 mm. Turns integrate signed world-Z angular velocity after the first 0.4 s. Contact counts include startup.

```sh
uv sync --locked
uv run lab.py test                 # reproduce results.txt
uv run mjpython lab.py view        # macOS; use python on Linux
uv run lab.py search               # overwrites controller.py and history.jsonl
```

[Search history](history.jsonl): 30 generations × 24 candidates, scored over 3 s by net turns minus seconds without contact. [Test results](results.txt) are from simulation only.

Scene and meshes: `revo3-heuristic-learning` (02a6f68) via [BrainCoTech/RevoSysID](https://github.com/BrainCoTech/RevoSysID). See [LICENSE](LICENSE).
