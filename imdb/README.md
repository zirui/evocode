# IMDb sentiment classification

Both implementations learn phrase votes from 22,500 labeled reviews without neural networks, pretrained models, or off-the-shelf classifiers.

| Implementation | Bytes | Dev accuracy (2,500 reviews) |
| --- | ---: | ---: |
| [Original](solution.py) | 1,214 | 92.84% |
| [Compact](solution_496.py) | 496 | 93.00% |

The compact version gives extra weight to the first and last 150 characters. The official test set was not evaluated.
