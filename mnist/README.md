# MNIST

Both full classifiers reached **99.05%** using edge features and cosine-weighted voting over 60,000 training images. The tiny classifiers use only one raw 28×28 image (`X`) and embed their weights in the source. The best entry under 154 bytes scored **94.73%**, 38 fewer correct predictions than the reference.

| Classifier | Bytes | Correct / 10,000 | Accuracy |
|---|---:|---:|---:|
| [Readable](mnist.py) | 967 | 9,905 | 99.05% |
| [Compact](mnist_min.py) | 421 | 9,905 | 99.05% |
| [Tiny](mnist147.py) | 147 | 9,473 | 94.73% |
| [Tiny](mnist151.py) | 151 | 9,465 | 94.65% |
| [Tiny](mnist153.py) | 153 | 9,453 | 94.53% |
| [Reference](mnist154.py) | 154 | 9,511 | 95.11% |

Sizes exclude the shared evaluator and data loader. No gradient descent was used. Test labels are used only for scoring.

## Reproduce

Place the four original MNIST `.gz` files in `~/data/mnist/` and run `python3 -B eval_mnist.py` from this directory. [Results](results.txt) were measured with Python 3.10.17 and NumPy 1.26.4 on a 64-bit system.
