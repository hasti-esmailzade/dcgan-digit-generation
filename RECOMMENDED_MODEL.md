# Final recommended project configuration

**resize**

| Diagnostic (three-seed mean) | Transpose | Resize |
|---|---:|---:|
| Generated max-softmax confidence | 0.8262 | 0.8312 |
| Total variation from uniform (lower is better) | 0.1600 | 0.1372 |
| All ten predicted classes in every seed | True | True |

Choose resize only if all ten categories appear in each seed, mean confidence is at least baseline and mean TV from uniform is at most baseline, with one strict improvement. Otherwise retain transpose. Proxy diagnostics only.

Both implementations and all results remain available for reproducibility. This is a conservative portfolio recommendation, not proof of visual superiority or statistically significant improvement.

[Original MNIST experiment](results/mnist/README.md) · [Architecture comparison](results/mnist-resize/README.md)

```sh
python dcgan.py --dataset mnist --architecture recommended --epochs 10 --batch-size 128 --hidden-dim 32 --seed 42 --threads 2
```
