# MNIST generator architecture comparison

The original 10-epoch unconditional DCGAN produced recognizable digits but also rough texture and uneven predicted class frequencies. This experiment replaces strided transposed convolutions with nearest-neighbor upsampling and stride-one convolutions to avoid their uneven spatial overlap. Both variants use the full MNIST training split, 10 epochs, batch size 128, hidden width 32 and the same three seed IDs. The architectures consume different random draws at initialization; minibatch orders need not be identical. The architecture and parameter count differ, and the comparison is exploratory.

| Seed | Variant | Classifier test acc. | Mean generated confidence | Confidence ≥0.9 | Predicted classes | Normalized entropy | TV to uniform |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | Transpose | 0.983 | 0.830 | 0.510 | 10/10 | 0.982 | 0.116 |
| 42 | Resize | 0.983 | 0.827 | 0.508 | 10/10 | 0.974 | 0.138 |
| 43 | Transpose | 0.983 | 0.829 | 0.536 | 10/10 | 0.965 | 0.149 |
| 43 | Resize | 0.983 | 0.836 | 0.522 | 10/10 | 0.977 | 0.153 |
| 44 | Transpose | 0.983 | 0.820 | 0.490 | 10/10 | 0.938 | 0.215 |
| 44 | Resize | 0.983 | 0.832 | 0.516 | 10/10 | 0.981 | 0.121 |

| Metric (mean ± sample SD) | Transpose | Resize |
|---|---:|---:|
| Generated confidence | 0.826 ± 0.006 | 0.831 ± 0.004 |
| Fraction confidence ≥0.9 | 0.512 ± 0.023 | 0.515 ± 0.007 |
| Normalized predicted-class entropy | 0.962 ± 0.022 | 0.977 ± 0.003 |
| Total variation from uniform | 0.160 ± 0.051 | 0.137 ± 0.016 |

Mean confidence change: +0.005; mean TV change: -0.023 (lower TV indicates greater predicted-class balance). These descriptive changes are not significance tests or proof of visual superiority.

The classifier is independently trained and evaluated on real MNIST test data. Predicted classes, entropy and confidence on generated images are proxy diagnostics, not generator accuracy or proof of fidelity. Uniform class frequency is a descriptive reference, not the exact MNIST distribution.

![Predicted class frequencies](class-distribution.png)

![Actual generated samples](sample-comparison.png)

Original experiment: [baseline report](../mnist/README.md). New training logs, samples, diagnostics and package versions are in the seed directories. Trained resize checkpoints are available as workflow artifacts (subject to artifact retention).
