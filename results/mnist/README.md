# Official MNIST experiment

Three independent full-training-split runs, 10 epochs each, CPU, batch 128, generator hidden width 32. This is a separate experiment rather than an exact reproduction of the original 50-epoch training. Test data is used only to evaluate the independently trained diagnostic classifier.

| Seed | Generator loss (epoch 10) | Discriminator loss (epoch 10) | Classifier test accuracy | Generated mean confidence | Predicted classes represented |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.931 | 0.598 | 0.983 | 0.830 | 10/10 |
| 43 | 0.972 | 0.585 | 0.983 | 0.829 | 10/10 |
| 44 | 1.088 | 0.532 | 0.983 | 0.820 | 10/10 |

![Training losses](losses.png)

The classifier is trained independently using MNIST labels and evaluated on all 10,000 held-out images. Its predicted digit distribution and confidence on 1,024 generated images per seed are diagnostic proxies only, not ground-truth GAN accuracy, FID, or evidence of convergence.

## Seed 42
![Fixed generated samples](seed-42/fixed-samples.png)
Predicted counts (digits 0–9): [135, 93, 94, 135, 83, 102, 52, 107, 72, 151].
[Training log](seed-42/training.json) · [Diagnostics](seed-42/diagnostics.json) · [Dependencies](seed-42/environment.txt)

## Seed 43
![Fixed generated samples](seed-43/fixed-samples.png)
Predicted counts (digits 0–9): [134, 119, 73, 133, 79, 83, 22, 112, 105, 164].
[Training log](seed-43/training.json) · [Diagnostics](seed-43/diagnostics.json) · [Dependencies](seed-43/environment.txt)

## Seed 44
![Fixed generated samples](seed-44/fixed-samples.png)
Predicted counts (digits 0–9): [197, 100, 96, 127, 30, 36, 49, 126, 83, 180].
[Training log](seed-44/training.json) · [Diagnostics](seed-44/diagnostics.json) · [Dependencies](seed-44/environment.txt)

