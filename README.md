# DCGAN Digit Generation

[![CI](https://github.com/hasti-esmailzade/dcgan-digit-generation/actions/workflows/ci.yml/badge.svg)](https://github.com/hasti-esmailzade/dcgan-digit-generation/actions/workflows/ci.yml)

A standalone refactoring of the DCGAN coursework featuring two generator architectures (transposed convolution and resize-convolution), a convolutional discriminator, BCE-with-logits objective and alternating Adam updates. This is an educational experiment.

## Run
```sh
python -m pip install -r requirements.txt
python dcgan.py --dataset digits --epochs 1
```
The default uses scikit-learn's offline handwritten digits dataset resized to 28×28, so no dataset download is needed. To use the original MNIST experiment, install torchvision and run `python dcgan.py --dataset mnist --epochs 50` (requires network or a cached dataset). Use `--device mps` or `--device cuda` when available. Outputs are saved locally, not committed. The original course starter text and cached outputs are omitted.

## Validation
A CPU run on all 1,797 offline Digits images completed one epoch (29 optimizer steps), with finite final generator/discriminator losses (0.3362/0.9786) and 16 generated samples saved. This is an execution check, not a convergence or generative-quality benchmark. The original 50-epoch configuration was not rerun; a separate completed 10-epoch MNIST experiment is documented below.

Run unit tests: `python -m unittest -v`.

## Extended training experiment

20 epochs on the offline Digits dataset (1,797 images; 580 optimizer steps, seed 42). The final mini-batch generator/discriminator losses were 1.6831 and 0.2301. These do not measure image quality or prove convergence.

![Actual generated samples](results/samples.svg)
![Training loss](results/losses.svg)

Reproduce: `python dcgan.py --dataset digits --epochs 20 --threads 4`. [Training log](results/training-log.json). A separate completed 10-epoch MNIST experiment is documented below.

## Official MNIST experiment

[Workflow status](https://github.com/hasti-esmailzade/dcgan-digit-generation/actions/workflows/official-mnist.yml): three independent seeds (42–44), all 60,000 training images, 10 epochs each, batch size 128, generator hidden width 32. This is a separate computationally bounded experiment, not the original 50-epoch configuration. A classifier trained independently on the training split is evaluated on the full 10,000-image test split; its generated-image predictions are diagnostics, not GAN accuracy. All three runs completed successfully; see the [published MNIST report](results/mnist/README.md).

Reproduce one run (install compatible CPU versions of torch and torchvision):

```sh
python dcgan.py --dataset mnist --epochs 10 --batch-size 128 --hidden-dim 32 --seed 42 --threads 2
python evaluate_mnist.py outputs
```

### Review of the completed MNIST baseline and follow-up

The official baseline completed all three seeds (4,690 optimizer steps each, 600,000 image presentations per seed). The diagnostic classifier achieved 98.27% accuracy on real MNIST test images. Among the 3,072 generated samples used for diagnostics, the mean maximum classifier confidence across seeds was 82.62%; 51.20% reached 0.9 confidence. These are **not** GAN accuracy. All ten predicted digit categories appeared in every seed, but class frequencies were uneven (total variation from uniform 0.116, 0.149 and 0.215). Visual review found some rough or ambiguous digits and noisy texture. There was no numerical training failure or evidence of total class collapse, but image fidelity and class balance leave room for improvement.

A separate [resize-convolution experiment](https://github.com/hasti-esmailzade/dcgan-digit-generation/actions/workflows/mnist-resize.yml) evaluates an alternative generator, retaining the original architecture and results for comparison. It replaces transposed-convolution upsampling with nearest-neighbor resize and stride-one convolution. Same training budget, data, and seed IDs; no assertion of improvement until the actual runs succeed. Comparison tables, distribution charts and paired sample grids will be published in `results/mnist-resize/` only upon successful completion. Trained checkpoints will be available from the corresponding workflow artifacts.

```sh
python dcgan.py --dataset mnist --architecture resize --epochs 10 --batch-size 128 --hidden-dim 32 --seed 42 --threads 2
python evaluate_mnist.py outputs
```

## Recommended architecture

The default historical configuration remains available for exact reproduction. Use the selected architecture via:

```sh
python dcgan.py --dataset mnist --architecture recommended --epochs 10 --batch-size 128 --hidden-dim 32 --seed 42 --threads 2
```

Until the follow-up comparison and selection complete, this command uses the validated transposed-convolution baseline. The final [selection report](RECOMMENDED_MODEL.md) is generated only after all three comparison runs succeed. The resize version replaces the baseline recommendation only when it covers all ten predicted classes in every seed and improves either mean confidence or class balance without worsening the other. These metrics are proxies; both historical implementations and experiment results remain available.
