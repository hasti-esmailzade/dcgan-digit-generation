# DCGAN Digit Generation

[![CI](https://github.com/hasti-esmailzade/dcgan-digit-generation/actions/workflows/ci.yml/badge.svg)](https://github.com/hasti-esmailzade/dcgan-digit-generation/actions/workflows/ci.yml)

A standalone refactoring of the DCGAN coursework: a transposed-convolution generator, convolutional discriminator, BCE-with-logits objective and alternating Adam updates. This is an educational implementation, not a pretrained model.

## Run
```sh
python -m pip install -r requirements.txt
python dcgan.py --dataset digits --epochs 1
```
The default uses scikit-learn's offline handwritten digits dataset resized to 28×28, so no dataset download is needed. To use the original MNIST experiment, install torchvision and run `python dcgan.py --dataset mnist --epochs 50` (requires network or a cached dataset). Use `--device mps` or `--device cuda` when available. Outputs are saved locally, not committed. The original course starter text and cached outputs are omitted.

## Validation
A CPU run on all 1,797 offline Digits images completed one epoch (29 optimizer steps), with finite final generator/discriminator losses (0.3362/0.9786) and 16 generated samples saved. This is an execution check, not a convergence or generative-quality benchmark. The original 50-epoch MNIST experiment was not rerun.

Run unit tests: `python -m unittest -v`.

## Extended training experiment

20 epochs on the offline Digits dataset (1,797 images; 580 optimizer steps, seed 42). The final mini-batch generator/discriminator losses were 1.6831 and 0.2301. These do not measure image quality or prove convergence.

![Actual generated samples](results/samples.svg)
![Training loss](results/losses.svg)

Reproduce: `python dcgan.py --dataset digits --epochs 20 --threads 4`. [Training log](results/training-log.json). The MNIST experiment has not been independently rerun.
