"""DCGAN coursework architecture, refactored into a standalone training script."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Generator(nn.Module):
    def __init__(self, z_dim=64, im_chan=1, hidden_dim=64):
        super().__init__()
        self.z_dim = z_dim
        self.net = nn.Sequential(
            self.block(z_dim, hidden_dim * 4, 3, 2),
            self.block(hidden_dim * 4, hidden_dim * 2, 4, 1),
            self.block(hidden_dim * 2, hidden_dim, 3, 2),
            self.block(hidden_dim, im_chan, 4, 2, final=True),
        )

    @staticmethod
    def block(cin, cout, kernel, stride, final=False):
        conv = nn.ConvTranspose2d(cin, cout, kernel, stride)
        return nn.Sequential(conv, nn.Tanh()) if final else nn.Sequential(conv, nn.BatchNorm2d(cout), nn.ReLU())

    def forward(self, noise):
        return self.net(noise.reshape(-1, self.z_dim, 1, 1))


class ResizeGenerator(nn.Module):
    """Nearest-neighbor resize followed by stride-one convolutions.

    A 7x7 learned feature map becomes 14x14 then 28x28; this avoids
    uneven spatial overlap from strided transposed convolutions.
    """
    def __init__(self, z_dim=64, im_chan=1, hidden_dim=64):
        super().__init__()
        self.z_dim = z_dim
        c = hidden_dim * 2
        self.project = nn.Linear(z_dim, c * 7 * 7)
        self.net = nn.Sequential(
            nn.BatchNorm2d(c), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(hidden_dim, max(1, hidden_dim // 2), 3, padding=1),
            nn.BatchNorm2d(max(1, hidden_dim // 2)), nn.ReLU(),
            nn.Conv2d(max(1, hidden_dim // 2), im_chan, 3, padding=1),
            nn.Tanh(),
        )
        self.channels = c

    def forward(self, noise):
        return self.net(self.project(noise.reshape(-1, self.z_dim)).reshape(-1, self.channels, 7, 7))


def create_generator(architecture, z_dim, hidden_dim):
    if architecture == "transpose":
        return Generator(z_dim, hidden_dim=hidden_dim)
    if architecture == "resize":
        return ResizeGenerator(z_dim, hidden_dim=hidden_dim)
    raise ValueError(f"Unknown generator architecture: {architecture}")


class Discriminator(nn.Module):
    def __init__(self, im_chan=1, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            self.block(im_chan, hidden_dim),
            self.block(hidden_dim, hidden_dim * 2),
            self.block(hidden_dim * 2, 1, final=True),
        )

    @staticmethod
    def block(cin, cout, final=False):
        conv = nn.Conv2d(cin, cout, 4, 2)
        return conv if final else nn.Sequential(conv, nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True))

    def forward(self, images):
        return self.net(images).reshape(len(images), -1)


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)


def train_step(generator, discriminator, gopt, dopt, real, z_dim):
    criterion = nn.BCEWithLogitsLoss()
    fake = generator(torch.randn(len(real), z_dim, device=real.device))
    dopt.zero_grad(set_to_none=True)
    logits_real = discriminator(real)
    logits_fake = discriminator(fake.detach())
    dloss = (criterion(logits_real, torch.ones_like(logits_real)) +
             criterion(logits_fake, torch.zeros_like(logits_fake))) / 2
    dloss.backward()
    dopt.step()

    gopt.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    try:
        fake = generator(torch.randn(len(real), z_dim, device=real.device))
        logits = discriminator(fake)
        gloss = criterion(logits, torch.ones_like(logits))
        gloss.backward()
        gopt.step()
    finally:
        discriminator.requires_grad_(True)
    return float(gloss.detach()), float(dloss.detach())


def get_data(dataset, root):
    if dataset == "mnist":
        from torchvision import datasets, transforms
        return datasets.MNIST(root, download=True, transform=transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
        ))
    # Built-in offline handwritten digit dataset; distinct from MNIST.
    from sklearn.datasets import load_digits
    images = torch.as_tensor(load_digits().images, dtype=torch.float32).unsqueeze(1) / 16
    images = nn.functional.interpolate(images, size=(28, 28), mode="bilinear", align_corners=False) * 2 - 1
    return TensorDataset(images, torch.zeros(len(images), dtype=torch.long))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["digits", "mnist"], default="digits")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--z-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--architecture", choices=["transpose", "resize", "recommended"], default="transpose")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("epochs must be positive and batch size at least 2")
    if args.architecture == "recommended":
        selection = Path(__file__).with_name("recommended_architecture.json")
        args.architecture = json.loads(selection.read_text())["architecture"] if selection.is_file() else "transpose"
        print(f"Recommended architecture: {args.architecture}", flush=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    generator = create_generator(args.architecture, args.z_dim, args.hidden_dim).to(device).apply(initialize)
    discriminator = Discriminator().to(device).apply(initialize)
    gopt = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    dopt = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    data = get_data(args.dataset, args.data_dir)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    steps = 0
    history = []
    fixed_noise = torch.randn(64, args.z_dim, generator=torch.Generator().manual_seed(args.seed + 10000)).to(device)
    for epoch in range(args.epochs):
        g_sum = d_sum = n = 0
        for x, _ in loader:
            g, d = train_step(generator, discriminator, gopt, dopt, x.to(device), args.z_dim)
            if not torch.isfinite(torch.tensor([g,d])).all():
                raise RuntimeError("Non-finite training loss")
            steps += 1
            n += len(x); g_sum += g * len(x); d_sum += d * len(x)
            if args.max_steps and steps >= args.max_steps:
                break
        record = {"epoch":epoch+1,"steps":steps,"examples":n,"g_loss":g_sum/n,"d_loss":d_sum/n}
        history.append(record)
        print(json.dumps(record), flush=True)
        if args.max_steps and steps >= args.max_steps:
            break
    generator.eval()
    with torch.no_grad():
        samples = generator(torch.randn(16,args.z_dim,device=device)).cpu()
    assert samples.shape == (16,1,28,28) and samples.abs().max() <= 1
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        fixed_samples = generator(fixed_noise).cpu()
    torch.save(fixed_samples, args.output/"fixed-samples.pt")
    metadata = {"dataset": args.dataset, "dataset_size": len(data), "seed": args.seed, "epochs": len(history), "batch_size": args.batch_size, "hidden_dim": args.hidden_dim, "z_dim":args.z_dim,"device":str(device), "torch":torch.__version__, "architecture":args.architecture, "generator_parameters":sum(x.numel() for x in generator.parameters()), "history":history}
    (args.output/"training.json").write_text(json.dumps(metadata, indent=2)+"\n")
    torch.save({"generator": generator.state_dict(), "z_dim":args.z_dim,"hidden_dim":args.hidden_dim, "architecture":args.architecture}, args.output/"generator.pt")
    from PIL import Image
    tile = ((samples[:,0]+1)*127.5).to(torch.uint8).numpy().reshape(4,4,28,28).transpose(0,2,1,3).reshape(112,112)
    Image.fromarray(tile).save(args.output/"samples.png")
    fixed_tile = ((fixed_samples[:,0]+1)*127.5).clamp(0,255).to(torch.uint8).numpy().reshape(8,8,28,28).transpose(0,2,1,3).reshape(224,224)
    Image.fromarray(fixed_tile).save(args.output/"fixed-samples.png")
    print(f"PASS: {len(data)} {args.dataset} images available; {steps} optimizer steps; saved 16 samples")


if __name__ == "__main__":
    main()
