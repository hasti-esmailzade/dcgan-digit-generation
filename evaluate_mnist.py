"""Independent classifier diagnostic of generated digits; not a GAN accuracy/FID score."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from dcgan import create_generator

def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(1234)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,), (.5,))])
    train = datasets.MNIST(a.data_dir, train=True, download=True, transform=transform)
    test = datasets.MNIST(a.data_dir, train=False, download=True, transform=transform)
    model = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                          nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                          nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU(),nn.Linear(64,10))
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    loss = nn.CrossEntropyLoss()
    for _ in range(3):
        for x,y in DataLoader(train,batch_size=256,shuffle=True):
            opt.zero_grad()
            loss(model(x),y).backward()
            opt.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x,y in DataLoader(test,batch_size=256):
            correct += int((model(x).argmax(1)==y).sum())
            total += len(y)
    checkpoint = torch.load(a.run/"generator.pt",map_location="cpu",weights_only=True)
    g = create_generator(checkpoint.get("architecture", "transpose"), checkpoint["z_dim"], checkpoint["hidden_dim"])
    g.load_state_dict(checkpoint["generator"])
    g.eval()
    rng = torch.Generator().manual_seed(9999)
    out = []
    with torch.no_grad():
        for _ in range(8):
            images = g(torch.randn(128,checkpoint["z_dim"],generator=rng))
            out.append(model(images).softmax(1))
    probs = torch.cat(out)
    conf, labels = probs.max(1)
    counts = torch.bincount(labels,minlength=10).tolist()
    from torchvision import __version__ as tv_version
    result = {"classifier_seed":1234,"classifier_training_epochs":3,"classifier_train_size":len(train),
              "classifier_test_size":total,"classifier_test_accuracy":correct/total,
              "generated_sample_count":len(labels),"generation_seed":9999,
              "predicted_digit_counts":counts,"mean_max_softmax_confidence":float(conf.mean()),
              "fraction_confidence_at_least_0_9":float((conf>=.9).float().mean()),"torchvision":tv_version,
              "caveat":"Classifier predictions on synthetic images are proxies, not ground truth labels, FID, or generator accuracy."}
    (a.run/"diagnostics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
