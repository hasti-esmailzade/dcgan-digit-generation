"""Produce the public experiment report from real training logs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("results/mnist")
runs=[]
for seed in (42,43,44):
    d=root/f"seed-{seed}"
    m=json.loads((d/"training.json").read_text())
    e=json.loads((d/"diagnostics.json").read_text())
    assert m["dataset"]=="mnist" and m["dataset_size"]==60000 and m["seed"]==seed
    assert m["epochs"]==10 and len(m["history"])==10 and all(x["examples"]==60000 for x in m["history"])
    assert e["classifier_test_size"]==10000 and sum(e["predicted_digit_counts"])==1024
    runs.append((m,e))
lines=["# Official MNIST experiment","","Three independent full-training-split runs, 10 epochs each, CPU, batch 128, generator hidden width 32. This is a separate experiment rather than an exact reproduction of the original 50-epoch training. Test data is used only to evaluate the independently trained diagnostic classifier.","","| Seed | Generator loss (epoch 10) | Discriminator loss (epoch 10) | Classifier test accuracy | Generated mean confidence | Predicted classes represented |","|---:|---:|---:|---:|---:|---:|"]
fig,ax=plt.subplots(1,2,figsize=(10,4))
for m,e in runs:
    seed=m["seed"];h=m["history"]
    lines.append(f'| {seed} | {h[-1]["g_loss"]:.3f} | {h[-1]["d_loss"]:.3f} | {e["classifier_test_accuracy"]:.3f} | {e["mean_max_softmax_confidence"]:.3f} | {sum(x>0 for x in e["predicted_digit_counts"])}/10 |')
    for a,key,title in zip(ax,("g_loss","d_loss"),("Generator","Discriminator")):
        a.plot([x["epoch"] for x in h],[x[key] for x in h],marker="o",label=str(seed))
        a.set(xlabel="Epoch",ylabel="Example-weighted BCE",title=title);a.legend(title="Seed")
fig.tight_layout();fig.savefig(root/"losses.png",dpi=150);plt.close(fig)
lines+=["","![Training losses](losses.png)","","The classifier is trained independently using MNIST labels and evaluated on all 10,000 held-out images. Its predicted digit distribution and confidence on 1,024 generated images per seed are diagnostic proxies only, not ground-truth GAN accuracy, FID, or evidence of convergence.",""]
for m,e in runs:
    seed=m["seed"]
    lines+= [f"## Seed {seed}",f"![Fixed generated samples](seed-{seed}/fixed-samples.png)",f"Predicted counts (digits 0–9): {e['predicted_digit_counts']}.",f"[Training log](seed-{seed}/training.json) · [Diagnostics](seed-{seed}/diagnostics.json) · [Dependencies](seed-{seed}/environment.txt)",""]
(root/"README.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[:10]))
