"""Compare the completed resize-convolution variant against the published baseline."""
import json
import math
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path("results/mnist")
root = Path("results/mnist-resize")
seeds = (42, 43, 44)

def read(parent, seed):
    folder = parent / f"seed-{seed}"
    t = json.loads((folder/"training.json").read_text())
    d = json.loads((folder/"diagnostics.json").read_text())
    assert t["seed"] == seed and t["dataset"] == "mnist" and t["dataset_size"] == 60000
    assert t["epochs"] == 10 and t["batch_size"] == 128 and t["hidden_dim"] == 32
    assert len(t["history"]) == 10 and all(e["examples"] == 60000 for e in t["history"])
    assert all(math.isfinite(e[k]) for e in t["history"] for k in ("g_loss","d_loss"))
    assert d["classifier_test_size"] == 10000 and d["generated_sample_count"] == 1024
    c = d["predicted_digit_counts"]
    assert len(c) == 10 and sum(c) == 1024
    p = [n / sum(c) for n in c]
    return {"t":t,"d":d,
            "entropy":-sum(x*math.log(x) for x in p if x>0)/math.log(10),
            "tv":sum(abs(x-.1) for x in p)/2,
            "coverage":sum(x>0 for x in c),
            "confidence":d["mean_max_softmax_confidence"],
            "high":d["fraction_confidence_at_least_0_9"]}

old = [read(base,s) for s in seeds]
new = [read(root,s) for s in seeds]
assert all(r["t"]["architecture"] == "resize" for r in new)
lines = ["# MNIST generator architecture comparison", "",
         "The original 10-epoch unconditional DCGAN produced recognizable digits but also rough texture and uneven predicted class frequencies. This experiment replaces strided transposed convolutions with nearest-neighbor upsampling and stride-one convolutions to avoid their uneven spatial overlap. Both variants use the full MNIST training split, 10 epochs, batch size 128, hidden width 32 and the same three seed IDs. The architectures consume different random draws at initialization; minibatch orders need not be identical. The architecture and parameter count differ, and the comparison is exploratory.", "",
         "| Seed | Variant | Classifier test acc. | Mean generated confidence | Confidence ≥0.9 | Predicted classes | Normalized entropy | TV to uniform |",
         "|---:|---|---:|---:|---:|---:|---:|---:|"]
for i, seed in enumerate(seeds):
    for name, r in (("Transpose",old[i]),("Resize",new[i])):
        lines.append(f'| {seed} | {name} | {r["d"]["classifier_test_accuracy"]:.3f} | {r["confidence"]:.3f} | {r["high"]:.3f} | {r["coverage"]}/10 | {r["entropy"]:.3f} | {r["tv"]:.3f} |')
def stat(rows,k):
    v=[r[k] for r in rows]
    return f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}"
lines += ["","| Metric (mean ± sample SD) | Transpose | Resize |","|---|---:|---:|"]
for k,name in (("confidence","Generated confidence"),("high","Fraction confidence ≥0.9"),("entropy","Normalized predicted-class entropy"),("tv","Total variation from uniform")):
    lines.append(f"| {name} | {stat(old,k)} | {stat(new,k)} |")
confidence_delta=statistics.mean(r["confidence"] for r in new)-statistics.mean(r["confidence"] for r in old)
tv_delta=statistics.mean(r["tv"] for r in new)-statistics.mean(r["tv"] for r in old)
lines += ["", f"Mean confidence change: {confidence_delta:+.3f}; mean TV change: {tv_delta:+.3f} (lower TV indicates greater predicted-class balance). These descriptive changes are not significance tests or proof of visual superiority.",
          "", "The classifier is independently trained and evaluated on real MNIST test data. Predicted classes, entropy and confidence on generated images are proxy diagnostics, not generator accuracy or proof of fidelity. Uniform class frequency is a descriptive reference, not the exact MNIST distribution.", ""]
fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, sharey=True)
for i,s in enumerate(seeds):
    for j,(name,rows) in enumerate((("Transpose",old),("Resize",new))):
        a=axes[i,j]
        a.bar(range(10), [n/1024 for n in rows[i]["d"]["predicted_digit_counts"]],color="#347d83" if j else "#58657a")
        a.axhline(.1,color="black",ls="--",lw=.8)
        a.set_title(f"{name} — seed {s}");a.set_xticks(range(10));a.set_ylabel("Fraction")
fig.tight_layout();fig.savefig(root/"class-distribution.png",dpi=150);plt.close(fig)
fig, axes = plt.subplots(3, 2, figsize=(9,13))
for i,s in enumerate(seeds):
    for j,(name,folder) in enumerate((("Transpose",base),("Resize",root))):
        a=axes[i,j];a.imshow(plt.imread(folder/f"seed-{s}"/"fixed-samples.png"),cmap="gray",vmin=0,vmax=1)
        a.set_title(f"{name} — seed {s}");a.axis("off")
fig.tight_layout();fig.savefig(root/"sample-comparison.png",dpi=150);plt.close(fig)
lines += ["![Predicted class frequencies](class-distribution.png)","","![Actual generated samples](sample-comparison.png)","",
          "Original experiment: [baseline report](../mnist/README.md). New training logs, samples, diagnostics and package versions are in the seed directories. Trained resize checkpoints are available as workflow artifacts (subject to artifact retention)."]
(root/"README.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[:23]))
