"""Select a portfolio recommendation conservatively from completed experiment evidence."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)

def summarize(parent, architecture):
    rows = []
    for seed in SEEDS:
        folder = parent / f"seed-{seed}"
        t = json.loads((folder/"training.json").read_text())
        d = json.loads((folder/"diagnostics.json").read_text())
        assert t["seed"] == seed and t["dataset"] == "mnist" and t["dataset_size"] == 60000
        assert t["epochs"] == 10 and t["batch_size"] == 128 and t["hidden_dim"] == 32
        assert t.get("architecture", "transpose") == architecture
        assert len(t["history"]) == 10 and all(x["examples"] == 60000 for x in t["history"])
        assert all(math.isfinite(x[k]) for x in t["history"] for k in ("g_loss","d_loss"))
        assert d["generated_sample_count"] == 1024 and d["classifier_test_size"] == 10000
        counts = d["predicted_digit_counts"]
        assert len(counts) == 10 and all(n >= 0 for n in counts) and sum(counts) == 1024
        confidence = d["mean_max_softmax_confidence"]
        assert 0 <= confidence <= 1
        rows.append({"seed":seed,"coverage":sum(n>0 for n in counts),"confidence":confidence,
                     "tv":sum(abs(n/1024-.1) for n in counts)/2})
    return {"seeds":rows,"all_classes_each_seed":all(r["coverage"]==10 for r in rows),
            "mean_confidence":statistics.mean(r["confidence"] for r in rows),
            "mean_tv":statistics.mean(r["tv"] for r in rows)}

def choose(base, candidate):
    # Do not replace a working baseline for an ambiguous trade-off. These are
    # proxy diagnostics, not a statistical proof of improved image quality.
    better = (candidate["all_classes_each_seed"] and
              candidate["mean_confidence"] >= base["mean_confidence"] and
              candidate["mean_tv"] <= base["mean_tv"] and
              (candidate["mean_confidence"] > base["mean_confidence"] or
               candidate["mean_tv"] < base["mean_tv"]))
    return "resize" if better else "transpose"

def main():
    parent = ROOT/"results"
    base = summarize(parent/"mnist", "transpose")
    candidate = summarize(parent/"mnist-resize", "resize")
    selected = choose(base, candidate)
    result = {"architecture":selected,"baseline":base,"candidate":candidate,
              "policy":"Choose resize only if all ten categories appear in each seed, mean confidence is at least baseline and mean TV from uniform is at most baseline, with one strict improvement. Otherwise retain transpose. Proxy diagnostics only."}
    (ROOT/"recommended_architecture.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["# Final recommended project configuration","","**"+selected+"**","",
           "| Diagnostic (three-seed mean) | Transpose | Resize |","|---|---:|---:|",
           f'| Generated max-softmax confidence | {base["mean_confidence"]:.4f} | {candidate["mean_confidence"]:.4f} |',
           f'| Total variation from uniform (lower is better) | {base["mean_tv"]:.4f} | {candidate["mean_tv"]:.4f} |',
           f'| All ten predicted classes in every seed | {base["all_classes_each_seed"]} | {candidate["all_classes_each_seed"]} |',"",
           result["policy"],"",
           "Both implementations and all results remain available for reproducibility. This is a conservative portfolio recommendation, not proof of visual superiority or statistically significant improvement.",
           "", "[Original MNIST experiment](results/mnist/README.md) · [Architecture comparison](results/mnist-resize/README.md)","",
           "```sh", "python dcgan.py --dataset mnist --architecture recommended --epochs 10 --batch-size 128 --hidden-dim 32 --seed 42 --threads 2","```"]
    (ROOT/"RECOMMENDED_MODEL.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
