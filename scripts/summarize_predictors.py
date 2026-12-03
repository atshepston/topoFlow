"""Export seed sensitivity and embedding comparisons from measured artifacts."""

import json
import os
import statistics
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "topoflow-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "topoflow-cache"))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]
    results = [json.loads((ROOT / "artifacts" / path).read_text()) for path in paths]
    models = list(results[0]["metrics"])
    rows = []
    for model in models:
        values = [r["metrics"][model]["r2"] for r in results]
        rows.append(
            {
                "model": model,
                "r2_by_seed": dict(zip([r["seed"] for r in results], values, strict=True)),
                "mean_r2": statistics.mean(values),
                "sample_std": statistics.stdev(values),
            }
        )
    summary = {
        "seeds": [r["seed"] for r in results],
        "models": rows,
        "scope": "Seeds change row sampling, grouped splits, and model initialization.",
    }
    (ROOT / "artifacts/seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, row in enumerate(rows):
        values = list(row["r2_by_seed"].values())
        ax.scatter([i] * len(values), values, color="#2563eb")
        ax.plot([i - 0.2, i + 0.2], [row["mean_r2"]] * 2, color="#111827")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Held-out R²")
    ax.set_title("Task-grouped evaluation across three seeded samples/splits")
    fig.tight_layout()
    output = ROOT / "artifacts/figures"
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "png"]:
        fig.savefig(output / f"predictor_seeds.{suffix}", dpi=200)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
