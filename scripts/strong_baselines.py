"""Fixed additional feature baselines on the existing, frozen task splits."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from topoflow.experiments.pilot import write_json
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.features import build_graph_features, configure_embedder
    from topoflow.predictor.splits import task_group
    from topoflow.predictor.train import _compute_metrics

    configure_embedder()
    rows = [
        json.loads(line)
        for line in (ROOT / "data/raw/Coding-AF-train.jsonl").read_text().splitlines()
    ]
    reports = []
    for name in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]:
        source = json.loads((ROOT / "artifacts" / name).read_text())
        graphs = [row_to_graph(rows[i]) for i in source["sampled_row_indices"]]
        train_groups, test_groups = (
            set(source["split"]["train"]["tasks"]),
            set(source["split"]["test"]["tasks"]),
        )
        train = [g for g in graphs if task_group(g) in train_groups]
        test = [g for g in graphs if task_group(g) in test_groups]
        X_train, X_test = (
            np.stack([build_graph_features(g) for g in train]),
            np.stack([build_graph_features(g) for g in test]),
        )
        y_train, y_test = (
            np.array([g.performance for g in train]),
            np.array([g.performance for g in test]),
        )
        assert np.array_equal(y_test, source["test_targets"])
        report = {"seed": source["seed"], "source_artifact": name, "metrics": {}, "predictions": {}}
        for label, model in [
            ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
            (
                "HistogramGBR",
                HistGradientBoostingRegressor(max_iter=100, random_state=source["seed"]),
            ),
        ]:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            report["metrics"][label] = _compute_metrics(y_test, predictions)
            report["predictions"][label] = predictions.tolist()
        reports.append(report)
        print(source["seed"], report["metrics"], flush=True)
    write_json(
        ROOT / "artifacts/strong_baselines.json",
        {
            "protocol": "fixed-additional-baselines-v1",
            "feature_mode": "hash",
            "seeds": reports,
            "scope": (
                "Same graph-summary features and held-out splits; "
                "fixed hyperparameters, no test-set tuning."
            ),
        },
    )


if __name__ == "__main__":
    main()
