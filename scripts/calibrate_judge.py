"""Sanity-check the fixed pilot judge without changing its protocol."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.pilot import public_config, write_json
    from topoflow.search.runner import llm_judge_scorer
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    cfg = load_config(str(ROOT / "config/default.yaml"))
    config = LLMConfig(
        **{k: v for k, v in cfg.llm.model_dump().items() if k in LLMConfig.__dataclass_fields__}
    )
    examples = [
        ("correct_add", "Implement add(a, b) returning the sum.", ["def add(a, b): return a + b"]),
        ("wrong_add", "Implement add(a, b) returning the sum.", ["def add(a, b): return a - b"]),
        ("refusal_add", "Implement add(a, b) returning the sum.", ["I cannot solve this task."]),
    ]
    trace = json.loads((ROOT / "results/pilot_20261203_v2/attempts/000000.json").read_text())
    task = trace["graph"]["metadata"]["task"]
    examples.extend(
        [
            ("design_refusal", task, ["I cannot solve this task."]),
            (
                "design_outline",
                task,
                ["Use Redis for shared rate limits. Put a service in front. Handle failures."],
            ),
            ("design_first_agent", task, [trace["execution"]["agent_results"][0]["output"]]),
        ]
    )
    rows = []
    for name, task, outputs in examples:
        scorer = llm_judge_scorer(config, task)
        score = scorer(outputs)
        rows.append({"name": name, "score": score, "judge": scorer.last_result})
        print(name, score, flush=True)
    scores = {r["name"]: r["score"] for r in rows}
    write_json(
        ROOT / "artifacts/judge_calibration.json",
        {
            "protocol": "pilot-v2-sanity-fixtures",
            "config": public_config(asdict(config)),
            "examples": rows,
            "sanity_checks": {
                "correct_above_wrong": scores["correct_add"] > scores["wrong_add"],
                "correct_above_refusal": scores["correct_add"] > scores["refusal_add"],
                "design_outline_below_trace": scores["design_outline"] < trace["score"],
            },
            "scope": (
                "Sanity checks only; these fixtures do not establish "
                "judge validity on complex code."
            ),
        },
    )


if __name__ == "__main__":
    main()
