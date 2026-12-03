"""Build LaTeX result tables directly from persisted metric artifacts."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
result = json.loads((root / "artifacts/predictor_hash.json").read_text())
lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Task-held-out prediction, hash features; seed 42.}",
    r"\label{tab:prediction}",
    r"\begin{tabular}{lrrr}",
    r"\toprule",
    r"Model & MSE & MAE & $R^2$ \\",
    r"\midrule",
]
for name, metrics in result["metrics"].items():
    lines.append(
        f"{name} & {metrics['mse']:.3f} & {metrics['mae']:.3f} & {metrics['r2']:.3f} " + r"\\"
    )
lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
output = root / "report/generated/predictor_table.tex"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(lines) + "\n")
