"""Wait for a running pilot, then export its summaries without new LLM calls."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    expected = len(json.loads((directory / "manifest.json").read_text())["schedule"])
    deadline = time.monotonic() + 3 * 60 * 60
    while time.monotonic() < deadline:
        latest = {}
        for path in sorted((directory / "attempts").glob("*.json")):
            row = json.loads(path.read_text())
            latest[(row["task_id"], row["topology_id"], row["repeat"])] = row
        if any(r["status"] != "ok" for r in latest.values()):
            raise RuntimeError("Pilot has failed measurements; inspect traces before proceeding")
        summary_path = directory / "summary.json"
        if (
            len(latest) == expected
            and summary_path.exists()
            and json.loads(summary_path.read_text()).get("completed") == expected
        ):
            break
        time.sleep(15)
    else:
        raise TimeoutError("Pilot did not finish within three hours")
    output = ROOT / "artifacts" / directory.name
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(directory / "summary.json", output / "summary.json")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/research.py"),
            "budget",
            "--results-dir",
            str(directory),
            "--k",
            "1",
            "2",
            "3",
            "--output",
            str(output / "budget_metrics.json"),
        ],
        check=True,
        cwd=ROOT,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/research.py"),
            "figures",
            "--results-dir",
            str(directory),
            "--output",
            str(output / "figures"),
        ],
        check=True,
        cwd=ROOT,
    )
    summary = json.loads((output / "summary.json").read_text())
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Repeated live pilot; mean and sample standard deviation of judge scores.}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Task & Topology & $n$ & Mean & SD \\",
        r"\midrule",
    ]
    for row in summary["topologies"]:
        task = row["task_id"].replace("_", r"\_")
        lines.append(
            f"{task} & {row['name']} & {row['n']} & {row['mean']:.3f} & {row['std']:.3f} " + r"\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "These small-sample measurements do not by themselves establish "
            "a causal topology effect.",
        ]
    )
    destination = ROOT / "report/generated/pilot_table.tex"
    destination.write_text("\n".join(lines) + "\n")
    subprocess.run(
        ["/Library/TeX/texbin/latexmk", "-pdf", "-outdir=build", "main.tex"],
        cwd=ROOT / "report",
        check=True,
    )
    print("Pilot artifacts and report table exported.", flush=True)


if __name__ == "__main__":
    main()
