"""Metrics and reporting utilities."""

from __future__ import annotations

from typing import Any


def format_comparison_table(results: dict[str, dict[str, float]]) -> str:
    """Format a comparison table of model metrics as a string.

    Args:
        results: Dict mapping model name -> metrics dict.

    Returns:
        A formatted string table.
    """
    # Collect all metric names
    all_metrics: set[str] = set()
    for metrics in results.values():
        all_metrics.update(metrics.keys())
    metric_names = sorted(all_metrics)

    # Header
    header = f"{'Model':<15}" + "".join(f"{m:<12}" for m in metric_names)
    lines = [header, "-" * len(header)]

    for name, metrics in results.items():
        row = f"{name:<15}"
        for m in metric_names:
            val = metrics.get(m, float("nan"))
            row += f"{val:<12.4f}"
        lines.append(row)

    return "\n".join(lines)


def rank_models(results: dict[str, dict[str, float]], metric: str = "r2") -> list[str]:
    """Rank models by a given metric (descending).

    Args:
        results: Dict mapping model name -> metrics dict.
        metric: The metric to rank by (e.g. "r2", "mse").

    Returns:
        List of model names, best first.
    """
    # For mse, lower is better; for r2/accuracy, higher is better
    lower_is_better = metric in ("mse", "mae")
    items = [(name, m.get(metric, float("nan"))) for name, m in results.items() if metric in m]
    items.sort(key=lambda x: x[1], reverse=not lower_is_better)
    return [name for name, _ in items]


def best_model(results: dict[str, dict[str, float]], metric: str = "r2") -> str:
    """Return the name of the best model by a given metric."""
    ranked = rank_models(results, metric)
    return ranked[0] if ranked else ""


def summarize(results: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Summarize a comparison: best model, worst model, metric ranges.

    Args:
        results: Dict mapping model name -> metrics dict.

    Returns:
        A summary dict.
    """
    all_metrics: set[str] = set()
    for m in results.values():
        all_metrics.update(m.keys())
    summary: dict[str, Any] = {
        "num_models": len(results),
        "metrics": {},
        "best_by_r2": best_model(results, "r2"),
    }
    for m in sorted(all_metrics):
        values = [metrics.get(m) for metrics in results.values() if m in metrics]
        if values:
            summary["metrics"][m] = {
                "min": min(values),
                "max": max(values),
                "mean": sum(values) / len(values),
            }
    return summary
