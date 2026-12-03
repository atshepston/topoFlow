"""CLI entry point for TopoFlow."""

from __future__ import annotations

import typer

app = typer.Typer(help="TopoFlow: GNN predictors for agentic workflow topology search")


def _configure_embedder():
    """Configure the semantic embedder from config (hash fallback if unreachable)."""
    from topoflow.graph.embedder import EmbeddingConfig
    from topoflow.graph.features import configure_embedder
    from topoflow.utils.config import load_config

    cfg = load_config("config/default.yaml")
    configure_embedder(
        EmbeddingConfig(
            api_base=cfg.embeddings.api_base,
            model=cfg.embeddings.model,
            dim=cfg.embeddings.dim,
        )
    )


@app.command()
def train(
    epochs: int = 50,
    batch_size: int = 16,
    model: str = "gcn",
    num_graphs: int = 100,
    seed: int = 42,
) -> None:
    """Train a predictor on synthetic data (or FLORA-Bench if available)."""
    from topoflow.graph.synthetic import generate_synthetic_dataset
    from topoflow.predictor.models import GATPredictor, GCNPredictor
    from topoflow.predictor.train import train_gnn
    from topoflow.utils.metrics import format_comparison_table

    graphs = generate_synthetic_dataset(num_graphs=num_graphs, seed=seed)
    if model == "gcn":
        m = GCNPredictor()
    else:
        m = GATPredictor()
    metrics = train_gnn(m, graphs, epochs=epochs, batch_size=batch_size)
    print(f"Trained {model} on {num_graphs} graphs")
    print(format_comparison_table({model: metrics}))


@app.command()
def search(
    k: int = 5,
    num_graphs: int = 100,
    seed: int = 42,
) -> None:
    """Run topology search on a synthetic graph."""
    from topoflow.graph.synthetic import generate_synthetic_dataset
    from topoflow.predictor.models import GCNPredictor
    from topoflow.predictor.train import train_gnn
    from topoflow.search.score import search as do_search
    from topoflow.search.validate import MockRunner, validate_candidates, validation_report

    graphs = generate_synthetic_dataset(num_graphs=num_graphs, seed=seed)
    model = GCNPredictor()
    train_gnn(model, graphs, epochs=20, verbose=False)
    base = graphs[0]
    results = do_search(model, base, k=k)
    runner = MockRunner()
    validate_candidates(results, runner, k=k)
    report = validation_report(results, base)
    print(f"Search results (k={k}):")
    for c in results:
        print(
            f"  {c.operation} {c.edge.src}->{c.edge.dst} "
            f"surrogate={c.surrogate_score:.3f} real={c.real_score:.3f}"
        )
    print(f"Report: {report}")


@app.command()
def analyze(num_graphs: int = 100, seed: int = 42) -> None:
    """Run edge importance analysis on a synthetic graph."""
    from topoflow.analysis.edge_importance import edge_importance_scores, importance_report
    from topoflow.graph.synthetic import generate_synthetic_dataset
    from topoflow.predictor.models import GCNPredictor
    from topoflow.predictor.train import train_gnn

    graphs = generate_synthetic_dataset(num_graphs=num_graphs, seed=seed)
    model = GCNPredictor()
    train_gnn(model, graphs, epochs=20, verbose=False)
    base = graphs[0]
    scores = edge_importance_scores(model, base)
    report = importance_report(base, scores)
    print(f"Edge importance for {base.task_id}:")
    for s in scores:
        print(f"  {s}")
    print(f"Report: {report}")


@app.command()
def live_search(
    k: int = 5,
    num_graphs: int = 50,
    max_graphs: int = 1,
    seed: int = 42,
    use_flora: bool = True,
) -> None:
    """Run topology search with a real LLM runner (MultiAgentRunner).

    Trains a GNN on FLORA-Bench (or synthetic), then validates top-k
    topology candidates with real LLM runs against the configured
    endpoint supplied in local configuration.
    """
    import time

    from topoflow.predictor.models import GCNPredictor
    from topoflow.predictor.train import train_gnn
    from topoflow.search.runner import MultiAgentRunner, llm_judge_scorer, plan_workflow
    from topoflow.search.score import search as do_search
    from topoflow.search.validate import LLMConfig, validation_report
    from topoflow.utils.config import load_config

    cfg = load_config("config/default.yaml")
    _configure_embedder()
    llm_cfg = LLMConfig(
        model=cfg.llm.model,
        api_base=cfg.llm.api_base,
        api_key=cfg.llm.api_key,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        reasoning_effort=cfg.llm.reasoning_effort,
    )

    # Load data
    if use_flora:
        print(f"Loading {num_graphs} FLORA-Bench graphs...")
        from topoflow.graph.build import _load_from_hf

        graphs = _load_from_hf("train", max_rows=num_graphs)
    else:
        from topoflow.graph.synthetic import generate_synthetic_dataset

        graphs = generate_synthetic_dataset(num_graphs=num_graphs, seed=seed)

    from topoflow.predictor.splits import grouped_split, seed_everything

    train_graphs, _, held_out = grouped_split(graphs, seed=seed, validation_fraction=0)
    seed_everything(seed)
    print(f"Training GCN on {len(train_graphs)} graphs from other tasks...")
    model = GCNPredictor()
    train_gnn(model, train_graphs, epochs=20, batch_size=16, verbose=False)
    base = held_out[0]
    print(
        f"\nBase graph: {base.task_id}, nodes={base.num_nodes}, "
        f"edges={base.num_edges}, perf={base.performance}"
    )
    plan = plan_workflow(base, total_budget=cfg.llm.total_budget)
    print(
        f"Context plan: {plan['total_estimated']} tokens estimated "
        f"({plan['utilization'] * 100:.1f}%), fits={plan['fits']}"
    )

    results = do_search(model, base, k=k)
    print(f"\nGenerated {len(results)} candidates, top-k={k}")

    # Validate with real LLM runner
    runner = MultiAgentRunner(
        llm_cfg,
        total_budget=cfg.llm.total_budget,
        max_context_per_agent=cfg.llm.max_context_per_agent,
        scorer=llm_judge_scorer(llm_cfg, base.metadata.get("task", "")),
    )
    base.performance = runner.run(base)
    print(f"\nValidating top-{k} candidates with real LLM runs ({llm_cfg.model})...")
    t0 = time.time()
    for i, c in enumerate(results[:k]):
        print(
            f"  [{i + 1}/{k}] {c.operation} {c.edge.src}->{c.edge.dst} "
            f"surrogate={c.surrogate_score:.4f} ...",
            end=" ",
            flush=True,
        )
        c.real_score = runner.run(c.graph)
        c.validated = True
        print(f"real={c.real_score:.4f}")
    elapsed = time.time() - t0
    print(f"\nValidation took {elapsed:.1f}s")

    report = validation_report(results, base)
    print(f"\nReport: {report}")


@app.command()
def topology_experiment(
    num_graphs: int = 5,
    num_random: int = 5,
    epochs: int = 50,
    seed: int = 42,
    use_flora: bool = True,
) -> None:
    """Run the topology-varied experiment: same task, many topologies, real LLM labels.

    Generates a variety of topologies (chain, star, layered, random DAGs) over
    a fixed task, runs each with the real LLM runner, trains the GNN on the
    results, and shows how well the GNN ranks topologies by predicted score.
    """
    import numpy as np

    from topoflow.experiments.topology_experiment import run_topology_experiment, train_and_rank
    from topoflow.search.runner import MultiAgentRunner, llm_judge_scorer
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    cfg = load_config("config/default.yaml")
    _configure_embedder()
    llm_cfg = LLMConfig(
        model=cfg.llm.model,
        api_base=cfg.llm.api_base,
        api_key=cfg.llm.api_key,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        reasoning_effort=cfg.llm.reasoning_effort,
    )

    if use_flora:
        print(f"Loading {num_graphs} FLORA-Bench graphs...")
        from topoflow.graph.build import _load_from_hf

        graphs = _load_from_hf("train", max_rows=num_graphs)
    else:
        from topoflow.graph.synthetic import generate_synthetic_dataset

        graphs = generate_synthetic_dataset(num_graphs=num_graphs, seed=seed)

    base = graphs[0]
    print(f"Base task: {base.task_id}, nodes={base.num_nodes}, edges={base.num_edges}")

    runner = MultiAgentRunner(
        llm_cfg,
        total_budget=cfg.llm.total_budget,
        max_context_per_agent=cfg.llm.max_context_per_agent,
        scorer=llm_judge_scorer(llm_cfg, base.metadata.get("task", "")),
    )

    exp = run_topology_experiment(base, runner, num_random=num_random, seed=seed)

    # Train GNN on the topology results
    print("\n=== In-sample training diagnostic (not held-out search evidence) ===")
    result = train_and_rank(exp["topologies"], epochs=epochs)
    print(f"Train metrics: {result['train_metrics']}")

    print("\n=== Topology ranking (predicted vs actual) ===")
    print(f"{'topology':<15} {'pred':>8} {'actual':>8} {'edges':>6}")
    for name, pred, actual, edges in result["ranking"]:
        print(f"{name:<15} {pred:>8.4f} {actual:>8.4f} {edges:>6}")

    # Spearman rank correlation between predicted and actual scores
    from scipy.stats import spearmanr  # type: ignore

    preds = np.array([p for _, p, _, _ in result["ranking"]])
    actuals = np.array([a for _, _, a, _ in result["ranking"]])
    spearman = spearmanr(preds, actuals).statistic
    print(f"\nSpearman rank correlation (pred vs actual): {spearman:.3f}")
    print(f"Total LLM time: {exp['elapsed']:.1f}s")


@app.command()
def complex_task_experiment(
    task_id: str = "multi_file_refactor_1",
    num_random: int = 5,
    epochs: int = 50,
    seed: int = 42,
) -> None:
    """Run the topology experiment on a complex task (where topology matters).

    Uses a complex multi-step task from the complex_tasks module, generates
    topologies over it, runs each with the LLM judge, trains the GNN, and
    ranks topologies. This is the key experiment: complex tasks should show
    score variance across topologies (unlike simple FLORA-Bench tasks).
    """
    import numpy as np

    from topoflow.experiments.topology_experiment import run_topology_experiment, train_and_rank
    from topoflow.graph.complex_tasks import COMPLEX_TASKS, task_to_graph
    from topoflow.search.runner import MultiAgentRunner, llm_judge_scorer
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    cfg = load_config("config/default.yaml")
    _configure_embedder()
    llm_cfg = LLMConfig(
        model=cfg.llm.model,
        api_base=cfg.llm.api_base,
        api_key=cfg.llm.api_key,
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens,
        reasoning_effort=cfg.llm.reasoning_effort,
    )

    # Find the task
    task = None
    for t in COMPLEX_TASKS:
        if t.task_id == task_id:
            task = t
            break
    if task is None:
        print(f"Unknown task: {task_id}. Available: {[t.task_id for t in COMPLEX_TASKS]}")
        return

    print(f"Complex task: {task.task_id} (complexity={task.complexity}, type={task.task_type})")
    print(f"Description: {task.description[:100]}...")
    print(f"Success criteria: {task.success_criteria}")

    base = task_to_graph(task, num_agents=16)
    print(f"Base graph: {base.num_nodes} nodes, {base.num_edges} edges")

    runner = MultiAgentRunner(
        llm_cfg,
        total_budget=cfg.llm.total_budget,
        max_context_per_agent=cfg.llm.max_context_per_agent,
        scorer=llm_judge_scorer(llm_cfg, task.description),
    )

    exp = run_topology_experiment(base, runner, num_random=num_random, seed=seed)

    # Save results for combined dataset
    from topoflow.graph.combined_dataset import save_complex_task_results

    save_path = save_complex_task_results(exp, task_id=task_id)
    print(f"Saved results to {save_path}")

    # Train GNN on the topology results
    print("\n=== In-sample training diagnostic (not held-out search evidence) ===")
    result = train_and_rank(exp["topologies"], epochs=epochs)
    print(f"Train metrics: {result['train_metrics']}")

    print("\n=== Topology ranking (predicted vs actual) ===")
    print(f"{'topology':<15} {'pred':>8} {'actual':>8} {'edges':>6}")
    for name, pred, actual, edges in result["ranking"]:
        print(f"{name:<15} {pred:>8.4f} {actual:>8.4f} {edges:>6}")

    # Spearman rank correlation
    from scipy.stats import spearmanr

    preds = np.array([p for _, p, _, _ in result["ranking"]])
    actuals = np.array([a for _, _, a, _ in result["ranking"]])
    spearman = spearmanr(preds, actuals).statistic
    print(f"\nSpearman rank correlation (pred vs actual): {spearman:.3f}")
    print(f"Total LLM time: {exp['elapsed']:.1f}s")

    # Score variance analysis
    scores = [r["score"] for r in exp["results"]]
    print(
        f"\nScore variance: mean={np.mean(scores):.4f}, std={np.std(scores):.4f}, "
        f"range=[{min(scores):.4f}, {max(scores):.4f}]"
    )
    if np.std(scores) > 0.05:
        print(
            "Score variation observed; repeated runs are needed to separate "
            "topology effects from noise."
        )
    else:
        print("Low observed variation; this single run does not establish a topology effect.")


@app.command()
def combined_experiment(
    num_flora: int = 500,
    num_complex: int = 10,
    epochs: int = 50,
    seed: int = 42,
) -> None:
    """Run the combined experiment: FLORA-Bench + complex task data for GNN training.

    Trains the GNN on FLORA-Bench alone vs FLORA-Bench + complex task data.
    Compares metrics to show whether complex task data improves the predictor.
    """
    from topoflow.experiments.combined_experiment import run_combined_experiment_cli

    _configure_embedder()
    run_combined_experiment_cli(
        num_flora=num_flora,
        num_complex=num_complex,
        epochs=epochs,
        seed=seed,
    )


if __name__ == "__main__":
    app()
