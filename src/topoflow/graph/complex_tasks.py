"""Complex multi-step tasks for topology optimization experiments.

These tasks are designed so that workflow topology genuinely affects
solution quality. Unlike simple FLORA-Bench tasks (single-function coding),
these require multi-step reasoning, multi-component coordination, and
iterative refinement — where the order and structure of agents matters.

Each task has:
- A problem statement (multi-step, multi-component)
- A ground truth / expected solution outline
- A complexity score (1-5)
- Expected agent roles (planner, coder, reviewer, critic, etc.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from topoflow.graph.protocol import WorkflowGraph


@dataclass
class ComplexTask:
    """A complex multi-step task where topology affects quality."""

    task_id: str
    description: str
    task_type: str  # "refactoring", "design", "debugging", "multi-file", "optimization"
    complexity: int  # 1-5
    expected_steps: int
    success_criteria: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


# 10 complex tasks spanning different types
COMPLEX_TASKS: list[ComplexTask] = [
    # --- Multi-file refactoring ---
    ComplexTask(
        task_id="multi_file_refactor_1",
        description=(
            "Refactor a Python codebase with 5 modules (auth.py, database.py, "
            "api.py, models.py, utils.py) to eliminate circular imports. "
            "The current code has: auth.py imports database.py, database.py imports "
            "api.py, api.py imports models.py, models.py imports auth.py. "
            "You must: (1) identify all circular dependencies, (2) propose a "
            "dependency-breaking strategy (abstraction layer, dependency injection, "
            "or event bus), (3) implement the refactoring while preserving all "
            "functionality, (4) write unit tests proving the refactored code "
            "works identically, (5) document the new architecture."
        ),
        task_type="multi-file",
        complexity=5,
        expected_steps=5,
        success_criteria=[
            "All circular imports eliminated",
            "No functionality lost",
            "Unit tests pass",
            "Architecture documented",
        ],
        tags=["refactoring", "circular-imports", "multi-file"],
    ),
    ComplexTask(
        task_id="multi_file_refactor_2",
        description=(
            "Refactor a monolithic Flask application (single file, 800 lines) into "
            "a modular architecture with blueprints. The app has: user management "
            "(CRUD), order processing, payment integration, notification system, "
            "and admin dashboard. You must: (1) identify logical boundaries, "
            "(2) design the blueprint structure, (3) migrate each module to its "
            "own blueprint, (4) create a shared models layer, (5) set up "
            "dependency injection for service layers, (6) write integration tests."
        ),
        task_type="multi-file",
        complexity=5,
        expected_steps=6,
        success_criteria=[
            "All routes migrated to blueprints",
            "Shared models layer created",
            "Dependency injection in place",
            "Integration tests pass",
        ],
        tags=["refactoring", "flask", "blueprints", "modular"],
    ),
    # --- System design ---
    ComplexTask(
        task_id="system_design_1",
        description=(
            "Design a distributed rate limiter service that supports: (1) token "
            "bucket and sliding window algorithms, (2) horizontal scaling across "
            "multiple nodes with consistent state, (3) sub-millisecond latency "
            "for the check operation, (4) graceful degradation when the state "
            "store (Redis) is unavailable, (5) configurable per-client and "
            "per-endpoint limits. Provide: architecture diagram description, "
            "data model, API design, failure mode analysis, and a working "
            "Python implementation of the core logic."
        ),
        task_type="design",
        complexity=5,
        expected_steps=5,
        success_criteria=[
            "Architecture described",
            "Both algorithms implemented",
            "Failure modes analyzed",
            "Working core implementation",
        ],
        tags=["design", "distributed", "rate-limiter"],
    ),
    ComplexTask(
        task_id="system_design_2",
        description=(
            "Design a real-time collaborative editing system (like Google Docs) "
            "that supports: (1) conflict-free replicated data types (CRDTs) for "
            "text editing, (2) operational transform as a fallback, (3) "
            "presence/awareness (who's editing what), (4) offline support with "
            "eventual consistency, (5) version history and rollback. Provide: "
            "data model, sync protocol, conflict resolution strategy, and a "
            "working Python implementation of the CRDT merge logic."
        ),
        task_type="design",
        complexity=5,
        expected_steps=5,
        success_criteria=[
            "CRDT model described",
            "Sync protocol defined",
            "Conflict resolution working",
            "Python implementation of merge logic",
        ],
        tags=["design", "crdt", "collaborative", "real-time"],
    ),
    # --- Debugging ---
    ComplexTask(
        task_id="debugging_1",
        description=(
            "Debug a Python application that intermittently fails under load. "
            "The app is a web server with a connection pool (size 10), a "
            "background worker thread that processes a queue, and a cache "
            "layer. Symptoms: (1) random 'Connection pool exhausted' errors "
            "under load, (2) occasional data corruption in the cache, (3) "
            "memory leak after 4+ hours of operation. You must: (1) identify "
            "the root cause of each symptom, (2) explain the race conditions, "
            "(3) propose fixes for each, (4) write a reproduction test, "
            "(5) implement the fixes."
        ),
        task_type="debugging",
        complexity=4,
        expected_steps=5,
        success_criteria=[
            "All 3 root causes identified",
            "Race conditions explained",
            "Fixes implemented",
            "Reproduction test written",
        ],
        tags=["debugging", "race-condition", "concurrency"],
    ),
    ComplexTask(
        task_id="debugging_2",
        description=(
            "Debug a machine learning pipeline that produces inconsistent results. "
            "The pipeline: (1) loads data from a CSV, (2) applies feature "
            "engineering (normalization, encoding), (3) trains a model, (4) "
            "evaluates on a test set. Symptoms: (1) different results on each "
            "run even with the same data, (2) the model's accuracy is 10% lower "
            "than expected, (3) the feature importance changes dramatically "
            "between runs. You must: (1) identify all sources of non-determinism, "
            "(2) explain why accuracy is lower than expected, (3) fix the "
            "pipeline to be deterministic, (4) write a test that verifies "
            "consistency."
        ),
        task_type="debugging",
        complexity=4,
        expected_steps=4,
        success_criteria=[
            "All non-determinism sources identified",
            "Accuracy issue explained",
            "Pipeline made deterministic",
            "Consistency test written",
        ],
        tags=["debugging", "ml", "non-determinism"],
    ),
    # --- Optimization ---
    ComplexTask(
        task_id="optimization_1",
        description=(
            "Optimize a Python function that processes a 10-million-row CSV file. "
            "The current implementation takes 45 minutes. Requirements: (1) reduce "
            "to under 5 minutes, (2) use no more than 2GB RAM, (3) preserve "
            "exact output (no approximation). The function: reads CSV, filters "
            "rows where column 'value' > threshold, groups by 'category', computes "
            "per-group statistics (mean, std, min, max, count), and writes to "
            "a new CSV. You must: (1) profile the current implementation, "
            "(2) identify bottlenecks, (3) propose and implement optimizations "
            "(vectorization, chunked processing, parallelism), (4) verify "
            "correctness, (5) benchmark the optimized version."
        ),
        task_type="optimization",
        complexity=4,
        expected_steps=5,
        success_criteria=[
            "Under 5 minutes",
            "Under 2GB RAM",
            "Exact output preserved",
            "Benchmark provided",
        ],
        tags=["optimization", "pandas", "performance"],
    ),
    # --- Multi-agent coordination ---
    ComplexTask(
        task_id="multi_agent_coord_1",
        description=(
            "Design and implement a multi-agent system where 4 agents collaborate "
            "to solve a planning problem: (1) a Planner agent that decomposes "
            "the problem into subtasks, (2) a Researcher agent that finds "
            "relevant information for each subtask, (3) a Critic agent that "
            "evaluates the Researcher's findings and identifies gaps, (4) a "
            "Synthesizer agent that combines all findings into a final answer. "
            "The problem: 'Plan a 7-day trip to Japan in October with a budget "
            "of $5000, including flights, accommodation, food, and activities, "
            "optimizing for cultural experience.' You must: (1) define the "
            "message protocol between agents, (2) implement the coordination "
            "loop, (3) handle disagreement between agents, (4) implement "
            "termination conditions, (5) produce a final plan."
        ),
        task_type="multi-agent",
        complexity=5,
        expected_steps=5,
        success_criteria=[
            "Message protocol defined",
            "Coordination loop implemented",
            "Disagreement handled",
            "Termination conditions in place",
            "Final plan produced",
        ],
        tags=["multi-agent", "coordination", "planning"],
    ),
    # --- Security ---
    ComplexTask(
        task_id="security_1",
        description=(
            "Audit and harden a Python web application for security vulnerabilities. "
            "The app has: (1) user registration/login with JWT tokens, (2) file "
            "upload endpoint, (3) admin dashboard with SQL queries, (4) API "
            "endpoints with rate limiting, (5) CORS configuration. You must: "
            "(1) identify all security vulnerabilities (injection, XSS, "
            "CSRF, insecure deserialization, etc.), (2) rank them by severity, "
            "(3) implement fixes for each, (4) write security tests, "
            "(5) produce a security report."
        ),
        task_type="security",
        complexity=4,
        expected_steps=5,
        success_criteria=[
            "All vulnerabilities identified",
            "Severity ranking provided",
            "Fixes implemented",
            "Security tests written",
            "Report produced",
        ],
        tags=["security", "audit", "web-app"],
    ),
    # --- Data pipeline ---
    ComplexTask(
        task_id="data_pipeline_1",
        description=(
            "Design and implement a data pipeline that: (1) ingests data from "
            "3 sources (REST API, Kafka stream, S3 bucket) with different "
            "schemas, (2) normalizes all data into a common schema, (3) "
            "applies business rules (validation, deduplication, enrichment), "
            "(4) loads into a data warehouse (partitioned by date), (5) "
            "handles schema evolution (new fields added to sources), "
            "(6) implements data quality checks and alerting. Provide: "
            "architecture description, schema mapping, implementation of "
            "the normalization and business rules layers, and a data quality "
            "reporting mechanism."
        ),
        task_type="data-pipeline",
        complexity=5,
        expected_steps=6,
        success_criteria=[
            "Architecture described",
            "Schema mapping defined",
            "Normalization implemented",
            "Business rules implemented",
            "Data quality checks in place",
        ],
        tags=["data-pipeline", "etl", "schema-evolution"],
    ),
]


def get_complex_tasks(
    min_complexity: int = 1,
    task_types: list[str] | None = None,
) -> list[ComplexTask]:
    """Filter complex tasks by complexity and type.

    Args:
        min_complexity: Minimum complexity (1-5).
        task_types: If provided, only return tasks of these types.

    Returns:
        List of ComplexTask objects.
    """
    tasks = [t for t in COMPLEX_TASKS if t.complexity >= min_complexity]
    if task_types:
        tasks = [t for t in tasks if t.task_type in task_types]
    return tasks


def task_to_graph(task: ComplexTask, num_agents: int = 16) -> WorkflowGraph:
    """Convert a complex task to a WorkflowGraph for the GNN predictor.

    Creates a graph with role-based agent nodes (planner, coder, reviewer,
    critic, etc.) and edges representing the dependency flow. The roles
    ensure each agent does different work, so topology actually matters.

    Args:
        task: The complex task.
        num_agents: Number of agent nodes (default 16 to match FLORA-Bench).

    Returns:
        WorkflowGraph with the task's structure.
    """
    from topoflow.graph.protocol import Edge, Node, WorkflowGraph

    # Role-based agents: each has a specific job
    roles = [
        ("planner", "You are a planner. Break down the task into subtasks and create a plan."),
        ("coder", "You are a coder. Implement the solution based on the plan."),
        (
            "reviewer",
            "You are a code reviewer. Review the implementation for bugs and improvements.",
        ),
        ("critic", "You are a critic. Identify weaknesses, edge cases, and potential failures."),
        ("test_writer", "You are a test writer. Write comprehensive tests for the implementation."),
        ("documenter", "You are a documenter. Write documentation for the solution."),
        ("optimizer", "You are an optimizer. Identify and fix performance bottlenecks."),
        ("security_auditor", "You are a security auditor. Identify security vulnerabilities."),
        ("architect", "You are an architect. Design the overall system architecture."),
        ("integrator", "You are an integrator. Combine all components into a working system."),
        ("debugger", "You are a debugger. Find and fix bugs in the implementation."),
        ("refactorer", "You are a refactoring expert. Improve code structure and maintainability."),
        ("performance_tester", "You are a performance tester. Benchmark and profile the solution."),
        ("quality_assurance", "You are a QA engineer. Verify the solution meets all requirements."),
        ("tech_writer", "You are a technical writer. Write user-facing documentation."),
        ("devops", "You are a DevOps engineer. Set up deployment and CI/CD pipelines."),
    ]

    n = min(num_agents, len(roles))
    nodes = []
    for i in range(n):
        role_name, role_prompt = roles[i]
        nodes.append(
            Node(
                node_id=i,
                agent_id=role_name,
                turn_index=i,
                content=role_prompt,
                token_cost=len(role_prompt) / 4,
            )
        )

    # Chain: each role depends on the previous (default topology)
    edges = []
    for i in range(len(nodes) - 1):
        edges.append(Edge(src=i, dst=i + 1, edge_type="dependency"))

    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id=task.task_id,
        task_domain=task.task_type,
        performance=0.0,
        metadata={
            "task": task.description,
            "complexity": task.complexity,
            "task_type": task.task_type,
            "success_criteria": task.success_criteria,
            "roles": [roles[i][0] for i in range(n)],
        },
    )


def get_all_complex_task_graphs(num_agents: int = 16) -> list[WorkflowGraph]:
    """Get WorkflowGraphs for all complex tasks.

    Args:
        num_agents: Number of agent nodes per graph.

    Returns:
        List of WorkflowGraphs.
    """
    return [task_to_graph(t, num_agents) for t in COMPLEX_TASKS]
