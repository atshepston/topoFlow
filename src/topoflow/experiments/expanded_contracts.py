"""Six additional algorithm families; exhaustive expected outputs, DP references.

All tasks are project-authored development material. No reserved benchmark task,
reference code, or assertion is included in public agent prompts.
"""

import itertools
import random

from topoflow.experiments.training_contracts import _assertion


def matching_oracle(left, right, edges, k):
    candidates = [
        sum(e[2] for e in chosen)
        for chosen in itertools.combinations(edges, k)
        if len({e[0] for e in chosen}) == k and len({e[1] for e in chosen}) == k
    ]
    return max(candidates) if candidates else None


def interval_oracle(jobs, k, budget, cooldown):
    candidates = []
    for chosen in itertools.combinations(jobs, k):
        ordered = sorted(chosen)
        if sum(j[3] for j in chosen) <= budget and all(
            a[1] + cooldown <= b[0] for a, b in zip(ordered, ordered[1:], strict=False)
        ):
            candidates.append(sum(j[2] for j in chosen))
    return max(candidates) if candidates else None


def cycle_oracle(costs, colors):
    candidates = []
    for choices in itertools.product(range(colors), repeat=len(costs)):
        if set(choices) != set(range(colors)):
            continue
        if any(choices[i] == choices[(i + 1) % len(choices)] for i in range(len(choices))):
            continue
        candidates.append(sum(row[c] for row, c in zip(costs, choices, strict=True)))
    return min(candidates) if candidates else None


def tree_oracle(n, edges, root):
    candidates = []
    for chosen in itertools.combinations(edges, n - 1):
        reached = {root}
        for _ in range(n):
            reached.update(v for u, v, _ in chosen if u in reached)
        if len(reached) == n:
            candidates.append(sum(w for _, _, w in chosen))
    return min(candidates) if candidates else None


def feedback_oracle(n, edges, weights):
    cycles = set()

    def walk(start, path):
        for u, v in edges:
            if u != path[-1]:
                continue
            if v == start:
                cycles.add(sum(1 << i for i in path))
            elif v not in path:
                walk(start, path + [v])

    for start in range(n):
        walk(start, [start])
    return min(
        sum(w for i, w in enumerate(weights) if mask >> i & 1)
        for mask in range(1 << n)
        if all(mask & cycle for cycle in cycles)
    )


def bottleneck_oracle(n, edges, start, goal, budget):
    candidates = []

    def visit(node, path, tolls, largest):
        if node == goal:
            candidates.append(largest)
            return
        for u, v, weight, toll in edges:
            if u == node and v not in path and tolls + toll <= budget:
                visit(v, path + [v], tolls + toll, max(largest, weight))

    visit(start, [start], 0, 0)
    return min(candidates) if candidates else None


MATCHING = """def matching_value(left, right, edges, k):
    states = {0: 0}
    for node in range(left):
        updated = dict(states)
        for used, value in states.items():
            for u, v, profit in edges:
                if u == node and not (used >> v & 1) and used.bit_count() < k:
                    key = used | (1 << v)
                    updated[key] = max(updated.get(key, value + profit), value + profit)
        states = updated
    values = [v for used, v in states.items() if used.bit_count() == k]
    return max(values) if values else None
"""
INTERVAL = """def interval_profit(jobs, k, budget, cooldown):
    from bisect import bisect_left
    from functools import lru_cache
    ordered = sorted(jobs)
    starts = [j[0] for j in ordered]
    @lru_cache(None)
    def solve(i, left, money):
        if left == 0: return 0
        if i == len(ordered): return None
        best = solve(i + 1, left, money)
        start, end, profit, cost = ordered[i]
        if cost <= money:
            j = bisect_left(starts, end + cooldown, lo=i + 1)
            tail = solve(j, left - 1, money - cost)
            if tail is not None:
                value = profit + tail
                best = value if best is None else max(best, value)
        return best
    return solve(0, k, budget)
"""
CYCLE = """def cycle_assignment(costs, colors):
    if not costs: return 0 if colors == 0 else None
    if colors == 0 or len(costs) < colors: return None
    answers = []
    for first in range(colors):
        states = {(first, 1 << first): costs[0][first]}
        for row in costs[1:]:
            updated = {}
            for (last, used), cost in states.items():
                for color in range(colors):
                    if color == last: continue
                    key = (color, used | (1 << color))
                    value = cost + row[color]
                    updated[key] = min(updated.get(key, value), value)
            states = updated
        answers += [value for (last, used), value in states.items()
                    if last != first and used == (1 << colors) - 1]
    return min(answers) if answers else None
"""
TREE = """def rooted_tree_cost(n, edges, root):
    states = {1 << root: 0}
    for mask in range(1 << n):
        if mask not in states: continue
        for u, v, price in edges:
            if mask >> u & 1 and not (mask >> v & 1):
                key = mask | (1 << v)
                value = states[mask] + price
                states[key] = min(states.get(key, value), value)
    return states.get((1 << n) - 1)
"""
FEEDBACK = """def feedback_cost(n, edges, weights):
    best = sum(weights)
    for removed in range(1 << n):
        price = sum(w for i, w in enumerate(weights) if removed >> i & 1)
        if price >= best: continue
        active = [i for i in range(n) if not (removed >> i & 1)]
        degree = {i: 0 for i in active}
        for u, v in edges:
            if u in degree and v in degree: degree[v] += 1
        stack = [i for i in active if degree[i] == 0]
        count = 0
        while stack:
            u = stack.pop()
            count += 1
            for a, b in edges:
                if a == u and b in degree:
                    degree[b] -= 1
                    if degree[b] == 0: stack.append(b)
        if count == len(active): best = price
    return best
"""
BOTTLENECK = """def bottleneck_path(n, edges, start, goal, budget):
    from collections import deque
    if start == goal: return 0
    def reachable(limit):
        costs = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for u, v, weight, toll in edges:
                if u != node or weight > limit: continue
                price = costs[node] + toll
                if price <= budget and (v not in costs or price < costs[v]):
                    costs[v] = price
                    (queue.appendleft if toll == 0 else queue.append)(v)
        return goal in costs
    values = sorted({0} | {w for _, _, w, _ in edges})
    if not reachable(values[-1]): return None
    lo, hi = 0, len(values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if reachable(values[mid]): hi = mid
        else: lo = mid + 1
    return values[lo]
"""


def contracts():
    rng = random.Random(20261209)
    matching = [
        (0, 0, [], 0),
        (2, 2, [(0, 0, -3), (1, 1, -4)], 2),
        (2, 2, [(0, 0, 8), (0, 1, 7), (1, 0, 7)], 2),
        (1, 1, [], 1),
        (1, 1, [(0, 0, 1), (0, 0, 9)], 1),
    ]
    intervals = [
        ([], 0, 0, 0),
        ([], 1, 0, 0),
        ([(0, 1, -4, 0)], 1, 0, 0),
        ([(0, 1, 8, 1), (1, 2, 9, 1)], 2, 2, 0),
        ([(0, 1, 8, 1), (1, 2, 9, 1)], 2, 1, 0),
        ([(0, 1, 8, 0), (1, 2, 9, 0)], 2, 0, 1),
    ]
    cycles = [
        ([], 0),
        ([], 2),
        ([[1]], 1),
        ([[1, 9], [9, 1]], 2),
        ([[0, 9], [9, 0], [0, 9]], 2),
        ([[-3, 4], [4, -5]], 2),
        ([[0, 0, 9], [0, 0, 9], [0, 0, 9]], 3),
    ]
    trees = [
        (1, [], 0),
        (2, [(1, 0, 1)], 0),
        (2, [(1, 0, 1)], 1),
        (3, [(0, 1, 5), (0, 2, 5), (1, 2, -4), (2, 1, -4)], 0),
        (3, [(0, 1, 2), (1, 2, 3), (0, 2, 9)], 0),
    ]
    feedback = [
        (0, [], []),
        (2, [], [1, 2]),
        (1, [(0, 0)], [3]),
        (3, [(0, 1), (1, 2), (2, 0)], [5, 1, 4]),
        (4, [(0, 1), (1, 0), (2, 3), (3, 2)], [1, 9, 2, 9]),
        (2, [(0, 1), (1, 0)], [0, 5]),
    ]
    routes = [
        (1, [], 0, 0, 0),
        (2, [], 0, 1, 0),
        (2, [(0, 1, 0, 0)], 0, 1, 0),
        (3, [(0, 2, 9, 0), (0, 1, 3, 1), (1, 2, 4, 0)], 0, 2, 0),
        (3, [(0, 2, 9, 0), (0, 1, 3, 1), (1, 2, 4, 0)], 0, 2, 1),
    ]
    matching.append((10, 10, [(i, i, -1) for i in range(10)], 10))
    cycles.append(([[0, 0, 9] for _ in range(4)], 3))
    trees.append((12, [(i, i + 1, -1) for i in range(11)], 0))
    feedback.append((15, [(i, (i + 1) % 15) for i in range(15)], list(range(1, 16))))
    routes.append((30, [(i, i + 1, i, 0) for i in range(29)], 0, 29, 0))
    for _ in range(40):
        left, right = rng.randrange(1, 5), rng.randrange(1, 5)
        edges = [
            (rng.randrange(left), rng.randrange(right), rng.randrange(-8, 10))
            for _ in range(rng.randrange(1, 9))
        ]
        matching.append((left, right, edges, rng.randrange(5)))
        jobs = []
        for _ in range(rng.randrange(8)):
            start = rng.randrange(9)
            jobs.append(
                (start, start + rng.randrange(1, 5), rng.randrange(-5, 12), rng.randrange(5))
            )
        intervals.append((jobs, rng.randrange(5), rng.randrange(9), rng.randrange(3)))
        colors = rng.randrange(1, 4)
        cycles.append(
            (
                [
                    [rng.randrange(-5, 10) for _ in range(colors)]
                    for _ in range(rng.randrange(1, 7))
                ],
                colors,
            )
        )
        n = rng.randrange(1, 6)
        edges = [
            (rng.randrange(n), rng.randrange(n), rng.randrange(-5, 10))
            for _ in range(rng.randrange(1, 9))
        ]
        trees.append((n, edges, rng.randrange(n)))
        n = rng.randrange(1, 7)
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(1, 9))]
        feedback.append((n, edges, [rng.randrange(7) for _ in range(n)]))
        n = rng.randrange(2, 7)
        edges = [
            (rng.randrange(n), rng.randrange(n), rng.randrange(11), rng.randrange(2))
            for _ in range(rng.randrange(1, 10))
        ]
        routes.append((n, edges, rng.randrange(n), rng.randrange(n), rng.randrange(4)))
    definitions = [
        (
            920001,
            "matching_value",
            MATCHING,
            matching,
            matching_oracle,
            "Implement matching_value(left, right, edges, k). There are left vertices 0..left-1 "
            "and right vertices 0..right-1. Each edge (u,v,profit) is an allowed pair, with "
            "possibly negative integer profit and parallel edges. Choose exactly k edges "
            "with distinct left endpoints and distinct right endpoints, maximizing total profit. "
            "Return an int, or None if impossible. k=0 returns 0. At most 10 vertices per "
            "side, 40 edges, k in 0..10, profits -20..20. Do not mutate inputs.",
            {
                "at_most_k": MATCHING.replace("used.bit_count() == k", "used.bit_count() <= k"),
                "no_negative_profits": MATCHING.replace("value + profit", "value + max(0, profit)"),
            },
        ),
        (
            920002,
            "interval_profit",
            INTERVAL,
            intervals,
            interval_oracle,
            "Implement interval_profit(jobs, k, budget, cooldown). Each job is "
            "(start,end,profit,cost), with integer end>start, signed profit, nonnegative cost. "
            "Choose exactly k different jobs with total cost <=budget. Consecutive chosen "
            "jobs in time order must satisfy earlier.end+cooldown<=later.start. Maximize "
            "total profit. Return an int, or None if impossible; k=0 returns 0. Duplicate "
            "job tuples are distinct jobs but still obey time conflicts. At most 50 jobs, "
            "k in 0..15, budget in 0..200, cooldown in 0..10, profits -20..30. No input mutation.",
            {
                "ignore_budget": INTERVAL.replace(
                    "return solve(0, k, budget)", "return solve(0, k, sum(j[3] for j in jobs))"
                ),
                "ignore_cooldown": INTERVAL.replace("end + cooldown", "end"),
            },
        ),
        (
            920003,
            "cycle_assignment",
            CYCLE,
            cycles,
            cycle_oracle,
            "Implement cycle_assignment(costs, colors). costs is a list of n rows, each "
            "containing colors signed integer assignment costs. Assign one color 0..colors-1 "
            "to every position, using every color at least once. Neighbors must have "
            "different colors, including the last and first position. Minimize total cost. "
            "Return an int or None if impossible. With n=1 the wrap condition is impossible; "
            "with n=0 return 0 only if colors=0, otherwise None. n<=20, colors in 0..6, "
            "costs -20..20. Do not mutate inputs.",
            {
                "omit_wrap": CYCLE.replace("last != first and used", "used"),
                "omit_coverage": CYCLE.replace("and used == (1 << colors) - 1", ""),
            },
        ),
        (
            920004,
            "rooted_tree_cost",
            TREE,
            trees,
            tree_oracle,
            "Implement rooted_tree_cost(n, edges, root). Directed edges are (u,v,cost), "
            "with signed integer costs. Choose exactly n-1 edges so every vertex is reachable "
            "from root using chosen edges; equivalently a directed rooted spanning out-tree. "
            "Minimize the total chosen cost. Return an int, or None if impossible. Self-loops "
            "and parallel edges may occur. n=1 costs 0. 1<=n<=12, at most 30 edges, "
            "costs -20..20. Vertex IDs are 0..n-1 and root is valid. No input mutation.",
            {
                "undirected": TREE.replace(
                    "states = {1 << root: 0}",
                    "edges = edges + [(v,u,w) for u,v,w in edges]\n    states = {1 << root: 0}",
                ),
                "ignore_negative_cost": TREE.replace(
                    "states[mask] + price", "states[mask] + max(price,0)"
                ),
            },
        ),
        (
            920005,
            "feedback_cost",
            FEEDBACK,
            feedback,
            feedback_oracle,
            "Implement feedback_cost(n, edges, weights). Remove a subset of vertices from "
            "a directed graph, deleting all edges incident to removed vertices, so the "
            "remaining graph has no directed cycle. Minimize the sum of weights of removed "
            "vertices. Return an int. Self-loops are cycles; repeated edges are allowed. "
            "n in 0..15, valid vertex IDs 0..n-1, at most 40 edges, weights is length n "
            "with nonnegative integer values 0..20. Empty graph costs 0. No input mutation.",
            {
                "always_zero": "def feedback_cost(n,edges,weights): return 0",
                "remove_everything": "def feedback_cost(n,edges,weights): return sum(weights)",
            },
        ),
        (
            920006,
            "bottleneck_path",
            BOTTLENECK,
            routes,
            bottleneck_oracle,
            "Implement bottleneck_path(n, edges, start, goal, budget). Each directed edge "
            "is (u,v,weight,toll), with nonnegative integer weight and toll either 0 or 1. "
            "Find a path from start to goal with sum of tolls <=budget that minimizes its "
            "largest edge weight. Return that minimum int, or None if impossible. If "
            "start==goal, the empty path returns 0. Parallel edges, self-loops, and zero "
            "weights are allowed. 1<=n<=30, at most 80 edges, budget in 0..10, weights "
            "0..100. IDs and endpoints are valid. Do not mutate inputs.",
            {
                "ignore_budget": BOTTLENECK.replace(
                    "if start == goal: return 0", "budget = n * 2\n    if start == goal: return 0"
                ),
                "strict_threshold": BOTTLENECK.replace("weight > limit", "weight >= limit"),
            },
        ),
    ]
    return {
        tid: dict(
            task_id=tid,
            contract_version="expanded-fixed-cap-algorithms-v1",
            public_task=prompt,
            code=code,
            mutants=mutants,
            test_imports=[],
            test_list=[_assertion(name, args, oracle(*args), mutation=True) for args in cases],
        )
        for tid, name, code, cases, oracle, prompt, mutants in definitions
    }
