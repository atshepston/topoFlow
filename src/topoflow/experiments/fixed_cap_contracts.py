"""Synthetic algorithm contracts for a workflow-discrimination pilot.

These are development families, not MBPP tasks or independent test partitions.
Expected values use exhaustive search; candidate references use dynamic programs.
Public tasks contain complete inputs and never depend on privileged node context.
"""

import itertools
import random

from topoflow.experiments.training_contracts import _assertion


def route_oracle(n, edges, start, goal, fuel, coupons):
    best = None

    def visit(node, remaining, available, paid):
        nonlocal best
        if node == goal:
            best = paid if best is None else min(best, paid)
        for u, v, burn, toll in edges:
            if u == node and burn <= remaining:
                visit(v, remaining - burn, available, paid + toll)
                if available:
                    visit(v, remaining - burn, available - 1, paid + toll // 2)

    visit(start, fuel, coupons, 0)
    return best


def schedule_oracle(durations, deadlines, weights, precedence):
    best = None
    for order in itertools.permutations(range(len(durations))):
        positions = {job: i for i, job in enumerate(order)}
        if any(positions[a] >= positions[b] for a, b in precedence):
            continue
        time = cost = 0
        for job in order:
            time += durations[job]
            cost += weights[job] * max(0, time - deadlines[job])
        best = cost if best is None else min(best, cost)
    return best


def cover_oracle(n, options):
    best = None
    for selection in itertools.product([False, True], repeat=len(options)):
        elements, cost = [], 0
        for chosen, (members, price) in zip(selection, options, strict=True):
            if chosen:
                elements.extend(members)
                cost += price
        if sorted(elements) == list(range(n)):
            best = cost if best is None else min(best, cost)
    return best


ROUTE_REFERENCE = """def route_cost(n, edges, start, goal, fuel, coupons):
    states = {(0, start, 0): 0}
    for used in range(fuel + 1):
        for node in range(n):
            for count in range(coupons + 1):
                cost = states.get((used, node, count))
                if cost is None: continue
                for u, v, burn, toll in edges:
                    if u != node or used + burn > fuel: continue
                    for apply in range(min(1, coupons - count) + 1):
                        key = (used + burn, v, count + apply)
                        price = cost + (toll // 2 if apply else toll)
                        states[key] = min(states.get(key, price), price)
    values = [cost for (_, node, _), cost in states.items() if node == goal]
    return min(values) if values else None
"""

SCHEDULE_REFERENCE = """def tardiness(durations, deadlines, weights, precedence):
    n = len(durations)
    required = [0] * n
    for a, b in precedence: required[b] |= 1 << a
    times = [sum(durations[j] for j in range(n) if mask >> j & 1)
             for mask in range(1 << n)]
    costs = {0: 0}
    for mask in range(1 << n):
        if mask not in costs: continue
        for j in range(n):
            if mask >> j & 1 or required[j] & mask != required[j]: continue
            next_mask = mask | (1 << j)
            cost = costs[mask] + weights[j] * max(0, times[next_mask] - deadlines[j])
            costs[next_mask] = min(costs.get(next_mask, cost), cost)
    return costs.get((1 << n) - 1)
"""

COVER_REFERENCE = """def exact_cover_cost(n, options):
    costs = {0: 0}
    for members, price in options:
        mask = sum(1 << item for item in members)
        updated = dict(costs)
        for covered, cost in costs.items():
            if covered & mask: continue
            key = covered | mask
            updated[key] = min(updated.get(key, cost + price), cost + price)
        costs = updated
    return costs.get((1 << n) - 1)
"""


def contracts():
    rng = random.Random(20261208)
    route_cases = [
        (1, [], 0, 0, 0, 2),
        (2, [], 0, 1, 4, 1),
        (2, [(0, 1, 2, 7)], 0, 1, 2, 1),
        (3, [(0, 1, 1, 9), (1, 2, 1, 1), (0, 2, 3, 0)], 0, 2, 2, 1),
        (3, [(0, 1, 1, 9), (1, 2, 1, 9)], 0, 2, 2, 1),
    ]
    scheduling = [
        ([], [], [], []),
        ([2], [0], [3], []),
        ([2, 1], [0, 0], [1, 10], [(0, 1)]),
        ([2, 1], [0, 0], [1, 10], []),
        ([1, 1], [0, 0], [1, 1], [(0, 1), (1, 0)]),
        ([0, 2], [-2, 9], [3, 0], []),
    ]
    covers = [
        (0, []),
        (2, []),
        (3, [([0, 1], 1), ([1, 2], 1)]),
        (2, [([0, 1], 7), ([0], 2), ([1], 2)]),
        (2, [([0], 9), ([0], 1), ([1], 2)]),
        (1, [([], 0), ([0], 3)]),
    ]
    for _ in range(36):
        n = rng.randrange(2, 5)
        edges = [
            (rng.randrange(n), rng.randrange(n), rng.randrange(1, 4), rng.randrange(12))
            for _ in range(rng.randrange(1, 7))
        ]
        route_cases.append(
            (n, edges, rng.randrange(n), rng.randrange(n), rng.randrange(7), rng.randrange(3))
        )
        n = rng.randrange(1, 7)
        scheduling.append(
            (
                [rng.randrange(4) for _ in range(n)],
                [rng.randrange(-2, 10) for _ in range(n)],
                [rng.randrange(5) for _ in range(n)],
                [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.25],
            )
        )
        n = rng.randrange(1, 7)
        options = [
            (rng.sample(range(n), rng.randrange(n + 1)), rng.randrange(12))
            for _ in range(rng.randrange(1, 10))
        ]
        covers.append((n, options))
    definitions = [
        (
            910001,
            "route_cost",
            "Implement route_cost(n, edges, start, goal, fuel, coupons). Directed edges are "
            "(u,v,fuel_used,toll) tuples. Return the minimum total toll of any walk from start "
            "to goal consuming at most fuel. You may discount at most coupons edge traversals: "
            "a discounted toll is toll//2. Each traversal can use at most one coupon; coupons "
            "are optional. Repeated nodes and parallel edges are allowed. A zero-edge walk "
            "is allowed if start==goal. Return None if no walk is feasible. "
            "1<=n<=8, 0<=fuel<=20, 0<=coupons<=3, 1<=fuel_used<=8, 0<=toll<=100; "
            "at most 24 edges. Return an int or None without mutating inputs.",
            ROUTE_REFERENCE,
            route_cases,
            route_oracle,
            {
                "ignore_coupons": ROUTE_REFERENCE.replace(
                    "states = {(0, start, 0): 0}", "coupons = 0\n    states = {(0, start, 0): 0}"
                ),
                "unlimited_coupons": ROUTE_REFERENCE.replace(
                    "range(min(1, coupons - count) + 1)", "range(2)"
                ).replace("count + apply", "count"),
                "ignore_fuel": ROUTE_REFERENCE.replace(
                    "range(fuel + 1)", "range(fuel + 9)"
                ).replace("used + burn > fuel", "used + burn > fuel + 8"),
            },
        ),
        (
            910002,
            "tardiness",
            "Implement tardiness(durations, deadlines, weights, precedence). Schedule all jobs "
            "on one machine starting at time 0, one at a time without preemption. A job may "
            "start only after all predecessors finish; (a,b) means a must appear before b in "
            "the order even for zero-duration jobs. Minimize sum(weights[j]*max(0,C[j]-"
            "deadlines[j])), where C[j] is completion time. Return the minimum int or None "
            "if no precedence-respecting order exists (cycles/self-dependencies). "
            "Empty jobs return 0. No intentional idle time is needed. At most 12 jobs; "
            "integer durations 0..20, deadlines -20..100, weights 0..20. Arrays have equal "
            "length; precedence uses valid indices and may repeat edges. Do not mutate inputs.",
            SCHEDULE_REFERENCE,
            scheduling,
            schedule_oracle,
            {
                "ignore_precedence": SCHEDULE_REFERENCE.replace(
                    "for a, b in precedence:", "for a, b in []:"
                ),
                "unweighted": SCHEDULE_REFERENCE.replace("weights[j] * max", "1 * max"),
                "completion_cost": SCHEDULE_REFERENCE.replace(
                    "max(0, times[next_mask] - deadlines[j])", "times[next_mask]"
                ),
            },
        ),
        (
            910003,
            "exact_cover_cost",
            "Implement exact_cover_cost(n, options). Universe is integers 0..n-1. Each option "
            "is (members,cost), with members a list of distinct universe elements. Choose "
            "each option at most once so every universe element occurs in exactly one "
            "chosen option; overlaps are forbidden. Minimize the sum of costs and return "
            "an int, or None if impossible. Empty universe costs 0. Empty member lists "
            "and duplicate options are allowed; costs are nonnegative. "
            "0<=n<=15, at most 40 options, costs 0..100. Do not mutate inputs.",
            COVER_REFERENCE,
            covers,
            cover_oracle,
            {
                "allow_overlap": COVER_REFERENCE.replace(
                    "if covered & mask: continue", "if False: continue"
                ),
                "unit_costs": COVER_REFERENCE.replace(
                    "for members, price in options:",
                    "for members, price in options:\n        price = 1",
                ),
                "reuse_first_price": COVER_REFERENCE.replace(
                    "for members, price in options:",
                    "for members, price in options:\n        price = options[0][1]",
                ),
            },
        ),
    ]
    return {
        tid: {
            "task_id": tid,
            "contract_version": "fixed-cap-algorithms-v1",
            "public_task": prompt,
            "code": code,
            "mutants": mutants,
            "test_imports": [],
            "test_list": [_assertion(name, args, oracle(*args), mutation=True) for args in cases],
        }
        for tid, name, prompt, code, cases, oracle, mutants in definitions
    }
