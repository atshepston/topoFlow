"""Six new authored families with independent enumeration oracles.

All are development material. Keep every family regardless of LLM outcomes.
Test inputs/references are never supplied to the agents.
"""

import itertools
import random

from topoflow.experiments.training_contracts import _assertion


def alignment_oracle(a, b, mismatch, opening, extension):
    def visit(i, j, previous):
        if i == len(a) and j == len(b):
            return 0
        costs = []
        if i < len(a) and j < len(b):
            costs.append((a[i] != b[j]) * mismatch + visit(i + 1, j + 1, "pair"))
        if i < len(a):
            costs.append(extension + (previous != "delete") * opening + visit(i + 1, j, "delete"))
        if j < len(b):
            costs.append(extension + (previous != "insert") * opening + visit(i, j + 1, "insert"))
        return min(costs)

    return visit(0, 0, "pair")


def chain_oracle(dims, limit):
    if len(dims) < 2:
        return 0

    def trees(left, right):
        if left == right:
            return [(0, dims[left] * dims[left + 1])]
        answers = []
        for split in range(left, right):
            footprint = (
                dims[left] * dims[split + 1]
                + dims[split + 1] * dims[right + 1]
                + dims[left] * dims[right + 1]
            )
            for x, y in itertools.product(trees(left, split), trees(split + 1, right)):
                answers.append(
                    (
                        x[0] + y[0] + dims[left] * dims[split + 1] * dims[right + 1],
                        max(x[1], y[1], footprint),
                    )
                )
        return answers

    values = [cost for cost, peak in trees(0, len(dims) - 2) if peak <= limit]
    return min(values) if values else None


def steiner_oracle(n, edges, terminals):
    if len(set(terminals)) <= 1:
        return 0
    answers = []
    for mask in range(1 << len(edges)):
        chosen = [e for i, e in enumerate(edges) if mask >> i & 1]
        reached = {terminals[0]}
        for _ in range(n):
            for u, v, _ in chosen:
                if u in reached or v in reached:
                    reached.update([u, v])
        if set(terminals) <= reached:
            answers.append(sum(w for _, _, w in chosen))
    return min(answers) if answers else None


def toggle_oracle(n, switches, target):
    answers = []
    for chosen in itertools.product([0, 1], repeat=len(switches)):
        state = price = 0
        for use, (mask, cost) in zip(chosen, switches, strict=True):
            if use:
                state ^= mask
                price += cost
        if state == target:
            answers.append(price)
    return min(answers) if answers else None


def orders_oracle(n, edges, allowed, modulus):
    count = 0
    for order in itertools.permutations(range(n)):
        positions = {node: pos for pos, node in enumerate(order)}
        if all(positions[u] < positions[v] for u, v in edges) and all(
            positions[node] in allowed[node] for node in range(n)
        ):
            count += 1
    return count % modulus


def segmentation_oracle(text, pieces, k):
    answers = []
    for chosen in itertools.product(pieces, repeat=k):
        pattern = "".join(p for p, _ in chosen)
        if len(pattern) == len(text) and all(
            a == "?" or a == b for a, b in zip(pattern, text, strict=True)
        ):
            answers.append(sum(c for _, c in chosen))
    return min(answers) if answers else None


ALIGNMENT = """def affine_alignment(a,b,mismatch,opening,extension):
    from functools import lru_cache
    @lru_cache(None)
    def solve(i,j,state):
        if i==0 and j==0: return 0 if state==0 else float('inf')
        if state==0:
            if not i or not j: return float('inf')
            return min(solve(i-1,j-1,s) for s in range(3))+(a[i-1]!=b[j-1])*mismatch
        if state==1:
            if not i: return float('inf')
            return min(solve(i-1,j,s)+(0 if s==1 else opening) for s in range(3))+extension
        if not j: return float('inf')
        return min(solve(i,j-1,s)+(0 if s==2 else opening) for s in range(3))+extension
    return min(solve(len(a),len(b),s) for s in range(3))
"""
CHAIN = """def constrained_chain(dims,limit):
    n=len(dims)-1
    if n<=0: return 0
    dp={}
    for i in range(n): dp[i,i]=0 if dims[i]*dims[i+1]<=limit else None
    for size in range(2,n+1):
        for i in range(n-size+1):
            j=i+size-1; values=[]
            for k in range(i,j):
                footprint=dims[i]*dims[k+1]+dims[k+1]*dims[j+1]+dims[i]*dims[j+1]
                if footprint<=limit and dp[i,k] is not None and dp[k+1,j] is not None:
                    values.append(dp[i,k]+dp[k+1,j]+dims[i]*dims[k+1]*dims[j+1])
            dp[i,j]=min(values) if values else None
    return dp[0,n-1]
"""
STEINER = """def steiner_cost(n,edges,terminals):
    required=sum(1<<v for v in set(terminals))
    if len(set(terminals))<=1: return 0
    best=None
    for mask in range(1<<n):
        if mask & required != required: continue
        vertices=[v for v in range(n) if mask>>v&1]; parent=list(range(n))
        def find(u):
            while parent[u]!=u:
                parent[u]=parent[parent[u]]; u=parent[u]
            return u
        total=used=0
        for u,v,w in sorted(edges,key=lambda e:e[2]):
            if not(mask>>u&1 and mask>>v&1): continue
            a,b=find(u),find(v)
            if a!=b: parent[a]=b; total+=w; used+=1
        if used==len(vertices)-1: best=total if best is None else min(best,total)
    return best
"""
TOGGLE = """def toggle_cost(n,switches,target):
    dp={0:0}
    for mask,cost in switches:
        updated=dict(dp)
        for state,value in dp.items():
            key=state^mask; candidate=value+cost
            updated[key]=min(updated.get(key,candidate),candidate)
        dp=updated
    return dp.get(target)
"""
ORDERS = """def constrained_orders(n,edges,allowed,modulus):
    need=[0]*n
    for u,v in edges: need[v]|=1<<u
    dp=[0]*(1<<n); dp[0]=1%modulus
    for mask in range(1<<n):
        position=mask.bit_count()
        for node in range(n):
            if not(mask>>node&1) and mask & need[node] == need[node] and position in allowed[node]:
                key=mask|1<<node; dp[key]=(dp[key]+dp[mask])%modulus
    return dp[-1]
"""
SEGMENTATION = """def segmentation_cost(text,pieces,k):
    from functools import lru_cache
    @lru_cache(None)
    def solve(position,left):
        if not left: return 0 if position==len(text) else None
        values=[]
        for pattern,cost in pieces:
            end=position+len(pattern)
            if end<=len(text) and all(p=='?' or p==c for p,c in zip(pattern,text[position:end])):
                tail=solve(end,left-1)
                if tail is not None: values.append(cost+tail)
        return min(values) if values else None
    return solve(0,k)
"""


def contracts():
    rng = random.Random(20261212)
    alignment = [("", "aaa", 5, 4, 1), ("a", "b", 9, 1, 1), ("", "", 2, 3, 4)]
    chains = [
        ([], 0),
        ([2], 0),
        ([2, 3], 5),
        ([2, 3], 6),
        ([2, 3, 4], 25),
        ([2, 3, 4], 26),
        ([2, 9, 2, 9], 100),
    ]
    steiners = [
        (3, [(0, 1, 1), (1, 2, 1), (0, 2, 9)], [0, 2]),
        (2, [], [0, 1]),
        (0, [], []),
        (2, [(0, 1, 3)], [1, 1]),
    ]
    toggles = [
        (0, [(0, -3)], 0),
        (1, [], 1),
        (1, [(1, -3), (1, -4)], 0),
        (2, [(1, 1), (2, 1), (3, 9)], 3),
    ]
    orders = [
        (0, [], [], 5),
        (2, [(0, 1), (0, 1)], [[1], [0]], 7),
        (1, [(0, 0)], [[0]], 3),
        (3, [], [[0, 1, 2]] * 3, 5),
    ]
    segments = [
        ("", [], 0),
        ("a", [("?", 3)], 1),
        ("aa", [("a", -2), ("aa", 5)], 2),
        ("a", [("a", 0)], 2),
        ("", [("a", -3)], 1),
    ]
    for _ in range(40):
        alignment.append(
            (
                "".join(rng.choices("ab", k=rng.randrange(5))),
                "".join(rng.choices("ab", k=rng.randrange(5))),
                rng.randrange(7),
                rng.randrange(6),
                rng.randrange(5),
            )
        )
        chains.append(
            ([rng.randrange(1, 8) for _ in range(rng.randrange(2, 8))], rng.randrange(1, 150))
        )
        n = rng.randrange(2, 6)
        steiners.append(
            (
                n,
                [
                    (rng.randrange(n), rng.randrange(n), rng.randrange(8))
                    for _ in range(rng.randrange(9))
                ],
                rng.sample(range(n), rng.randrange(n + 1)),
            )
        )
        n = rng.randrange(1, 6)
        toggles.append(
            (
                n,
                [(rng.randrange(1 << n), rng.randrange(-5, 9)) for _ in range(rng.randrange(9))],
                rng.randrange(1 << n),
            )
        )
        n = rng.randrange(1, 7)
        orders.append(
            (
                n,
                [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(8))],
                [[p for p in range(n) if rng.random() < 0.8] for _ in range(n)],
                rng.randrange(1, 15),
            )
        )
        pieces = [
            ("".join(rng.choices("ab?", k=rng.randrange(1, 4))), rng.randrange(-4, 8))
            for _ in range(rng.randrange(1, 6))
        ]
        segments.append(("".join(rng.choices("ab", k=rng.randrange(6))), pieces, rng.randrange(5)))
    definitions = [
        (
            930001,
            "affine_alignment",
            ALIGNMENT,
            alignment,
            alignment_oracle,
            "Implement affine_alignment(a,b,mismatch,opening,extension), the minimum alignment "
            "cost of two strings over a,b. An alignment consists of paired characters (cost 0 "
            "if equal, mismatch otherwise), deletions from a, and insertions from b. A maximal "
            "run of L consecutive deletions costs opening+L*extension; a maximal run of L "
            "insertions costs the same. Switching between deletion and insertion opens a new "
            "run; paired characters end a run. Runs at either end are charged normally. "
            "All costs are nonnegative integers <=20; string lengths <=30. Return an int.",
            {
                "no_opening": ALIGNMENT.replace("else opening", "else 0"),
                "free_terminal_gaps": (
                    "def affine_alignment(a,b,mismatch,opening,extension): return 0"
                ),
            },
        ),
        (
            930002,
            "constrained_chain",
            CHAIN,
            chains,
            chain_oracle,
            "Implement constrained_chain(dims,limit). Matrix i has dims[i] rows and dims[i+1] "
            "columns. Parenthesize the chain without reordering, minimizing scalar multiplication "
            "count. Multiplying an a-by-b result with a b-by-c result costs a*b*c operations "
            "and has local footprint a*b+b*c+a*c, which must be <=limit. Each leaf matrix must "
            "also have size <=limit. Only these local footprint constraints apply, not storage "
            "of other subtrees or traversal order. Return minimum operations as int, or None "
            "if impossible. Zero matrices (len(dims)<=1) return 0. Positive dimensions <=30, "
            "at most 20 matrices, nonnegative integer limit<=100000. Do not mutate inputs.",
            {
                "ignore_limit": CHAIN.replace("n=len(dims)-1", "limit=10**20\n    n=len(dims)-1"),
                "strict_limit": CHAIN.replace("<=limit", "<limit"),
            },
        ),
        (
            930003,
            "steiner_cost",
            STEINER,
            steiners,
            steiner_oracle,
            "Implement steiner_cost(n,edges,terminals). Undirected edges (u,v,cost) have "
            "nonnegative integer costs. Select a subset of edges connecting every terminal "
            "in one component, minimizing total selected cost. Other vertices may be used as "
            "Steiner vertices; they need not all be connected. Parallel edges and self-loops "
            "are allowed; terminals may repeat. Return int, or None if impossible. At most "
            "one distinct terminal returns 0, even if isolated. n in 0..12, at most 30 edges, "
            "valid vertex IDs, costs<=30. Do not mutate inputs.",
            {
                "force_spanning": STEINER.replace(
                    "required=sum(1<<v for v in set(terminals))", "required=(1<<n)-1"
                ),
                "no_steiner_vertices": STEINER.replace(
                    "if mask & required != required:", "if mask != required:"
                ),
            },
        ),
        (
            930004,
            "toggle_cost",
            TOGGLE,
            toggles,
            toggle_oracle,
            "Implement toggle_cost(n,switches,target). Start with n zero bits. Each switch "
            "(mask,cost) XORs the state with mask and can be used at most once. Choose a subset "
            "whose XOR is target, minimizing total signed cost. Negative-cost and zero-mask "
            "switches are allowed, and duplicate entries are distinct available switches. "
            "Return int or None if impossible. n in 0..12, <=30 switches, masks/target in "
            "0..2**n-1, costs -20..20. The empty subset is allowed. Do not mutate inputs.",
            {
                "drop_negative": TOGGLE.replace(
                    "candidate=value+cost", "candidate=value+max(cost,0)"
                ),
                "or_instead_of_xor": TOGGLE.replace("key=state^mask", "key=state|mask"),
            },
        ),
        (
            930005,
            "constrained_orders",
            ORDERS,
            orders,
            orders_oracle,
            "Implement constrained_orders(n,edges,allowed,modulus). Count permutations of "
            "vertices 0..n-1 such that for every directed edge (u,v), u appears strictly "
            "before v, and vertex v appears only at a zero-based position listed in allowed[v]. "
            "Return the count modulo modulus. Cycles including self-loops give 0; duplicate "
            "edges impose the same constraint once. For n=0 the empty permutation counts once "
            "modulo modulus. n<=18, <=50 edges, allowed is a length-n list of position lists "
            "with entries in 0..n-1, modulus in 1..100003. Do not mutate inputs.",
            {
                "ignore_positions": ORDERS.replace("and position in allowed[node]", ""),
                "ignore_modulus": ORDERS.replace("need=[0]*n", "modulus=10**30\n    need=[0]*n"),
            },
        ),
        (
            930006,
            "segmentation_cost",
            SEGMENTATION,
            segments,
            segmentation_oracle,
            "Implement segmentation_cost(text,pieces,k). text contains only a,b. Each piece "
            "is (pattern,cost), where a nonempty pattern contains a,b,? and ? matches exactly "
            "one character. Concatenate exactly k patterns to match all of text, without "
            "overlap or gaps; each piece can be reused any number of times. Minimize summed "
            "signed cost, returning int or None if impossible. Duplicate entries are allowed. "
            "k=0 returns 0 only for empty text. len(text)<=50, <=20 pieces, patterns length "
            "1..10, costs -20..20, k in 0..20. Do not mutate inputs.",
            {
                "literal_question_mark": SEGMENTATION.replace("p=='?' or p==c", "p==c"),
                "at_most_k": SEGMENTATION.replace(
                    "if not left: return", "if not left: return"
                ).replace(
                    "return solve(0,k)",
                    "return min((v for j in range(k+1) "
                    "if (v:=solve(0,j)) is not None),default=None)",
                ),
            },
        ),
    ]
    return {
        tid: dict(
            task_id=tid,
            contract_version="diverse-fixed-cap-algorithms-v1",
            public_task=prompt,
            code=code,
            mutants=mutants,
            test_imports=[],
            test_list=[_assertion(name, args, oracle(*args), mutation=True) for args in cases],
        )
        for tid, name, code, cases, oracle, prompt, mutants in definitions
    }
