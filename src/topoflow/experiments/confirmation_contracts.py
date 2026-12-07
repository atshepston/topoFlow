"""New authored confirmation families, never used to train the frozen selectors."""

import itertools
import random
from fractions import Fraction
from functools import lru_cache

from topoflow.experiments.training_contracts import _assertion


def flow_oracle(n, edges, source, sink, amount):
    answers = []
    for values in itertools.product(*(range(cap + 1) for _, _, cap, _ in edges)):
        balance = [0] * n
        for f, (u, v, _, _) in zip(values, edges, strict=True):
            balance[u] += f
            balance[v] -= f
        expected = [0] * n
        expected[source], expected[sink] = amount, -amount
        if balance == expected:
            answers.append(sum(f * e[3] for f, e in zip(values, edges, strict=True)))
    return min(answers) if answers else None


def quorum_oracle(weights, probabilities, threshold):
    result = Fraction(0)
    for bits in itertools.product([0, 1], repeat=len(weights)):
        if sum(w * b for w, b in zip(weights, bits, strict=True)) < threshold:
            continue
        value = Fraction(1)
        for bit, (a, b) in zip(bits, probabilities, strict=True):
            p = Fraction(a, b)
            value *= p if bit else 1 - p
        result += value
    return result.numerator, result.denominator


def game_oracle(n, edges):
    successors = [set(v for u, v in edges if u == node) for node in range(n)]

    @lru_cache(None)
    def minimax(node, depth):
        if not successors[node]:
            return -1
        if depth == 0:
            return 0
        return max(-minimax(v, depth - 1) for v in successors[node])

    return [minimax(v, 2 * n + 1) for v in range(n)]


def crossing_oracle(left, right, edges):
    best = None
    for order in itertools.permutations(range(right)):
        position = {v: i for i, v in enumerate(order)}
        value = sum(
            w * z for u, v, w in edges for a, b, z in edges if u < a and position[v] > position[b]
        )
        best = value if best is None else min(best, value)
    return best


def superstring_oracle(strings):
    if not strings:
        return 0
    for size in range(max(map(len, strings)), sum(map(len, strings)) + 1):
        for chars in itertools.product("ab", repeat=size):
            text = "".join(chars)
            if all(s in text for s in strings):
                return size
    raise AssertionError("Concatenation is always a superstring")


def partition_oracle(n, edges, weights, k):
    answers = []
    for removed in itertools.combinations(range(len(edges)), k - 1):
        parent = list(range(n))

        def find(u, links=parent):
            while links[u] != u:
                u = links[u]
            return u

        for i, (u, v) in enumerate(edges):
            if i not in removed:
                parent[find(u)] = find(v)
        components = {}
        for v, w in enumerate(weights):
            components[find(v)] = components.get(find(v), 0) + w
        if len(components) == k:
            answers.append(max(components.values()))
    return min(answers)


FLOW = """def exact_flow_cost(n,edges,source,sink,amount):
    states={(0,)*n:0}
    for u,v,cap,cost in edges:
        updated={}
        for balance,value in states.items():
            for f in range(cap+1):
                b=list(balance); b[u]+=f; b[v]-=f; b=tuple(b)
                price=value+f*cost
                updated[b]=min(updated.get(b,price),price)
        states=updated
    target=[0]*n; target[source]=amount; target[sink]=-amount
    return states.get(tuple(target))
"""
QUORUM = """def quorum_probability(weights,probabilities,threshold):
    from fractions import Fraction
    dp={0:Fraction(1)}
    for weight,(a,b) in zip(weights,probabilities):
        p=Fraction(a,b); updated={}
        for total,chance in dp.items():
            updated[total]=updated.get(total,0)+chance*(1-p)
            key=total+weight; updated[key]=updated.get(key,0)+chance*p
        dp=updated
    value=sum((p for total,p in dp.items() if total>=threshold),Fraction(0))
    return value.numerator,value.denominator
"""
GAME = """def game_outcomes(n,edges):
    from collections import deque
    successors=[set() for _ in range(n)]; previous=[set() for _ in range(n)]
    for u,v in edges: successors[u].add(v); previous[v].add(u)
    remaining=[len(row) for row in successors]; result=[0]*n
    queue=deque()
    for u in range(n):
        if not remaining[u]: result[u]=-1; queue.append(u)
    while queue:
        u=queue.popleft()
        for v in previous[u]:
            if result[v]: continue
            if result[u]==-1: result[v]=1; queue.append(v)
            else:
                remaining[v]-=1
                if remaining[v]==0: result[v]=-1; queue.append(v)
    return result
"""
CROSSING = """def crossing_cost(left,right,edges):
    pair=[[0]*right for _ in range(right)]
    for u,a,w in edges:
        for v,b,z in edges:
            if a!=b and u>v: pair[a][b]+=w*z
    dp=[None]*(1<<right); dp[0]=0
    for mask in range(1<<right):
        if dp[mask] is None: continue
        for b in range(right):
            if mask>>b&1: continue
            key=mask|1<<b; value=dp[mask]+sum(pair[a][b] for a in range(right) if mask>>a&1)
            dp[key]=value if dp[key] is None else min(dp[key],value)
    return dp[-1]
"""
SUPERSTRING = """def superstring_length(strings):
    unique=sorted(set(strings))
    words=[s for s in unique if not any(s!=t and s in t for t in unique)]
    if not words:return 0
    n=len(words); overlap={}
    for i,a in enumerate(words):
        for j,b in enumerate(words):
            overlap[i,j]=max(k for k in range(min(len(a),len(b))+1) if a.endswith(b[:k]))
    dp={(1<<i,i):len(s) for i,s in enumerate(words)}
    for mask in range(1<<n):
        for last in range(n):
            if (mask,last) not in dp:continue
            for j in range(n):
                if mask>>j&1:continue
                key=mask|1<<j,j; value=dp[mask,last]+len(words[j])-overlap[last,j]
                dp[key]=min(dp.get(key,value),value)
    return min(value for (mask,last),value in dp.items() if mask==(1<<n)-1)
"""
PARTITION = """def tree_partition(n,edges,weights,k):
    adjacent=[[] for _ in range(n)]
    for u,v in edges:adjacent[u].append(v);adjacent[v].append(u)
    def solve(node,parent):
        states={(weights[node],0):0}
        for child in adjacent[node]:
            if child==parent:continue
            other=solve(child,node); updated={}
            for (open_a,count_a),closed_a in states.items():
                for (open_b,count_b),closed_b in other.items():
                    for key,value in [((open_a+open_b,count_a+count_b),max(closed_a,closed_b)),
                                      ((open_a,count_a+count_b+1),max(closed_a,closed_b,open_b))]:
                        if key[1]<k:updated[key]=min(updated.get(key,value),value)
            states=updated
        return states
    return min(max(opened,closed) for (opened,count),closed in solve(0,-1).items() if count==k-1)
"""


def contracts():
    rng = random.Random(20261216)
    flows = [
        (2, [], 0, 1, 0),
        (2, [], 0, 1, 1),
        (2, [(0, 1, 1, -3), (1, 0, 1, -4)], 0, 1, 0),
        (2, [(0, 1, 1, 2), (0, 1, 2, 5)], 0, 1, 2),
        (2, [(0, 0, 2, -4)], 0, 1, 0),
    ]
    quorums = [
        ([], [], 0),
        ([], [], 1),
        ([1, 1], [(1, 2), (1, 2)], 1),
        ([0], [(1, 2)], 0),
        ([2], [(2, 4)], 2),
    ]
    games = [
        (0, []),
        (1, []),
        (1, [(0, 0)]),
        (3, [(0, 1), (1, 2)]),
        (3, [(0, 0), (0, 1), (1, 2)]),
        (2, [(0, 1), (0, 1)]),
    ]
    crossings = [
        (0, 0, []),
        (2, 2, [(0, 0, 1), (1, 1, 2)]),
        (2, 2, [(0, 0, 2), (0, 1, 3), (1, 0, 5), (1, 1, 7)]),
        (3, 3, [(0, 0, 1), (2, 2, 1), (0, 2, 1), (2, 0, 1)]),
    ]
    superstrings = [
        ([],),
        ([""],),
        (["a", "a"],),
        (["a", "bab"],),
        (["ab", "ba"],),
        (["aab", "aba", "baa"],),
    ]
    partitions = [
        (1, [], [0], 1),
        (3, [(0, 1), (1, 2)], [1, 9, 1], 2),
        (4, [(0, 1), (0, 2), (0, 3)], [1, 2, 3, 4], 3),
    ]
    for _ in range(40):
        n = rng.randrange(2, 5)
        flows.append(
            (
                n,
                [
                    (rng.randrange(n), rng.randrange(n), rng.randrange(3), rng.randrange(-5, 8))
                    for _ in range(rng.randrange(8))
                ],
                0,
                n - 1,
                rng.randrange(4),
            )
        )
        n = rng.randrange(7)
        probabilities = []
        for _ in range(n):
            b = rng.randrange(1, 7)
            probabilities.append((rng.randrange(b + 1), b))
        quorums.append(([rng.randrange(5) for _ in range(n)], probabilities, rng.randrange(12)))
        n = rng.randrange(1, 7)
        games.append((n, [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(10))]))
        left, right = rng.randrange(1, 5), rng.randrange(1, 6)
        crossings.append(
            (
                left,
                right,
                [
                    (rng.randrange(left), rng.randrange(right), rng.randrange(5))
                    for _ in range(rng.randrange(9))
                ],
            )
        )
        superstrings.append(
            (["".join(rng.choices("ab", k=rng.randrange(4))) for _ in range(rng.randrange(4))],)
        )
        n = rng.randrange(1, 8)
        partitions.append(
            (
                n,
                [(v, rng.randrange(v)) for v in range(1, n)],
                [rng.randrange(9) for _ in range(n)],
                rng.randrange(1, n + 1),
            )
        )
    definitions = [
        (
            940001,
            "exact_flow_cost",
            FLOW,
            flows,
            flow_oracle,
            "Implement exact_flow_cost(n,edges,source,sink,amount). Each directed edge "
            "(u,v,capacity,cost) carries integer flow between 0 and capacity inclusive. "
            "At each vertex require outgoing flow minus incoming flow to equal amount at "
            "source, -amount at sink, and 0 elsewhere. Minimize total flow*cost. Costs may "
            "be negative; extra circulations, negative cycles, self-loops and parallel edges "
            "are allowed and must be considered, even when amount=0. Return int, or None if "
            "impossible. 2<=n<=6, distinct valid source/sink, <=12 edges, capacities 0..2, "
            "costs -10..10, amount 0..4. Do not mutate inputs.",
            {
                "clip_negative": FLOW.replace("price=value+f*cost", "price=value+f*max(cost,0)"),
                "zero_flow_cost_zero": FLOW.replace(
                    "states={(0,)*n:0}", "if amount==0:return 0\n    states={(0,)*n:0}"
                ),
            },
        ),
        (
            940002,
            "quorum_probability",
            QUORUM,
            quorums,
            quorum_oracle,
            "Implement quorum_probability(weights,probabilities,threshold). Each voter "
            "independently "
            "votes yes with probability a/b from the corresponding (a,b) pair. Compute the "
            "probability that the sum of weights of yes voters is >=threshold. Return a pair "
            "(numerator,denominator) of Python ints in lowest terms, denominator positive; "
            "zero is (0,1). Voters with weight 0 remain independent. Empty lists are allowed. "
            "n<=15, weights 0..10, 0<=a<=b<=20, threshold 0..150. Do not mutate inputs.",
            {
                "strict_quorum": QUORUM.replace("total>=threshold", "total>threshold"),
                "unreduced_result": QUORUM.replace(
                    "return value.numerator,value.denominator",
                    "return 2*value.numerator,2*value.denominator",
                ),
            },
        ),
        (
            940003,
            "game_outcomes",
            GAME,
            games,
            game_oracle,
            "Implement game_outcomes(n,edges) for an impartial directed-graph game. Two players "
            "alternate moving a token along one outgoing edge. A player with no legal move loses; "
            "an infinite play is a draw. Both players prefer winning over drawing over losing. "
            "Return a length-n list: 1 if the player to move can force a win from that vertex, "
            "-1 if that player must lose under optimal play, 0 for a draw. Self-loops "
            "and duplicate "
            "edges are allowed; duplicates do not change possible moves. n in 0..30, <=100 edges, "
            "valid vertex IDs 0..n-1. Do not mutate inputs.",
            {
                "draws_are_losses": GAME.replace(
                    "return result", "return [-1 if r==0 else r for r in result]"
                ),
                "all_draws": "def game_outcomes(n,edges): return [0]*n",
            },
        ),
        (
            940004,
            "crossing_cost",
            CROSSING,
            crossings,
            crossing_oracle,
            "Implement crossing_cost(left,right,edges). Vertices 0..left-1 appear in this fixed "
            "order on one side. Choose an ordering of vertices 0..right-1 on the other side. "
            "Edges (u,v,w) join the two sides. A pair of edge entries crosses only if their left "
            "endpoints are strictly ordered and their right endpoints occur in the opposite "
            "strict order. Each crossing contributes the product of the two weights; shared "
            "endpoints do not cross. Parallel entries are separate edges. Return the minimum "
            "total crossing cost as int. left in 0..10, right in 0..10, <=30 edges with valid "
            "endpoints, nonnegative weights <=10. Empty cases cost 0. Do not mutate inputs.",
            {
                "ignore_weights": CROSSING.replace("pair[a][b]+=w*z", "pair[a][b]+=1"),
                "always_zero": "def crossing_cost(left,right,edges): return 0",
            },
        ),
        (
            940005,
            "superstring_length",
            SUPERSTRING,
            superstrings,
            superstring_oracle,
            "Implement superstring_length(strings). Return the minimum length of a string "
            "containing every given string as a contiguous substring. Strings contain only a,b; "
            "duplicates, empty strings and strings contained in others are allowed. You may "
            "reorder the inputs conceptually, but do not mutate the list. An empty list returns "
            "0. There are at most 8 strings, each length <=10. Return a Python int.",
            {
                "sum_lengths": "def superstring_length(strings): return sum(map(len,strings))",
                "largest_only": (
                    "def superstring_length(strings): return max(map(len,strings),default=0)"
                ),
            },
        ),
        (
            940006,
            "tree_partition",
            PARTITION,
            partitions,
            partition_oracle,
            "Implement tree_partition(n,edges,weights,k). edges describes a valid undirected "
            "tree on vertices 0..n-1. Remove exactly k-1 edges to create exactly k nonempty "
            "connected components. Minimize the largest component's sum of vertex weights, "
            "and return that minimum as int. Zero weights are allowed. 1<=n<=12, 1<=k<=n, "
            "edges is a list of n-1 pairs with no self-loops or duplicates, weights has length "
            "n with integers 0..20. Do not mutate inputs.",
            {
                "total_weight": "def tree_partition(n,edges,weights,k): return sum(weights)",
                "largest_vertex": "def tree_partition(n,edges,weights,k): return max(weights)",
            },
        ),
    ]
    return {
        tid: dict(
            task_id=tid,
            contract_version="independent-confirmation-algorithms-v1",
            public_task=prompt,
            code=code,
            mutants=mutants,
            test_imports=[],
            test_list=[_assertion(name, args, oracle(*args), mutation=True) for args in cases],
        )
        for tid, name, code, cases, oracle, prompt, mutants in definitions
    }
