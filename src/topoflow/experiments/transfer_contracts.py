"""Pre-inference, independently checked contracts for six unused MBPP task IDs.

These explicitly versioned extensions are not the original MBPP grading rules.
Expected values use exhaustive definitions; executable references use different
algorithms. Neither references nor assertions are sent to workflow agents.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random

TASK_IDS = (239, 245, 291, 407, 408, 463)


def _bitonic(a):
    if not a:
        return 0
    best = -math.inf
    for mask in range(1, 1 << len(a)):
        values = [v for i, v in enumerate(a) if mask & (1 << i)]
        if any(
            all(values[i] < values[i + 1] for i in range(peak))
            and all(values[i] > values[i + 1] for i in range(peak, len(values) - 1))
            for peak in range(len(values))
        ):
            best = max(best, sum(values))
    return best


def _next_number(n):
    values = {int("".join(p)) for p in itertools.permutations(str(n))}
    return min((v for v in values if v > n), default=False)


def _pairs_heap(a, b, k):
    heap = [(x + b[0], x, b[0], i, 0) for i, x in enumerate(a)] if b else []
    heapq.heapify(heap)
    result = []
    while heap and len(result) < k:
        _, x, y, i, j = heapq.heappop(heap)
        result.append((x, y))
        if j + 1 < len(b):
            heapq.heappush(heap, (x + b[j + 1], x, b[j + 1], i, j + 1))
    return result


def _assertion(name, args, expected, *, mutation=False, false_identity=False):
    call = f"{name}(*args)"
    check = (
        "result is False"
        if false_identity
        else f"type(result) is {type(expected).__name__} and result == {expected!r}"
    )
    code = (
        f"import copy\nargs = {args!r}\nbefore = copy.deepcopy(args)\n"
        f"result = {call}\nassert {check}"
    )
    if mutation:
        code += "\nassert args == before"
    return code


def fixtures():
    rng = random.Random(20261205)
    arrays = [
        [],
        [-5],
        [0],
        [2, 2, 2],
        [1, 3, 2],
        [-3, -2, -1],
        [3, 2, 1],
        [1, 4, 2, 3, 1],
        [5, -8, 6],
        [-2, -3, 0, -2, -4],
    ]
    arrays += [[rng.randint(-5, 6) for _ in range(rng.randint(1, 9))] for _ in range(28)]
    definitions = {
        239: {
            "name": "get_total_number_of_sequences",
            "interface": "get_total_number_of_sequences(m, n)",
            "prompt": "Count sequences of length n of positive integers at most m, with each "
            "element after the first at least twice its predecessor. Return the exact "
            "integer count. Inputs are integers 0 <= m <= 30 and 0 <= n <= 6. "
            "The empty sequence counts once (n=0, including m=0); m=0,n>0 gives zero.",
            "code": "def get_total_number_of_sequences(m, n):\n"
            "    table = [[0] * (n + 1) for _ in range(m + 1)]\n"
            "    for i in range(m + 1):\n"
            "        table[i][0] = 1\n"
            "        for j in range(1, n + 1):\n"
            "            table[i][j] = table[i-1][j] + table[i//2][j-1] if i else 0\n"
            "    return table[m][n]\n",
            "cases": [
                (
                    (m, n),
                    sum(
                        all(v[i + 1] >= 2 * v[i] for i in range(n - 1))
                        for v in itertools.combinations(range(1, m + 1), n)
                    ),
                )
                for m in range(13)
                for n in range(5)
            ],
            "mutants": {
                "empty_sequence": "def get_total_number_of_sequences(m,n): return 0",
                "unconstrained": "import math\ndef get_total_number_of_sequences(m,n):\n"
                "    return math.comb(m,n) if m>=n else 0",
            },
        },
        245: {
            "name": "max_sum",
            "interface": "max_sum(arr)",
            "prompt": "Return the maximum sum of a nonempty bitonic subsequence of arr. "
            "A subsequence preserves index order; it must strictly increase up to "
            "a peak and then strictly decrease. Either phase may have length zero, "
            "so strictly monotone subsequences and single elements are allowed. "
            "Equal values cannot be adjacent in the chosen subsequence. Empty input "
            "returns 0; otherwise negative answers are allowed. arr has at most 12 "
            "integers in [-20,20]. Do not mutate arr. Return an int.",
            "code": "def max_sum(arr):\n"
            "    if not arr: return 0\n"
            "    inc, dec = arr[:], arr[:]\n"
            "    for i in range(len(arr)):\n"
            "        for j in range(i):\n"
            "            if arr[j] < arr[i]: inc[i] = max(inc[i], inc[j]+arr[i])\n"
            "    for i in range(len(arr)-1,-1,-1):\n"
            "        for j in range(i+1,len(arr)):\n"
            "            if arr[j] < arr[i]: dec[i] = max(dec[i], dec[j]+arr[i])\n"
            "    return max(inc[i]+dec[i]-arr[i] for i in range(len(arr)))\n",
            "cases": [((a,), _bitonic(a)) for a in arrays],
            "mutants": {
                "allow_empty": "def max_sum(arr): return max([0]+arr)",
                "ignore_order": "def max_sum(arr): return sum(x for x in arr if x>0)",
            },
        },
        291: {
            "name": "count_no_of_ways",
            "interface": "count_no_of_ways(n, k)",
            "prompt": "Count color assignments to n ordered fence posts using k distinct "
            "colors such that no three consecutive posts have the same color. "
            "Return the exact integer count without a modulus. Inputs are integers "
            "0 <= n <= 6, 0 <= k <= 4. The empty fence has one assignment (n=0, "
            "even if k=0); a nonempty fence with k=0 has zero assignments.",
            "code": "def count_no_of_ways(n,k):\n"
            "    if n == 0: return 1\n"
            "    same, diff = 0, k\n"
            "    for _ in range(1,n): same, diff = diff, (same+diff)*(k-1)\n"
            "    return same+diff\n",
            "cases": [
                (
                    (n, k),
                    sum(
                        all(not (v[i] == v[i + 1] == v[i + 2]) for i in range(n - 2))
                        for v in itertools.product(range(k), repeat=n)
                    ),
                )
                for n in range(7)
                for k in range(5)
            ],
            "mutants": {
                "unconstrained": "def count_no_of_ways(n,k): return k**n",
                "no_adjacent_equal": "def count_no_of_ways(n,k):\n"
                "    return 1 if n==0 else k*(k-1)**(n-1)",
            },
        },
        407: {
            "name": "rearrange_bigger",
            "interface": "rearrange_bigger(n)",
            "prompt": "Given a nonnegative integer n with at most seven decimal digits, "
            "return the smallest integer strictly greater than n obtainable by "
            "permuting exactly its decimal digits, preserving repeated-digit counts. "
            "Leading zeros cannot create extra digits. Return the boolean False "
            "if no larger arrangement exists; otherwise return an int (not bool).",
            "code": "def rearrange_bigger(n):\n"
            "    a=list(str(n)); i=len(a)-2\n"
            "    while i>=0 and a[i]>=a[i+1]: i-=1\n"
            "    if i<0: return False\n"
            "    j=len(a)-1\n"
            "    while a[j]<=a[i]: j-=1\n"
            "    a[i],a[j]=a[j],a[i]\n"
            "    a[i+1:]=reversed(a[i+1:])\n"
            "    return int(''.join(a))\n",
            "cases": [
                ((n,), _next_number(n))
                for n in [
                    0,
                    1,
                    10,
                    11,
                    12,
                    102,
                    120,
                    2017,
                    414,
                    144,
                    123,
                    321,
                    1200,
                    1002,
                    9090,
                    999,
                    1234567,
                    7654321,
                    101010,
                    122223,
                    230241,
                    1000000,
                ]
            ],
            "mutants": {
                "reverse": "def rearrange_bigger(n): return int(str(n)[::-1])",
                "sort_descending": "def rearrange_bigger(n):\n"
                "    return int(''.join(sorted(str(n),reverse=True)))",
            },
        },
        408: {
            "name": "k_smallest_pairs",
            "interface": "k_smallest_pairs(nums1, nums2, k)",
            "prompt": "nums1 and nums2 are nondecreasing lists of at most eight integers "
            "each, with values in [-9,9]. Each index pair (i,j) is a candidate "
            "(nums1[i],nums2[j]); retain duplicate-value multiplicities. Sort all "
            "candidates by (sum, first value, second value, i, j), ascending. "
            "Return the first min(k, number of candidates) value pairs as a list "
            "of 2-tuples. k is an integer in [0,70]. Empty lists or k=0 give []. "
            "Do not mutate either input list.",
            "code": "def k_smallest_pairs(nums1,nums2,k):\n"
            "    candidates=sorted((a+b,a,b,i,j) for i,a in enumerate(nums1)\n"
            "                      for j,b in enumerate(nums2))\n"
            "    return [(a,b) for _,a,b,_,_ in candidates[:k]]\n",
            "cases": [],
            "mutants": {
                "deduplicate": "def k_smallest_pairs(a,b,k):\n"
                "    return sorted(set((x,y) for x in a for y in b),\n"
                "                  key=lambda p:(sum(p),p))[:k]",
                "diagonal": "def k_smallest_pairs(a,b,k): return list(zip(a,b))[:k]",
            },
        },
        463: {
            "name": "max_subarray_product",
            "interface": "max_subarray_product(arr)",
            "prompt": "Return the largest product of any nonempty contiguous subarray "
            "of arr, as an int. A subarray preserves consecutive indices (not an "
            "arbitrary subsequence). Negative numbers and zero are allowed. "
            "Empty arr returns 0. arr has at most 12 integers in [-9,9]. "
            "Do not mutate arr.",
            "code": "def max_subarray_product(arr):\n"
            "    if not arr: return 0\n"
            "    high=low=answer=arr[0]\n"
            "    for x in arr[1:]:\n"
            "        high,low=max(x,x*high,x*low),min(x,x*high,x*low)\n"
            "        answer=max(answer,high)\n"
            "    return answer\n",
            "cases": [
                (
                    (a,),
                    max(
                        (
                            math.prod(a[i:j])
                            for i in range(len(a))
                            for j in range(i + 1, len(a) + 1)
                        ),
                        default=0,
                    ),
                )
                for a in arrays
            ],
            "mutants": {
                "maximum_element": "def max_subarray_product(arr): return max(arr,default=0)",
                "whole_array": "import math\ndef max_subarray_product(arr):\n"
                "    return math.prod(arr) if arr else 0",
            },
        },
    }
    pair_inputs = [
        ([], [], 0),
        ([1], [], 3),
        ([], [2], 2),
        ([1, 1], [1, 1], 7),
        ([-3, 0, 2], [-2, 1, 4], 6),
        ([1, 2], [1, 2], 0),
        ([1, 2], [1, 2], 70),
    ]
    pair_inputs += [
        (
            sorted(rng.choices(range(-9, 10), k=rng.randrange(9))),
            sorted(rng.choices(range(-9, 10), k=rng.randrange(9))),
            rng.randrange(71),
        )
        for _ in range(26)
    ]
    definitions[408]["cases"] = [(args, _pairs_heap(*args)) for args in pair_inputs]
    for tid, value in definitions.items():
        value["task_id"] = tid
        value["contract_version"] = "audited-qwen-transfer-v1"
        value["public_task"] = (
            value["prompt"]
            + "\nRequired interface: "
            + value["interface"]
            + ". Include necessary imports."
        )
        value["test_list"] = [
            _assertion(
                value["name"],
                args,
                expected,
                mutation=tid in {245, 408, 463},
                false_identity=tid == 407 and expected is False,
            )
            for args, expected in value.pop("cases")
        ]
        value["test_imports"] = []
    return definitions
