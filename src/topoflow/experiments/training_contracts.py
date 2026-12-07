"""Twelve unused, explicitly versioned task contracts for broader target training.

Expected values follow independent definitions. References and assertions are
grader-only material; none is supplied to workflow agents.
"""

import itertools
import math
import random

from topoflow.experiments.transfer_contracts import _assertion as typed_assertion

TASK_IDS = (283, 286, 296, 297, 300, 304, 306, 395, 415, 453, 468, 473)


def _assertion(name, args, expected, **kwargs):
    text = typed_assertion(name, args, expected, **kwargs)
    return text.replace("type(result) is NoneType and result == None", "result is None")


def subsequences(values):
    return [
        [v for i, v in enumerate(values) if mask & (1 << i)] for mask in range(1, 1 << len(values))
    ]


def flatten(value):
    return sum((flatten(v) if isinstance(v, list) else [v] for v in value), [])


def contracts():
    rng = random.Random(20261207)
    arrays = [[], [-5], [0], [2, 2, 2], [-4, -2, 3], [3, 1, 2], [0, -1, 0], [5, -4, 6]]
    arrays += [[rng.randint(-6, 8) for _ in range(rng.randrange(1, 10))] for _ in range(20)]
    definitions = {
        296: (
            "get_Inv_Count(arr)",
            "Return the number of index pairs i<j with arr[i]>arr[j]. Equal values are not "
            "inversions. arr has at most 20 integers in [-20,20]; empty input returns 0. "
            "Return an int and do not mutate arr.",
            "def get_Inv_Count(arr):\n"
            "    def count(a):\n"
            "        if len(a)<2: return a,0\n"
            "        left,x=count(a[:len(a)//2]); right,y=count(a[len(a)//2:])\n"
            "        out=[]; i=j=0; total=x+y\n"
            "        while i<len(left) and j<len(right):\n"
            "            if left[i]<=right[j]: out.append(left[i]); i+=1\n"
            "            else: out.append(right[j]); j+=1; total+=len(left)-i\n"
            "        return out+left[i:]+right[j:],total\n"
            "    return count(arr)[1]\n",
            [
                ((a,), sum(a[i] > a[j] for i in range(len(a)) for j in range(i + 1, len(a))))
                for a in arrays
            ],
            {
                "count_equal": (
                    "def get_Inv_Count(a): return sum(a[i]>=a"
                    "[j] for i in range(len(a)) for j in rang"
                    "e(i+1,len(a)))"
                ),
                "always_descending": "def get_Inv_Count(a): return len(a)*(len(a)-1)//2",
            },
        ),
        286: (
            "max_sub_array_sum_repeated(a, n, k)",
            "Return the maximum sum of a nonempty contiguous subarray in the list formed "
            "by concatenating k copies of a. n equals len(a), len(a)<=12, values are integers "
            "in [-20,20], and 0<=k<=4. If a is empty or k=0 return 0; otherwise a negative "
            "maximum is allowed. Return an int without mutating a.",
            "def max_sub_array_sum_repeated(a,n,k):\n"
            "    if not a or not k: return 0\n"
            "    best=current=a[0]\n"
            "    for index in range(1,n*k):\n"
            "        current=max(a[index%n],current+a[index%n]); best=max(best,current)\n"
            "    return best\n",
            [
                (
                    (a, len(a), k),
                    max(
                        (
                            sum((a * k)[i:j])
                            for i in range(len(a) * k)
                            for j in range(i + 1, len(a) * k + 1)
                        ),
                        default=0,
                    ),
                )
                for a in arrays
                for k in [0, 1, 3]
            ],
            {
                "allow_empty": (
                    "def max_sub_array_sum_repeated(a,n,k): r"
                    "eturn max([0]+[sum((a*k)[i:j]) for i in "
                    "range(n*k) for j in range(i+1,n*k+1)])"
                ),
                "ignore_repetition": (
                    "def max_sub_array_sum_repeated(a,n,k): r"
                    "eturn max((sum(a[i:j]) for i in range(n)"
                    " for j in range(i+1,n+1)),default=0)"
                ),
            },
        ),
        306: (
            "max_sum_increasing_subseq(a, n, index, k)",
            "Choose a strictly increasing subsequence from a[0:index+1], optionally empty, "
            "then append a[k]. Return its maximum possible sum as an int. No elements between "
            "index+1 and k-1 may be used. Choosing only a[k] is allowed. n=len(a), "
            "2<=n<=12, 0<=index<k<n, integer values in [-20,20]. Do not mutate a.",
            "def max_sum_increasing_subseq(a,n,index,k):\n"
            "    dp=a[:index+1]\n"
            "    for i in range(index+1):\n"
            "        for j in range(i):\n"
            "            if a[j]<a[i]: dp[i]=max(dp[i],dp[j]+a[i])\n"
            "    return max([a[k]]+[v+a[k] for i,v in enumerate(dp) if a[i]<a[k]])\n",
            [],
            {
                "ignore_increasing": (
                    "def max_sum_increasing_subseq(a,n,index,"
                    "k): return max(a[k],sum(a[:index+1])+a[k"
                    "])"
                ),
                "omit_required_last": (
                    "def max_sum_increasing_subseq(a,n,index,k): return max(a[:index+1])"
                ),
            },
        ),
        468: (
            "max_product(arr)",
            "Return the largest product of a nonempty strictly increasing subsequence of "
            "arr. Indices must retain their order but may have gaps; adjacent chosen values "
            "must be strictly increasing. Empty input returns 0. arr has at most 12 integers "
            "in [-9,9], including negatives, zero, and duplicates. Return an int; "
            "do not mutate arr.",
            "def max_product(arr):\n"
            "    if not arr: return 0\n"
            "    high=arr[:]; low=arr[:]\n"
            "    for i,x in enumerate(arr):\n"
            "        choices=[x]\n"
            "        for j in range(i):\n"
            "            if arr[j]<x: choices.extend([high[j]*x,low[j]*x])\n"
            "        high[i]=max(choices); low[i]=min(choices)\n"
            "    return max(high)\n",
            [
                (
                    (a,),
                    max(
                        (
                            math.prod(v)
                            for v in subsequences(a)
                            if all(v[i] < v[i + 1] for i in range(len(v) - 1))
                        ),
                        default=0,
                    ),
                )
                for a in arrays
            ],
            {
                "whole_array": "import math\ndef max_product(a): return math.prod(a) if a else 0",
                "ignore_order": (
                    "import math\ndef max_product(a): return math.prod(sorted(set(a))) if a else 0"
                ),
            },
        ),
        415: (
            "max_Product(arr)",
            "Choose two distinct indices in arr with maximum product. Return their values "
            "as a sorted 2-tuple; on product ties return the lexicographically smallest such "
            "tuple. Preserve duplicate-value multiplicity. For fewer than two values return "
            "None. arr has at most 12 integers in [-20,20]. Do not mutate arr.",
            "def max_Product(arr):\n"
            "    if len(arr)<2: return None\n"
            "    a=sorted(arr); choices=[tuple(a[:2]),tuple(a[-2:])]\n"
            "    return min(choices,key=lambda p:(-p[0]*p[1],p))\n",
            [
                (
                    (a,),
                    min(
                        (
                            tuple(sorted((a[i], a[j])))
                            for i in range(len(a))
                            for j in range(i + 1, len(a))
                        ),
                        key=lambda p: (-p[0] * p[1], p),
                        default=None,
                    ),
                )
                for a in arrays
            ],
            {
                "largest_values": (
                    "def max_Product(a): return tuple(sorted(a)[-2:]) if len(a)>1 else None"
                ),
                "return_product": (
                    "def max_Product(a): return max((a[i]*a[j"
                    "] for i in range(len(a)) for j in range("
                    "i+1,len(a))),default=None)"
                ),
            },
        ),
        297: (
            "flatten_list(list1)",
            "Flatten a finite nested list containing only integers and lists into a new "
            "list of integers in left-to-right order. Nesting depth is at most six and there "
            "are at most 30 integer leaves; empty nested lists contribute no values. "
            "Do not mutate any part of the input.",
            "def flatten_list(list1):\n"
            "    stack=list(reversed(list1)); out=[]\n"
            "    while stack:\n"
            "        value=stack.pop()\n"
            "        if isinstance(value,list): stack.extend(reversed(value))\n"
            "        else: out.append(value)\n"
            "    return out\n",
            [
                ((a,), flatten(a))
                for a in [
                    [],
                    [1],
                    [[[]]],
                    [[1, 2], [], [3, [4, -5]], 6],
                    [1, [2, [3, [4, [5, [6]]]]]],
                    [[0], 0, [0]],
                    [-1, [], [2, [-3]]],
                ]
            ],
            {
                "unchanged": "def flatten_list(a): return a",
                "one_level": (
                    "def flatten_list(a): return [v for x in "
                    "a for v in (x if isinstance(x,list) else"
                    " [x])]"
                ),
            },
        ),
        300: (
            "count_binary_seq(n)",
            "Count binary sequences of length 2*n whose first n bits and last n bits "
            "have the same number of ones. Return the exact int without a modulus. "
            "n is an integer in [0,8]; the empty sequence counts once.",
            "import math\ndef count_binary_seq(n): return math.comb(2*n,n)\n",
            [
                (
                    (n,),
                    sum(
                        sum(sum(v) == s for v in itertools.product([0, 1], repeat=n)) ** 2
                        for s in range(n + 1)
                    ),
                )
                for n in range(9)
            ],
            {
                "identical_halves": "def count_binary_seq(n): return 2**n",
                "empty_zero": (
                    "import math\ndef count_binary_seq(n): return math.comb(2*n,n) if n else 0"
                ),
            },
        ),
        453: (
            "sumofFactors(n)",
            "Return the sum of all positive even divisors of n, including n if even. "
            "Count each divisor once, including square roots. n is an integer in [1,500]. "
            "For odd n return 0. Return an int.",
            "import math\ndef sumofFactors(n):\n"
            "    total=0\n"
            "    for d in range(1,math.isqrt(n)+1):\n"
            "        if n%d==0:\n"
            "            if d%2==0: total+=d\n"
            "            other=n//d\n"
            "            if other!=d and other%2==0: total+=other\n"
            "    return total\n",
            [
                ((n,), sum(d for d in range(2, n + 1, 2) if n % d == 0))
                for n in [1, 2, 3, 4, 8, 9, 12, 16, 36, 64, 120, 144, 256, 360, 500]
            ],
            {
                "proper_divisors": (
                    "def sumofFactors(n): return sum(d for d in range(2,n,2) if n%d==0)"
                ),
                "all_divisors": (
                    "def sumofFactors(n): return sum(d for d in range(1,n+1) if n%d==0)"
                ),
            },
        ),
        304: (
            "find_Element(arr, ranges, rotations, index)",
            "Starting from arr, process the first rotations ranges in order. Each [left,right] "
            "is inclusive and rotates that subarray one position to the right. Return the "
            "element at index after these operations, without mutating any input. arr has "
            "1..12 integers, all ranges are valid, there are at most six ranges, "
            "0<=rotations<=len(ranges), and index is a valid arr index. Return an int.",
            "def find_Element(arr,ranges,rotations,index):\n"
            "    for left,right in reversed(ranges[:rotations]):\n"
            "        if left<=index<=right: index=right if index==left else index-1\n"
            "    return arr[index]\n",
            [],
            {
                "no_rotations": "def find_Element(arr,ranges,rotations,index): return arr[index]",
                "all_ranges": (
                    "def find_Element(a,r,k,i):\n    for l,h i"
                    "n reversed(r):\n        if l<=i<=h: i=h i"
                    "f i==l else i-1\n    return a[i]"
                ),
            },
        ),
        283: (
            "validate(n)",
            "For each decimal digit d appearing in the canonical decimal representation "
            "of nonnegative integer n, require its frequency to be at most d. Return a bool. "
            "Any zero digit therefore makes the result False, including n=0. "
            "Inputs satisfy 0<=n<=10**18; no leading zeros are added.",
            "from collections import Counter\ndef validate(n):\n"
            "    return all(count<=int(digit) for digit,count in Counter(str(n)).items())\n",
            [
                ((n,), all(str(n).count(str(d)) <= d for d in range(10)))
                for n in [
                    0,
                    1,
                    11,
                    12,
                    122,
                    22,
                    222,
                    333,
                    3333,
                    100,
                    102345,
                    4444,
                    44444,
                    123456789,
                    998877665544332211,
                    10**18,
                ]
            ],
            {
                "strict_less": (
                    "def validate(n): return all(str(n).count(c)<int(c) for c in str(n))"
                ),
                "ignore_zero": (
                    "def validate(n): return all(str(n).count(c)<=int(c) for c in str(n) if c!='0')"
                ),
            },
        ),
        473: (
            "tuple_intersection(test_list1, test_list2)",
            "Each input is a list of at most eight tuples, each holding 2..4 integers in "
            "[-9,9]. Ignore the order within each tuple by sorting its elements. Return a "
            "set of the normalized tuples present in both lists; duplicates do not multiply "
            "results. Preserve both inputs unchanged; empty lists give an empty set.",
            "def tuple_intersection(a,b):\n"
            "    out=set()\n"
            "    for left in a:\n"
            "        for right in b:\n"
            "            if sorted(left)==sorted(right): out.add(tuple(sorted(left)))\n"
            "    return out\n",
            [],
            {
                "ordered": "def tuple_intersection(a,b): return set(a)&set(b)",
                "wrong_container": (
                    "def tuple_intersection(a,b): return list"
                    "({tuple(sorted(x)) for x in a}&{tuple(so"
                    "rted(x)) for x in b})"
                ),
            },
        ),
        395: (
            "first_non_repeating_character(str1)",
            "Return the first character of str1 that appears exactly once, preserving "
            "left-to-right order. Matching is case-sensitive and uses Python Unicode "
            "characters. Return None if there is no unique character, including empty input. "
            "str1 contains at most 40 characters.",
            "from collections import Counter\ndef first_non_repeating_character(str1):\n"
            "    counts=Counter(str1)\n"
            "    return next((c for c in str1 if counts[c]==1),None)\n",
            [
                ((s,), next((c for c in s if s.count(c) == 1), None))
                for s in [
                    "",
                    "a",
                    "aa",
                    "ab",
                    "aabbc",
                    "abac",
                    "Aa",
                    "aAab",
                    "ééλx",
                    "🙂a🙂b",
                    "a a",
                    "1233214",
                ]
            ],
            {
                "last_unique": (
                    "def first_non_repeating_character(s): re"
                    "turn next((c for c in reversed(s) if s.c"
                    "ount(c)==1),None)"
                ),
                "casefold": (
                    "def first_non_repeating_character(s): re"
                    "turn next((c for c in s if s.casefold()."
                    "count(c.casefold())==1),None)"
                ),
            },
        ),
    }
    lis_cases = []
    for a in arrays:
        if len(a) < 2:
            continue
        index = rng.randrange(len(a) - 1)
        k = rng.randrange(index + 1, len(a))
        options = [[]] + subsequences(a[: index + 1])
        expected = max(
            sum(v) + a[k]
            for v in options
            if (not v or v[-1] < a[k]) and all(v[i] < v[i + 1] for i in range(len(v) - 1))
        )
        lis_cases.append(((a, len(a), index, k), expected))
    rotate_cases = []
    for _ in range(30):
        a = rng.sample(range(-20, 21), rng.randrange(1, 10))
        ranges = [
            sorted([rng.randrange(len(a)), rng.randrange(len(a))]) for _ in range(rng.randrange(7))
        ]
        count = rng.randrange(len(ranges) + 1)
        index = rng.randrange(len(a))
        copied = a[:]
        for left, right in ranges[:count]:
            copied[left : right + 1] = [copied[right]] + copied[left:right]
        rotate_cases.append(((a, ranges, count, index), copied[index]))
    tuple_cases = [
        (([], []), set()),
        (([(1, 2)], [(2, 1)]), {(1, 2)}),
        (([(1, 1), (1, 1)], [(1, 1)]), {(1, 1)}),
    ]
    for _ in range(20):
        a = [
            tuple(rng.choices(range(-3, 4), k=rng.randrange(2, 5))) for _ in range(rng.randrange(9))
        ]
        b = [tuple(reversed(v)) for v in a[::2]] + [(0, 0)]
        expected = {tuple(sorted(v)) for v in a} & {tuple(sorted(v)) for v in b}
        tuple_cases.append(((a, b), expected))
    result = {}
    for tid, (interface, prompt, code, cases, mutants) in definitions.items():
        cases = (
            lis_cases
            if tid == 306
            else rotate_cases
            if tid == 304
            else tuple_cases
            if tid == 473
            else cases
        )
        name = interface.split("(")[0]
        result[tid] = {
            "task_id": tid,
            "contract_version": "audited-target-training-v1",
            "public_task": prompt + "\nRequired interface: " + interface + ". Include imports.",
            "code": code,
            "mutants": mutants,
            "test_imports": [],
            "test_list": [
                _assertion(
                    name, args, expected, mutation=tid in {286, 296, 297, 304, 306, 415, 468, 473}
                )
                for args, expected in cases
            ],
        }
    return result
