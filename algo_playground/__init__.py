"""algo-playground — thuật toán viết lại từ đầu, kèm test và benchmark tái lập được."""

from .cache import (
    ARCCache,
    AdaptiveWindowTinyLFUCache,
    BeladyCache,
    ClockCache,
    CountMinSketch,
    FIFOCache,
    LFUCache,
    LIRSCache,
    LRUCache,
    SieveCache,
    TieredCache,
    WindowTinyLFUCache,
    simulate,
)
from .btree import BTreeMap
from .euler_tour_tree import ComponentAggregate, EulerTourTree
from .dynamic_connectivity import RollbackDSU, solve_offline
from .link_cut_tree import (
    LinkCutTree,
    PathAggregate,
    RootedLinkCutTree,
    SubtreeAggregate,
)
from .ordered import SkipListMap, TreapMap
from .persistent import KthInSubarray, PersistentSegmentTree
from .range_query import FenwickTree, SegmentTree, SparseTable, SqrtDecomposition
from .mst import MSTResult, MSTStats, UnionFind, boruvka, kruskal, prim
from .graph import (
    NegativeCycleError,
    PathResult,
    ShortestPaths,
    a_star,
    bellman_ford,
    bidirectional_dijkstra,
    dijkstra,
    reconstruct_path,
    zero_one_bfs,
)
from .probabilistic import BloomFilter, CountSketch, HyperLogLog
from .fibonacci_heap import FibonacciHeap, FibonacciHeapStats
from .pairing_heap import PairingHeap, PairingHeapStats
from .csd_quant import (
    QuantMetrics,
    QuantResult,
    csd_value,
    csd_weight,
    is_canonical,
    quantize_digit_budget,
    quantize_power_of_two,
    quantize_ternary,
    quantize_uniform,
    to_csd,
)
from .multi_agent_echo import Decision, Fact, aggregate, collision_rate, fingerprint, simulate_hidden_profile
from .fm_index import FMIndex, bwt_inverse, bwt_transform
from .r_index import RIndex
from .suffix import SuffixArray, SuffixAutomaton
from .sorting import SortStats, introsort, radix_sort_int, timsort_lite
from .string_search import (
    AhoCorasick,
    horspool_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
)

__version__ = "0.27.0"

__all__ = [
    "ARCCache",
    "AdaptiveWindowTinyLFUCache",
    "AhoCorasick",
    "BeladyCache",
    "BTreeMap",
    "BloomFilter",
    "ClockCache",
    "CountMinSketch",
    "ComponentAggregate",
    "CountSketch",
    "FIFOCache",
    "HyperLogLog",
    "LinkCutTree",
    "PathAggregate",
    "RootedLinkCutTree",
    "SubtreeAggregate",
    "KthInSubarray",
    "PersistentSegmentTree",
    "MSTResult",
    "MSTStats",
    "UnionFind",
    "boruvka",
    "kruskal",
    "prim",
    "NegativeCycleError",
    "PathResult",
    "ShortestPaths",
    "a_star",
    "bellman_ford",
    "bidirectional_dijkstra",
    "dijkstra",
    "reconstruct_path",
    "zero_one_bfs",
    "LFUCache",
    "LIRSCache",
    "LRUCache",
    "SieveCache",
    "EulerTourTree",
    "FenwickTree",
    "RollbackDSU",
    "SegmentTree",
    "solve_offline",
    "SkipListMap",
    "SparseTable",
    "SqrtDecomposition",
    "TreapMap",
    "TieredCache",
    "WindowTinyLFUCache",
    "simulate",
    "SortStats",
    "FMIndex",
    "FibonacciHeap",
    "FibonacciHeapStats",
    "PairingHeap",
    "PairingHeapStats",
    "Decision",
    "QuantMetrics",
    "QuantResult",
    "csd_value",
    "csd_weight",
    "is_canonical",
    "quantize_digit_budget",
    "quantize_power_of_two",
    "quantize_ternary",
    "quantize_uniform",
    "to_csd",
    "Fact",
    "aggregate",
    "collision_rate",
    "fingerprint",
    "simulate_hidden_profile",
    "RIndex",
    "SuffixArray",
    "SuffixAutomaton",
    "bwt_inverse",
    "bwt_transform",
    "introsort",
    "radix_sort_int",
    "timsort_lite",
    "horspool_search",
    "kmp_search",
    "naive_search",
    "rabin_karp_search",
    "__version__",
]
