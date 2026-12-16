"""algo-playground — thuật toán viết lại từ đầu, kèm test và benchmark tái lập được."""

from .cache import (
    BeladyCache,
    ClockCache,
    FIFOCache,
    LFUCache,
    LRUCache,
    SieveCache,
    TieredCache,
    simulate,
)
from .string_search import (
    AhoCorasick,
    horspool_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
)

__version__ = "0.2.0"

__all__ = [
    "AhoCorasick",
    "BeladyCache",
    "ClockCache",
    "FIFOCache",
    "LFUCache",
    "LRUCache",
    "SieveCache",
    "TieredCache",
    "simulate",
    "horspool_search",
    "kmp_search",
    "naive_search",
    "rabin_karp_search",
    "__version__",
]
