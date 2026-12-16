"""algo-playground — thuật toán viết lại từ đầu, kèm test và benchmark tái lập được."""

from .string_search import (
    AhoCorasick,
    horspool_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
)

__version__ = "0.1.0"

__all__ = [
    "AhoCorasick",
    "horspool_search",
    "kmp_search",
    "naive_search",
    "rabin_karp_search",
    "__version__",
]
