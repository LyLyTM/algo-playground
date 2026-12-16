"""Sắp xếp viết từ đầu: introsort, radix sort (số nguyên), timsort thu nhỏ.

Ba triết lý khác nhau cho cùng một bài toán:

- ``introsort``: quicksort 3 chiều (Bentley–McIlroy) với pivot
  median-of-3, chuyển sang heapsort khi độ sâu đệ quy vượt
  ``2*floor(log2(n))`` (chống ca xấu nhất O(n^2)), và insertion sort
  cho đoạn nhỏ. Không ổn định (unstable), bộ nhớ phụ O(log n).
- ``radix_sort_int``: LSD radix sort theo từng cụm bit, mỗi lượt là
  counting sort ổn định. Không so sánh phần tử nào cả — O(passes * n).
  Chỉ nhận khóa số nguyên (âm và số rất lớn đều được).
- ``timsort_lite``: phát hiện *run* tự nhiên tăng/giảm dần có sẵn trong
  dữ liệu, kéo run ngắn lên ``minrun`` bằng insertion sort ổn định, rồi
  gộp các run theo bất biến ngăn xếp kiểu TimSort. Ổn định (stable),
  và gần như tuyến tính trên dữ liệu đã gần sắp xếp. Bản thu nhỏ này
  bỏ qua galloping của TimSort gốc — ghi rõ thay vì giả vờ đầy đủ.

Mọi hàm trả về list mới, không sửa dữ liệu đầu vào. Truyền một
``SortStats`` vào tham số ``stats`` để đếm số lần so sánh/di chuyển
thật — benchmark đo phần việc, không chỉ đo thời gian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional


@dataclass
class SortStats:
    """Bộ đếm phần việc thật của một lần sắp xếp."""

    comparisons: int = 0
    moves: int = 0  # hoán đổi (introsort) hoặc ghi phần tử (radix/timsort)
    max_depth: int = 0  # introsort: độ sâu đệ quy sâu nhất
    heapsort_fallbacks: int = 0  # introsort: số đoạn phải cứu bằng heapsort
    passes: int = 0  # radix: số lượt counting sort
    runs: int = 0  # timsort: số run tự nhiên tìm thấy
    merges: int = 0  # timsort: số lần gộp run


def _decorate(data: Iterable[Any], key: Optional[Callable[[Any], Any]]):
    values = list(data)
    if key is None:
        return [[v, v] for v in values]
    return [[key(v), v] for v in values]


# ---------------------------------------------------------------------------
# Introsort
# ---------------------------------------------------------------------------

_INSERTION_THRESHOLD = 16


def _insertion_sort_range(a, lo, hi, stats):
    """Insertion sort ổn định trên a[lo:hi] (hi loại trừ)."""
    for i in range(lo + 1, hi):
        item = a[i]
        j = i - 1
        while j >= lo:
            if stats is not None:
                stats.comparisons += 1
            if a[j][0] <= item[0]:
                break
            a[j + 1] = a[j]
            if stats is not None:
                stats.moves += 1
            j -= 1
        a[j + 1] = item
        if stats is not None:
            stats.moves += 1


def _sift_down(a, lo, root, hi, stats):
    """Đẩy phần tử ở ``root`` xuống trong heap a[lo:hi]."""
    while True:
        child = lo + 2 * (root - lo) + 1
        if child >= hi:
            return
        if child + 1 < hi:
            if stats is not None:
                stats.comparisons += 1
            if a[child][0] < a[child + 1][0]:
                child += 1
        if stats is not None:
            stats.comparisons += 1
        if a[root][0] < a[child][0]:
            a[root], a[child] = a[child], a[root]
            if stats is not None:
                stats.moves += 1
            root = child
        else:
            return


def _heapsort_range(a, lo, hi, stats):
    n = hi - lo
    for start in range(lo + n // 2 - 1, lo - 1, -1):
        _sift_down(a, lo, start, hi, stats)
    for end in range(hi - 1, lo, -1):
        a[lo], a[end] = a[end], a[lo]
        if stats is not None:
            stats.moves += 1
        _sift_down(a, lo, lo, end, stats)


def _median_of_three(a, lo, hi, stats):
    """Khóa pivot = trung vị của phần tử đầu/giữa/cuối đoạn a[lo:hi]."""
    mid = (lo + hi) // 2
    x, y, z = a[lo][0], a[mid][0], a[hi - 1][0]
    if stats is not None:
        stats.comparisons += 3
    if x < y:
        if y < z:
            return y
        return z if x < z else x
    if x < z:
        return x
    return z if y < z else y


def _partition_3way(a, lo, hi, pivot, stats):
    """Phân hoạch 3 chiều Bentley-McIlroy: trả (lt, gt) với
    a[lo:lt] < pivot, a[lt:gt] == pivot, a[gt:hi] > pivot.

    Phần tử bằng pivot được dồn tạm về hai đầu rồi hoán đổi vào giữa.
    Khác phân hoạch Dutch national flag (quét một chiều, hoán đổi phần
    tử lớn từ cuối về), cách quét hai đầu này ít phá trật tự sẵn có —
    trên dữ liệu đã sắp xếp, Dutch flag tự làm xáo trộn đến mức các
    pivot median-of-3 sau đó chia lệch và phải cứu hộ bằng heapsort
    (đo thật trong benchmark v0.6.0), còn bản này thì không.
    """
    pa = pb = lo
    pc = pd = hi - 1
    while True:
        while pb <= pc:
            if stats is not None:
                stats.comparisons += 1
            k = a[pb][0]
            if k > pivot:
                break
            if k == pivot:
                a[pa], a[pb] = a[pb], a[pa]
                if stats is not None:
                    stats.moves += 1
                pa += 1
            pb += 1
        while pb <= pc:
            if stats is not None:
                stats.comparisons += 1
            k = a[pc][0]
            if k < pivot:
                break
            if k == pivot:
                a[pc], a[pd] = a[pd], a[pc]
                if stats is not None:
                    stats.moves += 1
                pd -= 1
            pc -= 1
        if pb > pc:
            break
        a[pb], a[pc] = a[pc], a[pb]
        if stats is not None:
            stats.moves += 1
        pb += 1
        pc -= 1
    # Hoán đổi các phần tử == pivot từ hai đầu vào giữa.
    r = min(pa - lo, pb - pa)
    for i in range(r):
        a[lo + i], a[pb - r + i] = a[pb - r + i], a[lo + i]
    r = min(pd - pc, hi - 1 - pd)
    for i in range(r):
        a[pb + i], a[hi - r + i] = a[hi - r + i], a[pb + i]
    if stats is not None:
        stats.moves += 2 * r
    lt = pb - (pa - lo)
    gt = pc + 1 + (hi - 1 - pd)
    return lt, gt


def _introsort_range(a, lo, hi, depth_limit, depth, stats):
    if stats is not None and depth > stats.max_depth:
        stats.max_depth = depth
    while hi - lo > _INSERTION_THRESHOLD:
        if depth_limit == 0:
            # Quicksort đang chia quá lệch: heapsort bảo đảm O(n log n).
            if stats is not None:
                stats.heapsort_fallbacks += 1
            _heapsort_range(a, lo, hi, stats)
            return
        depth_limit -= 1
        pivot = _median_of_three(a, lo, hi, stats)
        lt, gt = _partition_3way(a, lo, hi, pivot, stats)
        # Đệ quy vào phía nhỏ hơn, lặp tiếp phía lớn hơn: ngăn xếp O(log n).
        if lt - lo < hi - gt:
            _introsort_range(a, lo, lt, depth_limit, depth + 1, stats)
            lo = gt
        else:
            _introsort_range(a, gt, hi, depth_limit, depth + 1, stats)
            hi = lt
    _insertion_sort_range(a, lo, hi, stats)


def introsort(data, key=None, stats=None, depth_limit=None):
    """Introsort: quicksort 3 chiều + heapsort cứu hộ + insertion sort đoạn nhỏ.

    Không ổn định. ``depth_limit`` mặc định ``2*floor(log2(n))``; truyền
    ``0`` để ép mọi đoạn lớn đi qua heapsort (dùng trong test).
    """
    a = _decorate(data, key)
    n = len(a)
    if n < 2:
        return [v for _, v in a]
    if depth_limit is None:
        depth_limit = 2 * int(math.floor(math.log2(n)))
    _introsort_range(a, 0, n, depth_limit, 0, stats)
    return [v for _, v in a]


# ---------------------------------------------------------------------------
# Radix sort cho số nguyên
# ---------------------------------------------------------------------------


def radix_sort_int(data, key=None, stats=None, bits_per_pass=11):
    """LSD radix sort ổn định cho khóa số nguyên (âm, rất lớn đều được).

    Mỗi lượt là counting sort theo một cụm ``bits_per_pass`` bit, từ
    thấp lên cao. Khóa được dịch bởi ``-min`` nên không cần xử lý dấu
    riêng; số lượt suy từ độ dài bit của khoảng giá trị — khoảng càng
    hẹp càng ít lượt. Khóa không phải ``int`` (kể cả ``bool``) →
    ``TypeError``.
    """
    if bits_per_pass < 1:
        raise ValueError("bits_per_pass phải >= 1")
    a = _decorate(data, key)
    n = len(a)
    if n == 0:
        return []
    for k, _ in a:
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"radix_sort_int chỉ nhận khóa int, nhận {type(k).__name__}")
    lo = min(k for k, _ in a)
    hi = max(k for k, _ in a)
    span_bits = (hi - lo).bit_length()
    if span_bits == 0:  # mọi khóa bằng nhau: đã sắp xếp, giữ nguyên thứ tự
        return [v for _, v in a]
    passes = (span_bits + bits_per_pass - 1) // bits_per_pass
    mask = (1 << bits_per_pass) - 1
    bucket_count = 1 << bits_per_pass
    offset = -lo
    src = [[k + offset, v] for k, v in a]
    dst = [None] * n
    for p in range(passes):
        shift = p * bits_per_pass
        counts = [0] * bucket_count
        for k, _ in src:
            counts[(k >> shift) & mask] += 1
        # Tổng tiền tố: vị trí bắt đầu của từng bucket (ổn định).
        total = 0
        for i in range(bucket_count):
            counts[i], total = total, total + counts[i]
        for item in src:
            bucket = (item[0] >> shift) & mask
            dst[counts[bucket]] = item
            counts[bucket] += 1
            if stats is not None:
                stats.moves += 1
        src, dst = dst, src
        if stats is not None:
            stats.passes += 1
    return [v for _, v in src]


# ---------------------------------------------------------------------------
# Timsort thu nhỏ (natural merge sort)
# ---------------------------------------------------------------------------


def _minrun(n):
    """minrun kiểu TimSort: trong [32, 64] với n >= 64, sao cho n/minrun
    gần lũy thừa của 2 (số run gộp cân bằng)."""
    r = 0
    while n >= 64:
        r |= n & 1
        n >>= 1
    return n + r


def _count_run(a, lo, hi, stats):
    """Độ dài run tự nhiên bắt đầu tại ``lo``; run giảm nghiêm ngặt được
    đảo tại chỗ thành tăng (đảo run giảm *nghiêm ngặt* không phá ổn định
    vì không có hai khóa bằng nhau trong đó)."""
    if hi - lo < 2:
        return hi - lo
    if stats is not None:
        stats.comparisons += 1
    if a[lo + 1][0] < a[lo][0]:  # giảm nghiêm ngặt
        end = lo + 2
        while end < hi:
            if stats is not None:
                stats.comparisons += 1
            if a[end][0] < a[end - 1][0]:
                end += 1
            else:
                break
        a[lo:end] = reversed(a[lo:end])
        if stats is not None:
            stats.moves += end - lo
        return end - lo
    end = lo + 2  # tăng không nghiêm ngặt (>= giữ ổn định)
    while end < hi:
        if stats is not None:
            stats.comparisons += 1
        if a[end][0] >= a[end - 1][0]:
            end += 1
        else:
            break
    return end - lo


def _merge_runs(a, lo, mid, hi, stats):
    """Gộp ổn định hai run kề nhau a[lo:mid] và a[mid:hi]."""
    left = a[lo:mid]
    i = j = 0
    right_len = hi - mid
    k = lo
    while i < len(left) and j < right_len:
        if stats is not None:
            stats.comparisons += 1
        if a[mid + j][0] < left[i][0]:
            a[k] = a[mid + j]
            j += 1
        else:  # bằng nhau lấy bên trái trước: ổn định
            a[k] = left[i]
            i += 1
        k += 1
        if stats is not None:
            stats.moves += 1
    while i < len(left):
        a[k] = left[i]
        i += 1
        k += 1
        if stats is not None:
            stats.moves += 1
    # Phần còn lại của run phải đã đúng vị trí, không cần chép.
    if stats is not None:
        stats.merges += 1


def timsort_lite(data, key=None, stats=None):
    """Timsort thu nhỏ: run tự nhiên + minrun + ngăn xếp gộp cân bằng.

    Ổn định. Dữ liệu đã sắp xếp (hoặc đảo ngược hoàn toàn) chỉ tốn
    n-1 lần so sánh. Không có galloping như TimSort gốc.
    """
    a = _decorate(data, key)
    n = len(a)
    if n < 2:
        return [v for _, v in a]
    minrun = _minrun(n)
    stack = []  # các (start, length) của run đang chờ gộp

    def collapse():
        # Bất biến TimSort: len[-3] > len[-2] + len[-1] và len[-2] > len[-1]
        # (với các run trên cùng) để cây gộp cân bằng, tổng O(n log n).
        while len(stack) > 1:
            if len(stack) >= 3 and stack[-3][1] <= stack[-2][1] + stack[-1][1]:
                if stack[-3][1] < stack[-1][1]:
                    merge_at(len(stack) - 3)
                else:
                    merge_at(len(stack) - 2)
            elif stack[-2][1] <= stack[-1][1]:
                merge_at(len(stack) - 2)
            else:
                break

    def merge_at(idx):
        start1, len1 = stack[idx]
        start2, len2 = stack[idx + 1]
        _merge_runs(a, start1, start2, start2 + len2, stats)
        stack[idx] = (start1, len1 + len2)
        del stack[idx + 1]

    lo = 0
    while lo < n:
        run_len = _count_run(a, lo, n, stats)
        if stats is not None:
            stats.runs += 1
        if run_len < minrun:
            force = min(minrun, n - lo)
            _insertion_sort_range(a, lo, lo + force, stats)
            run_len = force
        stack.append((lo, run_len))
        collapse()
        lo += run_len
    while len(stack) > 1:
        merge_at(len(stack) - 2)
    return [v for _, v in a]
