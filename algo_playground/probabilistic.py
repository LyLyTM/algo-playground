"""Cấu trúc dữ liệu xác suất viết từ đầu: Bloom filter, HyperLogLog, Count Sketch.

Ba cấu trúc này trả lời ba câu hỏi khác nhau bằng bộ nhớ cố định, nhỏ hơn
nhiều so với lưu dữ liệu thật — đổi lại là sai số có kiểm soát:

- ``BloomFilter``: "key này đã thấy chưa?" — không bao giờ âm tính giả
  (false negative), nhưng có thể dương tính giả với tỉ lệ chọn trước.
- ``HyperLogLog``: "có bao nhiêu key phân biệt?" — sai số tương đối
  ~1.04/sqrt(m) với m thanh ghi, không lưu key nào.
- ``CountSketch``: "key này xuất hiện bao nhiêu lần?" — ước lượng không
  thiên lệch (khác Count-Min Sketch trong ``cache.py`` vốn chỉ ước lượng
  cao hơn thật và bão hòa ở 15 để phục vụ TinyLFU), dùng trung vị của các
  hàng để khử nhiễu va chạm.

Mọi hàm băm đều ổn định giữa các lần chạy (blake2b trên ``repr(key)``,
không dùng ``hash()`` của Python vốn ngẫu nhiên hóa theo tiến trình),
nên benchmark và test tái lập được bit-for-bit.
"""

from __future__ import annotations

import hashlib
import math
from typing import Hashable, Iterable

Key = Hashable


def _hash128(key: Key) -> tuple[int, int]:
    """Hai số 64-bit độc lập-ish từ một lần băm blake2b."""
    digest = hashlib.blake2b(repr(key).encode(), digest_size=16).digest()
    return (
        int.from_bytes(digest[:8], "little"),
        int.from_bytes(digest[8:], "little"),
    )


class BloomFilter:
    """Bloom filter cổ điển (Bloom, 1970) với double hashing.

    Kích thước suy từ ``capacity`` (số phần tử dự kiến) và
    ``false_positive_rate`` mục tiêu theo công thức tối ưu
    ``m = -n ln p / (ln 2)^2`` bit, ``k = (m/n) ln 2`` hàm băm.
    Vượt capacity thì tỉ lệ dương tính giả tăng dần — dùng
    :meth:`estimated_fpr` để đo thay vì đoán.
    """

    def __init__(self, capacity: int, false_positive_rate: float = 0.01) -> None:
        if capacity < 1:
            raise ValueError("capacity >= 1")
        if not 0.0 < false_positive_rate < 1.0:
            raise ValueError("0 < false_positive_rate < 1")
        self.capacity = capacity
        self.target_fpr = false_positive_rate
        m = -capacity * math.log(false_positive_rate) / (math.log(2) ** 2)
        self.num_bits = max(8, math.ceil(m))
        self.num_hashes = max(1, round(self.num_bits / capacity * math.log(2)))
        self._bits = bytearray((self.num_bits + 7) // 8)
        self._added = 0

    @classmethod
    def from_bits(cls, num_bits: int, num_hashes: int) -> "BloomFilter":
        """Tạo trực tiếp từ số bit/hàm băm (cho benchmark quét tham số)."""
        if num_bits < 8 or num_hashes < 1:
            raise ValueError("num_bits >= 8, num_hashes >= 1")
        obj = cls.__new__(cls)
        obj.capacity = max(1, round(num_bits / num_hashes * math.log(2)))
        obj.num_bits = num_bits
        obj.num_hashes = num_hashes
        obj._bits = bytearray((num_bits + 7) // 8)
        obj._added = 0
        obj.target_fpr = obj.estimated_fpr()
        return obj

    def _indices(self, key: Key):
        h1, h2 = _hash128(key)
        h2 |= 1  # bước nhảy lẻ, tránh chu kỳ ngắn khi num_bits chẵn
        for i in range(self.num_hashes):
            yield (h1 + i * h2) % self.num_bits

    def add(self, key: Key) -> None:
        for idx in self._indices(key):
            self._bits[idx >> 3] |= 1 << (idx & 7)
        self._added += 1

    def update(self, keys: Iterable[Key]) -> None:
        for key in keys:
            self.add(key)

    def __contains__(self, key: Key) -> bool:
        return all(
            self._bits[idx >> 3] >> (idx & 7) & 1 for idx in self._indices(key)
        )

    def __len__(self) -> int:
        """Số lần ``add`` (kể cả trùng), không phải số phần tử phân biệt."""
        return self._added

    @property
    def bits_set(self) -> int:
        return sum(bin(b).count("1") for b in self._bits)

    def estimated_count(self) -> float:
        """Ước lượng số phần tử phân biệt từ tỉ lệ bit đã bật."""
        x = self.bits_set
        if x == 0:
            return 0.0
        if x >= self.num_bits:
            return float("inf")
        return -self.num_bits / self.num_hashes * math.log(1.0 - x / self.num_bits)

    def estimated_fpr(self) -> float:
        """Tỉ lệ dương tính giả lý thuyết ở mức lấp đầy hiện tại."""
        fill = self.bits_set / self.num_bits
        return fill**self.num_hashes

    def union(self, other: "BloomFilter") -> "BloomFilter":
        """Hợp hai filter cùng tham số (OR từng bit) — như thêm mọi key của cả hai."""
        if (self.num_bits, self.num_hashes) != (other.num_bits, other.num_hashes):
            raise ValueError("chỉ hợp được hai Bloom filter cùng num_bits/num_hashes")
        merged = BloomFilter.from_bits(self.num_bits, self.num_hashes)
        merged._bits = bytearray(a | b for a, b in zip(self._bits, other._bits))
        merged._added = self._added + other._added
        return merged

    @property
    def memory_bytes(self) -> int:
        return len(self._bits)


class HyperLogLog:
    """HyperLogLog (Flajolet et al., 2007) ước lượng số phần tử phân biệt.

    ``precision`` p cho m = 2^p thanh ghi 1 byte; sai số tương đối chuẩn
    ~1.04/sqrt(m) (p=14 → m=16384, ~0.81%). Có hiệu chỉnh vùng nhỏ
    (linear counting) khi ước lượng thô <= 2.5m và còn thanh ghi trống —
    thiếu hiệu chỉnh này thì n nhỏ bị ước lượng cao gấp nhiều lần.
    Băm 64-bit nên không cần hiệu chỉnh vùng lớn kiểu bản 32-bit gốc.
    """

    def __init__(self, precision: int = 14) -> None:
        if not 4 <= precision <= 18:
            raise ValueError("4 <= precision <= 18")
        self.precision = precision
        self.num_registers = 1 << precision
        self._registers = bytearray(self.num_registers)
        if self.num_registers == 16:
            self._alpha = 0.673
        elif self.num_registers == 32:
            self._alpha = 0.697
        elif self.num_registers == 64:
            self._alpha = 0.709
        else:
            m = self.num_registers
            self._alpha = 0.7213 / (1.0 + 1.079 / m)

    def add(self, key: Key) -> None:
        h, _ = _hash128(key)
        idx = h >> (64 - self.precision)
        w = (h << self.precision) & ((1 << 64) - 1)
        # rho = vị trí bit 1 đầu tiên trong phần còn lại (1-based)
        rho = 65 - w.bit_length() if w else 64 - self.precision + 1
        if rho > self._registers[idx]:
            self._registers[idx] = rho

    def update(self, keys: Iterable[Key]) -> None:
        for key in keys:
            self.add(key)

    def estimate(self) -> float:
        m = self.num_registers
        indicator = sum(2.0**-r for r in self._registers)
        raw = self._alpha * m * m / indicator
        zeros = self._registers.count(0)
        if raw <= 2.5 * m and zeros:
            # Linear counting: chính xác hơn nhiều ở vùng nhỏ.
            return m * math.log(m / zeros)
        return raw

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        """Gộp hai sketch cùng precision (max từng thanh ghi) = sketch của hợp."""
        if self.precision != other.precision:
            raise ValueError("chỉ gộp được hai HyperLogLog cùng precision")
        merged = HyperLogLog(self.precision)
        merged._registers = bytearray(
            max(a, b) for a, b in zip(self._registers, other._registers)
        )
        return merged

    @property
    def standard_error(self) -> float:
        return 1.04 / math.sqrt(self.num_registers)

    @property
    def memory_bytes(self) -> int:
        return self.num_registers


class CountSketch:
    """Count Sketch (Charikar, Chen & Farach-Colton, 2002) ước lượng tần suất.

    Mỗi key băm tới một ô trong mỗi hàng, cộng/trừ theo dấu băm ngẫu nhiên
    của hàng đó; ước lượng là **trung vị** của các hàng sau khi nhân lại
    dấu. Khác Count-Min Sketch (min, chỉ ước lượng cao hơn thật), Count
    Sketch không thiên lệch: sai số hai phía, hợp khi cần ước lượng trung
    thực thay vì chặn trên. ``depth`` nên lẻ để trung vị rõ ràng.
    """

    def __init__(self, width: int = 2048, depth: int = 5) -> None:
        if width < 8 or depth < 1:
            raise ValueError("width >= 8, depth >= 1")
        self.width = width
        self.depth = depth
        self._counters = [[0] * width for _ in range(depth)]
        self._total = 0

    def _cells(self, key: Key):
        h1, h2 = _hash128(key)
        step = h2 | 1
        for row in range(self.depth):
            idx = (h1 + row * step) % self.width
            sign = 1 if (h2 >> (row % 63)) & 1 else -1
            yield row, idx, sign

    def add(self, key: Key, count: int = 1) -> None:
        for row, idx, sign in self._cells(key):
            self._counters[row][idx] += sign * count
        self._total += count

    def estimate(self, key: Key) -> float:
        values = sorted(
            sign * self._counters[row][idx] for row, idx, sign in self._cells(key)
        )
        mid = self.depth // 2
        if self.depth % 2:
            return float(values[mid])
        return (values[mid - 1] + values[mid]) / 2.0

    @property
    def total(self) -> int:
        return self._total

    @property
    def memory_bytes(self) -> int:
        # Bộ đếm Python int không cố định; báo theo mô hình int64 triển khai thật.
        return self.width * self.depth * 8
