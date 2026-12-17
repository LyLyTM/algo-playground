import random
import unittest

from algo_playground.fibonacci_heap import FibonacciHeap
from algo_playground.pairing_heap import PairingHeap


class TestPairingHeap(unittest.TestCase):
    def test_empty_and_single(self):
        for variant in ("two-pass", "multipass"):
            h = PairingHeap(variant)
            self.assertEqual(len(h), 0)
            self.assertFalse(h)
            self.assertEqual(h.root_degree, 0)
            with self.assertRaises(IndexError):
                h.pop_min()
            with self.assertRaises(IndexError):
                h.peek_min()
            h.push(5, "a")
            self.assertEqual(h.peek_min(), (5, "a"))
            self.assertEqual(h.pop_min(), (5, "a"))
            self.assertEqual(len(h), 0)
            h.validate()
        with self.assertRaises(ValueError):
            PairingHeap("lazy")

    def test_sorted_extraction_with_duplicates(self):
        rng = random.Random(7)
        keys = [rng.randrange(50) for _ in range(2000)]
        for variant in ("two-pass", "multipass"):
            h = PairingHeap(variant)
            for i, k in enumerate(keys):
                h.push(k, i)
            # Một cây duy nhất: gốc giữ mọi node còn lại làm con/cháu.
            self.assertGreater(h.root_degree, 0)
            out = [h.pop_min()[0] for _ in range(len(h))]
            self.assertEqual(out, sorted(keys))
            h.validate()

    def test_decreasing_insert_makes_chain(self):
        # Chèn giảm dần: mỗi node mới thắng link và nhận toàn bộ cây cũ
        # làm con duy nhất -> chuỗi sâu n, root_degree = 1.
        n = 500
        h = PairingHeap()
        for k in range(n, 0, -1):
            h.push(k, k)
        self.assertEqual(h.root_degree, 1)
        self.assertEqual([h.pop_min()[0] for _ in range(n)],
                         list(range(1, n + 1)))
        h.validate()

    def test_increasing_insert_makes_star(self):
        # Chèn tăng dần: gốc đầu tiên không bao giờ thua, mọi node sau
        # thành con trực tiếp của gốc -> sao n-1 con, pop đầu tiên phải
        # ghép n-2 cây con bằng pairing pass.
        n = 500
        h = PairingHeap()
        for k in range(n):
            h.push(k, k)
        self.assertEqual(h.root_degree, n - 1)
        self.assertEqual(h.pop_min(), (0, 0))
        self.assertEqual(h.stats.max_children, n - 1)
        self.assertEqual([h.pop_min()[0] for _ in range(n - 1)],
                         list(range(1, n)))
        h.validate()

    def test_random_ops_against_oracle(self):
        rng = random.Random(42)
        for variant in ("two-pass", "multipass"):
            for _trial in range(30):
                h = PairingHeap(variant)
                handles, keys = {}, {}
                next_value = 0
                for _step in range(400):
                    op = rng.random()
                    if op < 0.45 or not keys:
                        key = rng.randrange(10 ** 6)
                        handles[next_value] = h.push(key, next_value)
                        keys[next_value] = key
                        next_value += 1
                    elif op < 0.65:
                        value = rng.choice(list(keys))
                        new_key = keys[value] - rng.randrange(0, 10 ** 5)
                        h.decrease_key(handles[value], new_key)
                        keys[value] = new_key
                    elif op < 0.80:
                        value = rng.choice(list(keys))
                        self.assertEqual(h.delete(handles.pop(value)),
                                         (keys.pop(value), value))
                    elif op < 0.90:
                        # Meld một heap phụ nhỏ vào.
                        other = PairingHeap(variant)
                        for _ in range(rng.randrange(1, 8)):
                            key = rng.randrange(10 ** 6)
                            handles[next_value] = other.push(key, next_value)
                            keys[next_value] = key
                            next_value += 1
                        h.meld(other)
                        self.assertEqual(len(other), 0)
                    else:
                        expect = min(keys.values())
                        key, value = h.pop_min()
                        self.assertEqual(key, expect)
                        self.assertEqual(keys.pop(value), key)
                        del handles[value]
                    self.assertEqual(len(h), len(keys))
                    h.validate()
                    if keys:
                        self.assertEqual(h.peek_min()[0], min(keys.values()))
                out = [h.pop_min() for _ in range(len(h))]
                self.assertEqual([k for k, _ in out], sorted(keys.values()))

    def test_decrease_key_semantics(self):
        h = PairingHeap()
        a = h.push(10, "a")
        b = h.push(20, "b")
        c = h.push(30, "c")
        # Giảm nhưng vẫn >= cha: không cắt, thứ tự giữ nguyên.
        cuts = h.stats.cuts
        h.decrease_key(c, 25)
        self.assertEqual(h.stats.cuts, cuts)
        # Giảm xuống dưới gốc: cắt + link, thành gốc mới.
        h.decrease_key(c, 5)
        self.assertEqual(h.peek_min(), (5, "c"))
        h.validate()
        with self.assertRaises(ValueError):
            h.decrease_key(c, 6)  # tăng khóa
        self.assertEqual(h.pop_min(), (5, "c"))
        with self.assertRaises(ValueError):
            h.decrease_key(c, 1)  # handle hết hiệu lực
        with self.assertRaises(ValueError):
            h.delete(c)
        self.assertEqual([h.pop_min(), h.pop_min()],
                         [(10, "a"), (20, "b")])
        self.assertFalse(a.alive or b.alive)

    def test_delete_root_and_meld_errors(self):
        h = PairingHeap()
        handles = [h.push(k, k) for k in (3, 1, 2)]
        self.assertEqual(h.delete(handles[1]), (1, 1))  # xóa gốc
        self.assertEqual([h.pop_min(), h.pop_min()], [(2, 2), (3, 3)])
        with self.assertRaises(ValueError):
            h.meld(h)
        with self.assertRaises(ValueError):
            h.meld(PairingHeap("multipass"))
        empty = PairingHeap()
        h.meld(empty)  # meld heap rỗng là no-op
        self.assertEqual(len(h), 0)

    def test_dijkstra_against_fibonacci_heap(self):
        # Cùng đồ thị, pairing heap và Fibonacci heap phải cho cùng
        # khoảng cách; decrease-key là đường đi chính của cả hai.
        rng = random.Random(99)
        for _trial in range(20):
            n = 120
            adj = [[] for _ in range(n)]
            for u in range(n):
                for _ in range(rng.randrange(1, 8)):
                    v = rng.randrange(n)
                    if v != u:
                        adj[u].append((v, rng.randrange(1, 50)))

            def run(heap):
                dist = [float("inf")] * n
                dist[0] = 0
                handles = [heap.push(dist[i], i) for i in range(n)]
                done = [False] * n
                while heap:
                    d, u = heap.pop_min()
                    if done[u]:
                        continue
                    done[u] = True
                    for v, w in adj[u]:
                        if not done[v] and d + w < dist[v]:
                            dist[v] = d + w
                            heap.decrease_key(handles[v], dist[v])
                return dist

            expect = run(FibonacciHeap())
            for variant in ("two-pass", "multipass"):
                self.assertEqual(run(PairingHeap(variant)), expect)

    def test_stats_count_links(self):
        # push n node = đúng n-1 link (node đầu không link với ai);
        # pop hết sao tăng dần: pairing pass ghép n-1 con.
        n = 100
        h = PairingHeap()
        for k in range(n):
            h.push(k, k)
        self.assertEqual(h.stats.links, n - 1)
        self.assertEqual(h.stats.pop_links, 0)
        h.pop_min()
        # two-pass trên n-1 con: ceil((n-1)/2) cây sau pass đầu, gấp lại
        # tốn thêm ceil((n-1)/2)-1 link -> tổng n-2 link cho pop này.
        self.assertEqual(h.stats.pop_links, n - 2)


if __name__ == "__main__":
    unittest.main()
