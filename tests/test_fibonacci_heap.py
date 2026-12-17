import random
import unittest

from algo_playground.fibonacci_heap import FibonacciHeap


class TestFibonacciHeap(unittest.TestCase):
    def test_empty_and_single(self):
        h = FibonacciHeap()
        self.assertEqual(len(h), 0)
        self.assertFalse(h)
        self.assertEqual(h.root_count, 0)
        with self.assertRaises(IndexError):
            h.pop_min()
        with self.assertRaises(IndexError):
            h.peek_min()
        h.push(5, "a")
        self.assertEqual(h.peek_min(), (5, "a"))
        self.assertEqual(h.pop_min(), (5, "a"))
        self.assertEqual(len(h), 0)
        h.validate()

    def test_sorted_extraction_with_duplicates(self):
        rng = random.Random(7)
        keys = [rng.randrange(50) for _ in range(2000)]
        h = FibonacciHeap()
        for i, k in enumerate(keys):
            h.push(k, i)
        # Chưa pop lần nào: mọi node vẫn là gốc riêng (lười biếng thật).
        self.assertEqual(h.root_count, 2000)
        out = [h.pop_min()[0] for _ in range(len(h))]
        self.assertEqual(out, sorted(keys))
        h.validate()

    def test_random_ops_against_oracle(self):
        # Oracle: dict value->key; min tính bằng min() thẳng.
        rng = random.Random(42)
        for _trial in range(30):
            h = FibonacciHeap()
            handles, keys = {}, {}
            serial = 0
            for _step in range(400):
                op = rng.random()
                if op < 0.45 or not handles:
                    serial += 1
                    k = rng.randrange(1000)
                    handles[serial] = h.push(k, serial)
                    keys[serial] = k
                elif op < 0.65:
                    v = rng.choice(list(handles))
                    keys[v] -= rng.randrange(0, 500)
                    h.decrease_key(handles[v], keys[v])
                elif op < 0.80:
                    k, v = h.pop_min()
                    self.assertEqual(k, min(keys.values()))
                    del handles[v], keys[v]
                elif op < 0.90:
                    v = rng.choice(list(handles))
                    h.delete(handles[v])
                    del handles[v], keys[v]
                else:
                    other = FibonacciHeap()
                    for _ in range(rng.randrange(20)):
                        serial += 1
                        k = rng.randrange(1000)
                        handles[serial] = other.push(k, serial)
                        keys[serial] = k
                    h.meld(other)
                    self.assertEqual(len(other), 0)
                self.assertEqual(len(h), len(keys))
                if keys:
                    self.assertEqual(h.peek_min()[0], min(keys.values()))
            h.validate()
            out = [h.pop_min()[0] for _ in range(len(h))]
            self.assertEqual(out, sorted(keys.values()))

    def test_validate_after_every_op_small(self):
        rng = random.Random(3)
        h = FibonacciHeap()
        handles, keys = {}, {}
        for step in range(300):
            if rng.random() < 0.55 or not handles:
                k = rng.randrange(200)
                handles[step] = h.push(k, step)
                keys[step] = k
            elif rng.random() < 0.6:
                v = rng.choice(list(handles))
                keys[v] -= rng.randrange(0, 100)
                h.decrease_key(handles[v], keys[v])
            else:
                _k, v = h.pop_min()
                del handles[v], keys[v]
            h.validate()  # gồm bậc <= log_phi(n)+1 và cây con >= F_{d+2}

    def test_decrease_key_cascading_cuts_happen(self):
        # Dựng cây lớn bằng một pop_min (consolidate), rồi giảm khóa sâu
        # trong cây nhiều lần: phải xuất hiện cắt dây chuyền (marked).
        h = FibonacciHeap()
        handles = [h.push(i, i) for i in range(5000)]
        h.pop_min()  # consolidate thành ít cây bậc cao
        self.assertLess(h.root_count, 30)
        rng = random.Random(9)
        alive = handles[1:]
        for node in rng.sample(alive, 500):
            if node.alive:
                h.decrease_key(node, node.key - 100_000)
        self.assertGreater(h.stats.cuts, 0)
        self.assertGreater(h.stats.cascading_cuts, 0)
        h.validate()
        out = [h.pop_min()[0] for _ in range(len(h))]
        self.assertEqual(out, sorted(out))

    def test_meld_is_constant_and_empties_other(self):
        a, b = FibonacciHeap(), FibonacciHeap()
        for i in range(1000):
            a.push(2 * i, ("a", i))
            b.push(2 * i + 1, ("b", i))
        a.meld(b)
        self.assertEqual(len(a), 2000)
        self.assertEqual(len(b), 0)
        self.assertEqual(a.root_count, 2000)  # meld không consolidate
        out = [a.pop_min()[0] for _ in range(2000)]
        self.assertEqual(out, list(range(2000)))
        with self.assertRaises(ValueError):
            a.meld(a)

    def test_delete_arbitrary_and_min(self):
        h = FibonacciHeap()
        handles = [h.push(i, i) for i in range(100)]
        h.pop_min()  # consolidate để delete phải cắt khỏi cây thật
        h.delete(handles[50])
        h.delete(handles[1])  # node min hiện tại
        self.assertEqual(len(h), 97)
        self.assertEqual(h.peek_min(), (2, 2))
        h.validate()
        out = [h.pop_min()[0] for _ in range(len(h))]
        self.assertNotIn(50, out)
        self.assertEqual(out, sorted(out))

    def test_bad_handles_and_increase_rejected(self):
        h = FibonacciHeap()
        node = h.push(10, "x")
        with self.assertRaises(ValueError):
            h.decrease_key(node, 11)
        h.pop_min()
        with self.assertRaises(ValueError):
            h.decrease_key(node, 1)
        with self.assertRaises(ValueError):
            h.delete(node)

    def test_dijkstra_with_decrease_key(self):
        # Ứng dụng kinh điển: Dijkstra mà mỗi lần thư giãn là decrease_key.
        rng = random.Random(11)
        n = 300
        adj = [[] for _ in range(n)]
        for u in range(n):
            for _ in range(6):
                v = rng.randrange(n)
                w = rng.randrange(1, 50)
                adj[u].append((v, w))
        # Oracle Bellman-Ford đơn giản.
        dist = [float("inf")] * n
        dist[0] = 0
        for _ in range(n):
            changed = False
            for u in range(n):
                for v, w in adj[u]:
                    if dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        changed = True
            if not changed:
                break
        got = [float("inf")] * n
        got[0] = 0
        h = FibonacciHeap()
        handles = [h.push(got[i], i) for i in range(n)]
        done = [False] * n
        while h:
            d, u = h.pop_min()
            if done[u]:
                continue
            done[u] = True
            for v, w in adj[u]:
                if not done[v] and d + w < got[v]:
                    got[v] = d + w
                    h.decrease_key(handles[v], got[v])
        self.assertEqual(got, dist)


if __name__ == "__main__":
    unittest.main()
