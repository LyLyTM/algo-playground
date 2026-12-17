"""Test sparse attention dùng chung danh sách key (CubeSA)."""

import math
import unittest

from algo_playground.cube_sa import (
    Scene,
    adaptive_groups,
    attention,
    cube_groups,
    evaluate,
    full_attention,
    make_scene,
    pca_basis,
    project,
    select_adaptive,
    select_block,
    select_cube,
    select_per_query,
)


def small_scene(**kw):
    kw.setdefault("grid", (2, 4, 4))
    kw.setdefault("n_keys", 128)
    kw.setdefault("dim", 16)
    kw.setdefault("seed", 3)
    return make_scene(**kw)


class TestCubeSA(unittest.TestCase):
    def test_k_all_keys_equals_full(self):
        sc = small_scene()
        n = len(sc.keys)
        full = full_attention(sc)
        for sel in (select_per_query(sc, n), select_cube(sc, n, (2, 2, 2)),
                    select_block(sc, n, 16), select_adaptive(sc, n)):
            r = evaluate(sc, sel, full)
            self.assertAlmostEqual(r.rel_error, 0.0, places=9)
            self.assertAlmostEqual(r.retained_mass, 1.0, places=9)

    def test_cube_size_one_equals_per_query(self):
        sc = small_scene()
        cube = select_cube(sc, 16, (1, 1, 1))
        per = select_per_query(sc, 16)
        self.assertEqual(cube.per_query, per.per_query)

    def test_identical_queries_share_without_loss(self):
        # Mọi query giống hệt nhau: danh sách dùng chung = danh sách riêng.
        base = small_scene()
        sc = Scene(grid=base.grid, queries=[base.queries[0]] * len(base.queries),
                   positions=base.positions, keys=base.keys,
                   values=base.values, needle_keys=base.needle_keys,
                   scale=base.scale)
        cube = select_cube(sc, 16, (2, 2, 2), agg="mean")
        per = select_per_query(sc, 16)
        self.assertEqual(cube.per_query, per.per_query)

    def test_shared_list_is_identical_within_cube(self):
        sc = small_scene()
        sel = select_cube(sc, 16, (2, 2, 2))
        for group in sel.groups:
            first = sel.per_query[group[0]]
            for qi in group:
                self.assertEqual(sel.per_query[qi], first)

    def test_loads_accounting(self):
        # Cube 8 query, k=128 dùng chung: loads/query = 16, pairs = 128.
        sc = make_scene(seed=1)
        r = evaluate(sc, select_cube(sc, 128, (2, 2, 2)))
        self.assertAlmostEqual(r.loads_per_query, 16.0)
        self.assertAlmostEqual(r.pairs_per_query, 128.0)
        self.assertAlmostEqual(r.indexer_per_query, len(sc.keys) / 8)
        r_per = evaluate(sc, select_per_query(sc, 16))
        self.assertAlmostEqual(r_per.loads_per_query, 16.0)
        self.assertAlmostEqual(r_per.indexer_per_query, len(sc.keys))

    def test_needle_diluted_by_mean_rescued_by_max(self):
        # Ca tay: 8 query, một query khớp needle, bảy query khớp key chung.
        # Mean pha loãng needle dưới key chung; max giữ needle ở k=1.
        dim = 8
        q_needle = [1.0] + [0.0] * (dim - 1)
        q_common = [0.0, 1.0] + [0.0] * (dim - 2)
        queries = [q_needle] + [list(q_common) for _ in range(7)]
        keys = [list(q_needle), list(q_common)]
        values = [[1.0] * dim, [0.0] * dim]
        sc = Scene(grid=(1, 2, 4), queries=queries,
                   positions=[(0, i // 4, i % 4) for i in range(8)],
                   keys=keys, values=values, needle_keys=(0,), scale=10.0)
        mean_sel = select_cube(sc, 1, (1, 2, 4), agg="mean")
        max_sel = select_cube(sc, 1, (1, 2, 4), agg="max")
        self.assertEqual(mean_sel.per_query[0], [1])   # needle bị pha loãng
        self.assertEqual(max_sel.per_query[0], [0])    # max cứu needle

    def test_block_selects_whole_blocks(self):
        sc = small_scene()
        sel = select_block(sc, 20, block_size=16)
        for chosen in sel.per_query:
            # block cuối có thể lẻ (key needle ở cuối chuỗi)
            blocks = {i // 16 for i in chosen}
            for b in blocks:
                self.assertTrue(all(i in chosen
                                    for i in range(b * 16, (b + 1) * 16)
                                    if i < len(sc.keys)))

    def test_retained_mass_monotone_in_k(self):
        sc = small_scene()
        masses = [evaluate(sc, select_cube(sc, k, (2, 2, 2),
                                           agg="max")).retained_mass
                  for k in (4, 16, 64, 128)]
        self.assertEqual(masses, sorted(masses))
        for m in masses:
            self.assertTrue(0.0 <= m <= 1.0)

    def test_per_query_mass_dominates_cube_at_same_k(self):
        # Ở cùng k, top-k riêng từng query giữ khối lượng tối đa theo
        # định nghĩa; dùng chung không bao giờ thắng trục này.
        sc = small_scene()
        per = evaluate(sc, select_per_query(sc, 16)).retained_mass
        for agg in ("mean", "max", "logsumexp"):
            cube = evaluate(sc, select_cube(sc, 16, (2, 2, 2),
                                            agg=agg)).retained_mass
            self.assertLessEqual(cube, per + 1e-12)

    def test_equal_loads_cube_wins_when_queries_similar(self):
        # Cùng loads/query=16: cube 8 được k=128, per-query k=16.
        sc = make_scene(heterogeneity=0.0, seed=1)
        per = evaluate(sc, select_per_query(sc, 16))
        cube = evaluate(sc, select_cube(sc, 128, (2, 2, 2), agg="max"))
        self.assertAlmostEqual(per.loads_per_query, cube.loads_per_query)
        self.assertGreater(cube.retained_mass, per.retained_mass)
        self.assertLess(cube.rel_error, per.rel_error)

    def test_adaptive_extremes(self):
        sc = small_scene()
        # Ngưỡng vô cực: đúng cube cố định. Ngưỡng âm: tách tới từng query.
        fixed = adaptive_groups(sc, (2, 2, 2), float("inf"))
        self.assertEqual(fixed, cube_groups(sc.grid, (2, 2, 2)))
        singletons = adaptive_groups(sc, (2, 2, 2), -1.0)
        self.assertTrue(all(len(g) == 1 for g in singletons))
        sel = select_adaptive(sc, 16, (2, 2, 2), var_threshold=-1.0)
        self.assertEqual(sel.per_query, select_per_query(sc, 16).per_query)

    def test_adaptive_groups_partition_queries(self):
        sc = small_scene()
        groups = adaptive_groups(sc, (2, 4, 4), 0.2)
        flat = sorted(qi for g in groups for qi in g)
        self.assertEqual(flat, list(range(len(sc.queries))))

    def test_pca_basis_orthonormal_and_full_rank_exact(self):
        sc = small_scene()
        basis = pca_basis(sc.keys, 16)
        for i, b in enumerate(basis):
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in b)), 1.0,
                                   places=6)
            for other in basis[:i]:
                self.assertAlmostEqual(sum(x * y for x, y in zip(b, other)),
                                       0.0, places=6)
        # Chiếu đủ dim: tích vô hướng được bảo toàn.
        q, k = sc.queries[0], sc.keys[0]
        approx = sum(x * y for x, y in zip(project(q, basis),
                                           project(k, basis)))
        exact = sum(x * y for x, y in zip(q, k))
        self.assertAlmostEqual(approx, exact, places=6)

    def test_lowrank_indexer_loses_mass_but_big_k_buffers(self):
        sc = make_scene(seed=1)
        full_rank = evaluate(sc, select_per_query(sc, 16)).retained_mass
        low_rank = evaluate(sc, select_per_query(sc, 16, rank=8)).retained_mass
        self.assertLess(low_rank, full_rank)
        # Cùng indexer rank 8, cube k=128 đệm lỗi chọn tốt hơn k=16 riêng.
        cube = evaluate(sc, select_cube(sc, 128, (2, 2, 2), agg="max",
                                        rank=8)).retained_mass
        self.assertGreater(cube, low_rank)

    def test_heterogeneity_hurts_sharing(self):
        # Query càng khác nhau, cùng k dùng chung càng mất khối lượng.
        masses = []
        for het in (0.0, 0.8, 1.5):
            sc = make_scene(heterogeneity=het, seed=1)
            masses.append(evaluate(
                sc, select_cube(sc, 16, (2, 2, 2), agg="mean")).retained_mass)
        self.assertGreater(masses[0], masses[1])
        self.assertGreater(masses[1], masses[2])

    def test_determinism(self):
        a = make_scene(seed=5)
        b = make_scene(seed=5)
        self.assertEqual(a.queries, b.queries)
        self.assertEqual(a.keys, b.keys)
        self.assertEqual(select_cube(a, 16, (2, 2, 2)).per_query,
                         select_cube(b, 16, (2, 2, 2)).per_query)

    def test_empty_selection_zero_output(self):
        sc = small_scene()
        out = attention(sc, sc.queries[0], [])
        self.assertTrue(all(x == 0.0 for x in out))
        r = evaluate(sc, select_per_query(sc, 0))
        self.assertEqual(r.retained_mass, 0.0)
        self.assertEqual(r.loads_per_query, 0.0)

    def test_unknown_agg_raises(self):
        sc = small_scene()
        with self.assertRaises(ValueError):
            select_cube(sc, 16, (2, 2, 2), agg="median")


if __name__ == "__main__":
    unittest.main()
