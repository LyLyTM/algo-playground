import math
import random
import statistics
import unittest

from algo_playground.hydra_peers import (
    Peer,
    Shard,
    make_peers,
    make_shards,
    oracle_bound,
    simulate,
)


def _run(policy, k, seed, skill_sigma=0.5, **kwargs):
    shards = make_shards(random.Random(seed))
    peers = make_peers(random.Random(100 + seed), k, skill_sigma=skill_sigma,
                       **kwargs.pop("peer_kwargs", {}))
    return simulate(shards, peers, policy, seed=seed, **kwargs)


def _avg(policy, k, attr, seeds=range(5), **kwargs):
    return statistics.mean(getattr(_run(policy, k, s, **kwargs), attr)
                           for s in seeds)


class TestHydraPeers(unittest.TestCase):
    def test_lease_zero_delay_never_duplicates(self):
        for k in (2, 4, 8):
            for s in range(5):
                r = _run("lease", k, s, budget=40.0)
                self.assertEqual(r.duplicates, 0)
                self.assertEqual(r.duplicate_cost, 0.0)

    def test_single_peer_all_policies_identical(self):
        rewards = {_run(p, 1, 0, budget=40.0).reward
                   for p in ("independent", "board", "lease")}
        self.assertEqual(len(rewards), 1)

    def test_no_skill_diversity_no_gain_from_peers_at_fixed_budget(self):
        # Peer giống hệt nhau + lease: K peer chỉ chia nhau đúng tập mảnh mà
        # một peer tham lam chọn, thưởng không đổi, chỉ makespan giảm.
        r1 = _run("lease", 1, 0, skill_sigma=0.0, budget=40.0)
        r4 = _run("lease", 4, 0, skill_sigma=0.0, budget=40.0)
        self.assertAlmostEqual(r1.reward, r4.reward)
        self.assertLess(r4.makespan, r1.makespan)

    def test_independent_peers_hurt_at_fixed_budget(self):
        self.assertLess(_avg("independent", 8, "reward", budget=40.0),
                        _avg("independent", 1, "reward", budget=40.0))
        self.assertGreater(_avg("independent", 8, "duplicate_cost", budget=40.0),
                           _avg("independent", 2, "duplicate_cost", budget=40.0))

    def test_board_cuts_but_does_not_eliminate_duplicates(self):
        board_dup = _avg("board", 4, "duplicates", budget=40.0)
        indep_dup = _avg("independent", 4, "duplicates", budget=40.0)
        self.assertGreater(board_dup, 0)       # trùng in-flight còn nguyên
        self.assertLess(board_dup, indep_dup)

    def test_oracle_bound_is_a_ceiling_without_noise(self):
        for s in range(5):
            shards = make_shards(random.Random(s))
            peers = make_peers(random.Random(100 + s), 4, skill_sigma=0.5)
            bound = oracle_bound(shards, peers, 40.0)
            r = simulate(shards, peers, "lease", budget=40.0, seed=s)
            self.assertLessEqual(r.reward, bound + 1e-9)

    def test_oracle_bound_fractional_hand_case(self):
        shards = [Shard(value=10.0, work=5.0, topic=0),
                  Shard(value=9.0, work=3.0, topic=0)]
        peers = [Peer()]  # chi phí = work
        # Mật độ: 9/3=3 trước 10/5=2; ngân sách 4 -> 9 + (1/5)*10 = 11.
        self.assertAlmostEqual(oracle_bound(shards, peers, 4.0), 11.0)
        self.assertAlmostEqual(oracle_bound(shards, peers, 0.0), 0.0)
        self.assertLess(oracle_bound(shards, peers, 4.0),
                        oracle_bound(shards, peers, 8.0))

    def test_board_delay_reintroduces_lease_duplicates(self):
        self.assertEqual(_avg("lease", 4, "duplicates", budget=40.0,
                              board_delay=0.0), 0.0)
        self.assertGreater(_avg("lease", 4, "duplicates", budget=40.0,
                                board_delay=1.0), 0.0)
        self.assertLess(_avg("lease", 4, "reward", budget=40.0, board_delay=2.0),
                        _avg("lease", 4, "reward", budget=40.0, board_delay=0.0))

    def test_all_corrupted_means_zero_reward(self):
        r = _run("lease", 4, 0, budget=40.0, peer_kwargs={"error": 1.0})
        self.assertEqual(r.reward, 0.0)
        self.assertGreater(r.corrupted, 0)

    def test_verify_everything_is_a_tax_when_no_errors(self):
        lease = _avg("lease", 4, "reward", budget=40.0)
        verify = _avg("lease_verify", 4, "reward", budget=40.0,
                      verify_threshold=0.0)
        self.assertLess(verify, lease)

    def test_selective_verify_pays_when_errors_are_common(self):
        kw = {"peer_kwargs": {"error": 0.2}}
        lease = _avg("lease", 4, "reward", budget=40.0, **kw)
        selective = _avg("lease_verify", 4, "reward", budget=40.0,
                         verify_threshold=3.0, **kw)
        self.assertGreater(selective, lease)
        self.assertGreater(_avg("lease_verify", 4, "reopened", budget=40.0,
                                verify_threshold=3.0, **kw), 0)
        self.assertLess(_avg("lease_verify", 4, "corrupted", budget=40.0,
                             verify_threshold=3.0, **kw),
                        _avg("lease", 4, "corrupted", budget=40.0, **kw))

    def test_verify_threshold_infinite_equals_lease(self):
        kw = {"peer_kwargs": {"error": 0.2}}
        a = _run("lease", 4, 0, budget=40.0, **kw)
        b = _run("lease_verify", 4, 0, budget=40.0,
                 verify_threshold=math.inf, **kw)
        self.assertEqual(a.reward, b.reward)
        self.assertEqual(b.verified, 0)

    def test_finite_ttl_rescues_hung_shards(self):
        kw = dict(budget=None, deadline=12.0, hang_prob=0.1)
        locked = _avg("lease", 4, "reward", lease_ttl=math.inf, **kw)
        rescued = _avg("lease", 4, "reward", lease_ttl=2.0, **kw)
        self.assertGreater(rescued, locked)
        self.assertGreater(_avg("lease", 4, "hung", lease_ttl=2.0, **kw), 0)

    def test_short_ttl_is_pure_tax_without_hangs(self):
        kw = dict(budget=None, deadline=12.0)
        self.assertLess(_avg("lease", 4, "reward", lease_ttl=0.5, **kw),
                        _avg("lease", 4, "reward", lease_ttl=math.inf, **kw))
        self.assertGreater(_avg("lease", 4, "duplicates", lease_ttl=0.5, **kw), 0)

    def test_expensive_peers_sitting_out_helps_budget_hurts_makespan(self):
        kw = {"peer_kwargs": {"cost_rates": (0.5, 0.5, 2.0, 2.0),
                              "speeds": (0.7, 0.7, 1.4, 1.4)}}
        all_in = _avg("lease", 4, "reward", budget=40.0, **kw)
        sit_out = _avg("lease", 4, "reward", budget=40.0,
                       min_efficiency_ratio=0.6, **kw)
        self.assertGreater(sit_out, all_in)
        self.assertGreater(
            _avg("lease", 4, "makespan", budget=40.0,
                 min_efficiency_ratio=0.6, **kw),
            _avg("lease", 4, "makespan", budget=40.0, **kw))

    def test_budget_never_exceeded_without_noise(self):
        for policy in ("independent", "board", "lease", "lease_verify"):
            r = _run(policy, 4, 0, budget=40.0)
            self.assertLessEqual(r.cost, 40.0 + 1e-9)

    def test_hard_deadline_excludes_late_posts(self):
        shards = [Shard(value=10.0, work=9.0, topic=0)]
        peers = [Peer()]
        outcomes = set()
        for seed in range(50):
            r = simulate(shards, peers, "lease", budget=None, deadline=10.0,
                         duration_sigma=1.0, seed=seed)
            self.assertEqual(r.extractions, 1)
            outcomes.add(r.reward)
        self.assertEqual(outcomes, {0.0, 10.0})  # muộn thì mất thưởng

    def test_collected_values_sum_to_reward(self):
        shards = make_shards(random.Random(0))
        peers = make_peers(random.Random(100), 4, skill_sigma=0.5)
        r = simulate(shards, peers, "lease", budget=40.0, seed=0)
        self.assertAlmostEqual(sum(shards[s].value for s in r.collected),
                               r.reward)

    def test_deterministic_same_seed(self):
        a = _run("board", 4, 3, budget=40.0, duration_sigma=0.8)
        b = _run("board", 4, 3, budget=40.0, duration_sigma=0.8)
        self.assertEqual((a.reward, a.cost, a.duplicates),
                         (b.reward, b.cost, b.duplicates))

    def test_invalid_arguments_raise(self):
        shards, peers = make_shards(random.Random(0)), [Peer()]
        with self.assertRaises(ValueError):
            simulate(shards, peers, "telepathy", budget=40.0)
        with self.assertRaises(ValueError):
            simulate(shards, peers, "lease", budget=40.0, deadline=10.0)
        with self.assertRaises(ValueError):
            simulate(shards, peers, "lease", budget=None, deadline=None)


if __name__ == "__main__":
    unittest.main()
