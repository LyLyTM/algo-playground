"""Benchmark AstralCache thu nhỏ (arXiv:2612.26411): chọn đáp án bằng
Shapley game bằng chứng + admission học chéo entry.

Chạy: python benchmarks/bench_astral_cache.py
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.astral_cache import (  # noqa: E402
    Candidate,
    admission_curve,
    admission_stream,
    bayes_posterior,
    correct_reuse_at_error,
    exact_accuracy,
    exact_accuracy_bloc,
    margin_shapley,
    margin_top1,
    margin_vote,
    select_bayes,
    select_count,
    select_mean,
    select_shapley_max,
    select_shapley_sum,
    select_top1,
    select_vote,
    select_vote_capped,
    select_vote_dedup,
    shapley_by_answer,
    shapley_exact,
    shapley_max_game,
    shapley_mc,
)


def section(title):
    print(f"\n== {title} ==")


SELECTORS = {
    "top1": select_top1,
    "vote": select_vote,
    "count": select_count,
    "mean": select_mean,
    "shap_sum": select_shapley_sum,
    "shap_max": select_shapley_max,
    "vote_bayes": lambda c: select_vote(c, "bayes", n_answers=3),
    "bayes": lambda c: select_bayes(c, 3),
}


def main():
    section("1. Bằng chứng tập thể lật ứng viên dẫn trước hẹp + độ chính xác chính xác")
    cands = [Candidate(0.62, 0), Candidate(0.58, 1),
             Candidate(0.57, 1), Candidate(0.55, 1)]
    print("ứng viên:", [(c.score, c.answer) for c in cands])
    print("top1 chọn", select_top1(cands), "| vote", select_vote(cands),
          "| shap_sum", select_shapley_sum(cands),
          "| shap_max", select_shapley_max(cands),
          "| tổng Shapley theo đáp án",
          {a: round(v, 3) for a, v in shapley_by_answer(cands).items()})
    profiles = [
        [0.62, 0.58, 0.57, 0.55],
        [0.9, 0.6, 0.6, 0.6],
        [0.75] * 6,
        [0.95, 0.85, 0.7, 0.6, 0.55, 0.5],
        [0.55] * 6,
    ]
    print("hồ sơ độ tin cậy -> độ chính xác liệt kê chính xác (m=3 đáp án)")
    for rel in profiles:
        accs = {name: exact_accuracy(rel, 3, f) for name, f in SELECTORS.items()}
        print(rel, " ".join(f"{n}={a:.4f}" for n, a in accs.items()))

    section("2. Thang trọng số bằng chứng: score / log-odds / bayes / power")
    rng = random.Random(7)
    profs = [[round(rng.uniform(0.5, 0.95), 2) for _ in range(6)]
             for _ in range(12)]
    variants = {
        "vote_score": select_vote,
        "vote_logodds": lambda c: select_vote(c, "logodds"),
        "vote_bayes": lambda c: select_vote(c, "bayes", n_answers=3),
        "vote_pow2": lambda c: select_vote(c, "power", 2.0),
        "vote_pow3": lambda c: select_vote(c, "power", 3.0),
        "shap_sum": select_shapley_sum,
        "shap_max": select_shapley_max,
        "top1": select_top1,
        "bayes": lambda c: select_bayes(c, 3),
    }
    for name, f in variants.items():
        avg = sum(exact_accuracy(rel, 3, f) for rel in profs) / len(profs)
        print(f"{name:14s} độ chính xác TB 12 hồ sơ ngẫu nhiên = {avg:.4f}")

    section("3. Nhân bản ứng viên sai: điểm lật từng bộ chọn")
    for top, clone in [(0.95, 0.6), (0.8, 0.45)]:
        flips = {}
        for name, f in [("vote", select_vote), ("shap_sum", select_shapley_sum),
                        ("shap_max", select_shapley_max),
                        ("capped", select_vote_capped), ("top1", select_top1)]:
            flips[name] = next(
                (m for m in range(1, 31)
                 if f([Candidate(top, 0)] + [Candidate(clone, 1)] * m) == 1),
                None,
            )
        print(f"đúng {top} vs bản sao sai {clone}: lật tại số bản sao {flips}")
    for m in (1, 2, 3, 5, 9):
        phi = shapley_exact([0.95] + [0.6] * m, [0] + [1] * m)
        print(f"  {m} bản sao: phi dẫn đầu {phi[0]:.3f}, phi mỗi bản sao {phi[1]:.3f}")

    section("4. Bloc tương quan: bằng chứng tập thể đếm trùng")
    rel, bloc = [0.85, 0.7, 0.7, 0.7, 0.7], [1, 2, 3, 4]
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        accs = {
            name: exact_accuracy_bloc(rel, bloc, rho, 3, f)
            for name, f in [("top1", select_top1), ("vote", select_vote),
                            ("shap_max", select_shapley_max),
                            ("capped", select_vote_capped),
                            ("dedup", select_vote_dedup),
                            ("bayes", lambda c: select_bayes(c, 3))]
        }
        print(f"rho={rho:.2f} " + " ".join(f"{n}={a:.4f}" for n, a in accs.items()))

    section("5. Admission theo biên: tái sử dụng đúng ở cùng ngân sách lỗi")
    rng = random.Random(1)
    samples = {k: [] for k in ("top1", "vote", "shapley", "bayes_post")}
    for _ in range(6000):
        truth = rng.randrange(3)
        rels = [rng.uniform(0.45, 0.85) for _ in range(6)]
        cands = []
        for r in rels:
            a = truth if rng.random() < r else rng.choice(
                [x for x in range(3) if x != truth])
            cands.append(Candidate(r, a))
        samples["top1"].append((margin_top1(cands), select_top1(cands) == truth))
        samples["vote"].append((margin_vote(cands), select_vote(cands) == truth))
        samples["shapley"].append(
            (margin_shapley(cands), select_shapley_sum(cands) == truth))
        post = bayes_posterior(rels, [c.answer for c in cands], 3)
        samples["bayes_post"].append(
            (max(post), max(range(3), key=lambda a: post[a]) == truth))
    for name, s in samples.items():
        acc = sum(ok for _, ok in s) / len(s)
        budgets = " ".join(
            f"err<={b:.0%}: {correct_reuse_at_error(s, b):.4f}"
            for b in (0.10, 0.05, 0.02, 0.01))
        print(f"{name:11s} acc={acc:.4f} tái sử dụng đúng {budgets}")

    section("6. Admission học chéo entry: entry mới mượn lịch sử nhóm")
    rel_g, w_g = [0.98, 0.92, 0.75, 0.55], [0.4, 0.3, 0.2, 0.1]
    for new_frac in (0.0, 0.5, 1.0):
        s = admission_stream(rel_g, w_g, 40000, new_fraction=new_frac, seed=3)
        print(f"tỉ lệ entry mới {new_frac:.1f}: " + " ".join(
            f"{k}={correct_reuse_at_error(v, 0.05):.4f}" for k, v in s.items())
            + "  (tái sử dụng đúng, lỗi <= 5%)")
    pre = admission_stream(rel_g, w_g, 40000, seed=3)
    tau = max(((cr, t) for t, _r, err, cr in admission_curve(pre["pooled"])
               if err <= 0.05), default=(0.0, 1.0))[1]
    post = admission_stream(rel_g, w_g, 40000, seed=3,
                            shifted_reliability=[0.85, 0.8, 0.6, 0.5])
    admitted = [ok for conf, ok in post["pooled"] if conf >= tau]
    print(f"dịch chuyển độ tin cậy nhóm, ngưỡng pooled cố định tau={tau:.3f} "
          f"(hiệu chuẩn lỗi<=5%): tái sử dụng {len(admitted)/40000:.3f}, "
          f"lỗi thực {1 - sum(admitted)/len(admitted):.3f}")
    print("quét lại ngưỡng sau dịch chuyển (lỗi<=5%): " + " ".join(
        f"{k}={correct_reuse_at_error(v, 0.05):.4f}" for k, v in post.items()))

    section("7. Chi phí tính Shapley: liệt kê 2^k vs dạng đóng vs lấy mẫu hoán vị")
    rng = random.Random(5)
    for k in (6, 10, 14, 18):
        w = [rng.uniform(0.4, 0.99) for _ in range(k)]
        a = [rng.randrange(3) for _ in range(k)]
        t0 = time.perf_counter()
        shapley_exact(w, a)
        t_exact = time.perf_counter() - t0
        t0 = time.perf_counter()
        shapley_max_game(w)
        t_closed = time.perf_counter() - t0
        print(f"k={k:2d} liệt kê {t_exact*1000:9.2f} ms | dạng đóng max-game "
              f"{t_closed*1000:7.3f} ms")
    w = [rng.uniform(0.4, 0.99) for _ in range(12)]
    a = [rng.randrange(3) for _ in range(12)]
    exact = shapley_exact(w, a)
    for perms in (50, 200, 1000, 5000):
        mc = shapley_mc(w, a, perms, random.Random(6))
        rmse = math.sqrt(sum((p - q) ** 2 for p, q in zip(exact, mc)) / len(w))
        print(f"MC {perms:5d} hoán vị: RMSE phi = {rmse:.4f}")


if __name__ == "__main__":
    main()
