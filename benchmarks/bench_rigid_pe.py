"""Benchmark mã hóa vị trí vật rắn SE(3) (mô phỏng RigidPE).

Chạy: python benchmarks/bench_rigid_pe.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algo_playground.rigid_pe import (  # noqa: E402
    IDENTITY,
    METHODS,
    Pose,
    Token,
    camera_tokens,
    compose,
    encode_key_rigid,
    encode_query_rigid,
    invariance_error,
    norm,
    random_content,
    random_pose,
    random_rotation,
    score,
    score_f32,
    score_pairwise_oracle,
    transform_token,
)


def main() -> None:
    rng = random.Random(0)
    cam = Pose(random_rotation(rng), (0.5, -0.3, 0.2))
    toks = camera_tokens(cam, grid=8)

    print("== 1. Bất biến hệ quy chiếu toàn cục (áp G ngẫu nhiên lên mọi tư thế) ==")
    g = random_pose(rng, trans_scale=3.0)
    for m in METHODS:
        print(f"  {m:14s} max|Δđiểm| = {invariance_error(m, toks, g, random.Random(1)):.3e}")
    print(f"  {'rigid+qk_norm':14s} max|Δđiểm| = "
          f"{invariance_error('rigid', toks, g, random.Random(1), qk_norm=True):.3e}"
          "   <- QK-norm phá bất biến")
    q, k = random_content(rng), random_content(rng)
    diff = max(abs(score("rigid", a, b, q, k) - score_pairwise_oracle(a, b, q, k))
               for a in toks for b in toks)
    print(f"  rigid phân tích vs oracle theo cặp: max|Δ| = {diff:.3e}")

    print("\n== 2. Aliasing: cùng (u,v) khác camera — đổi token key sang camera B ==")
    cam_b = Pose(random_rotation(rng), (2.0, 1.0, -1.0))
    toks_b = camera_tokens(cam_b, grid=8)
    for m in METHODS:
        diffs = [abs(score(m, toks[0], a, q, k) - score(m, toks[0], b, q, k))
                 for a, b in zip(toks, toks_b)]
        print(f"  {m:14s} |Δđiểm| TB = {sum(diffs)/len(diffs):.4f}  max = {max(diffs):.4f}")

    print("\n== 3. Dời cảnh ra xa gốc: chuẩn vector mã hóa + sai số float32 ==")
    print("  Dời (m) | ||q'||   | ||k'||   | sai số điểm float32")
    for d in (0, 1, 10, 100, 1000):
        shift = Pose(IDENTITY.R, (float(d), 0.0, 0.0))
        a, b = transform_token(shift, toks[0]), transform_token(shift, toks[1])
        err = abs(score_f32(a, b, q, k) - score("rigid", a, b, q, k))
        print(f"  {d:7d} | {norm(encode_query_rigid(a.pose, q)):8.2f} | "
              f"{norm(encode_key_rigid(b.pose, k)):8.2f} | {err:.3e}")

    print("\n== 4. Hệ số tỉ lệ độ dài s: chuẩn đổi độ nhạy tịnh tiến ==")
    print("  s     | ||q'||  | |Δđiểm| khi key dời 0,1 m (TB)")
    for s in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        diffs = []
        for a in toks[::8]:
            for b in toks[::8]:
                moved = Token(compose(Pose(IDENTITY.R, (0.1, 0.0, 0.0)), b.pose),
                              b.uv, b.depth)
                diffs.append(abs(score("rigid", a, moved, q, k, s)
                                 - score("rigid", a, b, q, k, s)))
        print(f"  {s:5.1f} | {norm(encode_query_rigid(toks[0].pose, q, s)):7.2f} | "
              f"{sum(diffs)/len(diffs):.4f}")

    print("\n== 5. Chi phí: mã hóa O(N d) vs bias tương đối theo cặp O(N^2) ==")
    print("  N     | mã hóa q/k (ms) | ma trận bias theo cặp (ms) | số float bias")
    for grid in (16, 32, 64):
        big = camera_tokens(cam, grid=grid)
        n = len(big)
        contents = [random_content(rng) for _ in range(n)]
        t0 = time.perf_counter()
        for t, c in zip(big, contents):
            encode_query_rigid(t.pose, c)
            encode_key_rigid(t.pose, c)
        t_enc = (time.perf_counter() - t0) * 1e3
        if n <= 256:
            t0 = time.perf_counter()
            for i, a in enumerate(big):
                for j, b in enumerate(big):
                    score_pairwise_oracle(a, b, contents[i], contents[j])
            t_pair = (time.perf_counter() - t0) * 1e3
            per_pair_ms = t_pair / (n * n)
            pair_str = f"{t_pair:10.1f}"
        else:
            pair_str = f"~{per_pair_ms * n * n:9.0f}*"  # ngoại suy từ N=256
        print(f"  {n:5d} | {t_enc:15.1f} | {pair_str:26s} | {n*n:,}")

    print("\n== 6. Nhiễu tư thế (độ sâu/ước lượng): sai số điểm rigid theo sigma ==")
    for sigma in (0.001, 0.01, 0.05, 0.2):
        r2 = random.Random(3)
        errs = []
        for t in toks:
            noisy = Token(Pose(t.pose.R, tuple(t.pose.t[i] + r2.gauss(0, sigma)
                                               for i in range(3))), t.uv, t.depth)
            errs.append(abs(score("rigid", toks[0], noisy, q, k)
                            - score("rigid", toks[0], t, q, k)))
        print(f"  sigma = {sigma:5.3f} m -> |Δđiểm| TB = {sum(errs)/len(errs):.4f}"
              "   (rope_2d: 0 — miễn nhiễm vì mù hình học)")


if __name__ == "__main__":
    main()
