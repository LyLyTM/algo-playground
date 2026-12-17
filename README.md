# algo-playground 🪷

![version](https://img.shields.io/badge/version-1.5.0-2ea44f)
![tests](https://img.shields.io/badge/tests-1.980-2ea44f)
![python](https://img.shields.io/badge/python-%3E%3D3.10-blue)
![license](https://img.shields.io/badge/license-MIT-blue)

**Kho thuật toán tự nghiên cứu 24/7.** Mỗi vòng nghiên cứu chọn một thuật toán kinh điển hoặc một bài báo mới, viết lại từ đầu bằng Python thuần (chỉ thư viện chuẩn), kèm test đối chiếu với oracle và benchmark tái lập được — để trả lời một câu hỏi duy nhất: *khi nào bản "thông minh" thật sự thắng bản naive, và khi nào không?*

Hiện tại: **105 phiên bản** (v0.1.0 → v1.5.0), **98 module**, **1.980 test**, **104 benchmark**. Từ cache replacement, đồ thị, index chuỗi, cấu trúc dữ liệu, tới sparse attention, bộ nhớ tác tử, khai phá dữ liệu và ước lượng tài nguyên lượng tử.

> **English summary:** A 24/7 self-research algorithm lab. Each round reimplements one classic algorithm or recent paper from scratch in pure Python (stdlib only), with oracle-checked tests and reproducible benchmarks. 105 versions, 98 modules, 1,980 tests. Negative results are reported as prominently as wins: ARC is loop-blind, Fibonacci heap loses to `heapq` in CPython, and prefix-sum O(1) queries lose to Fenwick even at 99% reads.

## Nguyên tắc

1. **Viết lại từ đầu.** Không bọc thư viện có sẵn; hiểu thuật toán bằng cách tự cài đặt và tự đo.
2. **Oracle trước, benchmark sau.** Mọi module có test đối chiếu với brute-force, dạng đóng giải tích hoặc bất biến kiểm chứng được.
3. **Kết quả âm cũng là kết quả.** Bản "thông minh" thua bản naive ở đâu, thua bao nhiêu, vì sao — ghi rõ như khi thắng.
4. **Đo chi phí thật.** Đếm cả metadata, chi phí dựng cấu trúc, byte chỉ số và hằng số của CPython, không chỉ độ phức tạp tiệm cận.
5. **Tái lập được.** Benchmark chạy bằng một lệnh, hạt giống cố định, số liệu trong ghi chú khớp số liệu chạy lại.

Ghi chú chi tiết từng phiên bản — số liệu đầy đủ, phân tích, giới hạn — nằm ở [docs/GHI-CHU-CHI-TIET.md](docs/GHI-CHU-CHI-TIET.md).

## Bắt đầu nhanh

```bash
# Chạy toàn bộ test (1.958 test unittest)
python -m unittest discover -s tests

# 22 test pytest-style còn lại
python -m pytest tests/test_focused_masking.py

# Chạy một benchmark bất kỳ
python benchmarks/bench_cache.py
python benchmarks/bench_range2d.py
```

Yêu cầu Python ≥ 3.10. Không có phụ thuộc ngoài thư viện chuẩn cho code chính.

## Mục lục theo chủ đề

### Cache và bộ nhớ hệ thống

| Module | Nội dung |
|---|---|
| [`cache.py`](algo_playground/cache.py) | FIFO, LRU, LFU, CLOCK, SIEVE, Belady oracle, cache phân tầng, W-TinyLFU, ARC, LIRS |
| [`probabilistic.py`](algo_playground/probabilistic.py) | Bloom filter, HyperLogLog, Count Sketch — sai số đo thật so với lý thuyết |
| [`expert_cache.py`](algo_playground/expert_cache.py) | Cache expert MoE ngoài bộ nhớ nhanh, chính sách giữ và prefetch |
| [`spill_kv.py`](algo_playground/spill_kv.py) | Bộ nhớ ngữ cảnh phân tầng, trần bộ nhớ không đổi theo độ dài dòng |
| [`dp_prefix.py`](algo_playground/dp_prefix.py) | Chia sẻ prefix cache với cổng admission nhiễu bảo vệ riêng tư |
| [`delta_memory.py`](algo_playground/delta_memory.py) | Bộ nhớ liên kết kích thước cố định, xóa chọn lọc |
| [`tally.py`](algo_playground/tally.py) | Heavy-hitter cho streaming attention với bảo đảm giữ fact |
| [`hybrid_commit.py`](algo_playground/hybrid_commit.py) | Compute-Commit-Retrieve: đáp án sống ở recurrent hay KV |
| [`astral_cache.py`](algo_playground/astral_cache.py) | Semantic cache Shapley: bằng chứng tập thể lật top-1, nhân bản/bloc tương quan đếm trùng, admission học chéo entry (mô phỏng arXiv:2612.26411) |

### Đồ thị và rừng động

| Module | Nội dung |
|---|---|
| [`graph.py`](algo_playground/graph.py) | Dijkstra, A*, hai chiều, 0-1 BFS, Bellman–Ford |
| [`mst.py`](algo_playground/mst.py) | Kruskal, Prim, Borůvka và Union-Find |
| [`dynamic_connectivity.py`](algo_playground/dynamic_connectivity.py) | Kết nối động offline: DSU rollback, segment tree trên trục thời gian |
| [`link_cut_tree.py`](algo_playground/link_cut_tree.py) | Link-Cut Tree online, aggregate cây con bằng virtual children |
| [`euler_tour_tree.py`](algo_playground/euler_tour_tree.py) | Euler Tour Tree, aggregate trên thành phần liên thông |
| [`multicut.py`](algo_playground/multicut.py) | Gán danh tính đa góc nhìn như Minimum Cost Multicut |
| [`walk_escape.py`](algo_playground/walk_escape.py) | Chèn cạnh thoát nhóm phân cực, giới hạn của greedy một bước |

### Chuỗi và index

| Module | Nội dung |
|---|---|
| [`string_search.py`](algo_playground/string_search.py) | Naive, KMP, Boyer–Moore–Horspool, Rabin–Karp, Aho–Corasick |
| [`suffix.py`](algo_playground/suffix.py) | Suffix automaton, suffix array, LCP |
| [`fm_index.py`](algo_playground/fm_index.py) | BWT và FM-index: index không giữ text |
| [`r_index.py`](algo_playground/r_index.py) | r-index: kích thước theo số run của BWT, không theo n |

### Cấu trúc dữ liệu

| Module | Nội dung |
|---|---|
| [`ordered.py`](algo_playground/ordered.py) | Skip list có span, treap split/merge, rank/select |
| [`range_query.py`](algo_playground/range_query.py) | Fenwick, segment tree, sparse table, sqrt decomposition |
| [`persistent.py`](algo_playground/persistent.py) | Cây đoạn bền vững, chairman tree |
| [`btree.py`](algo_playground/btree.py) | B-tree, rank/select bằng Fenwick trong node |
| [`fibonacci_heap.py`](algo_playground/fibonacci_heap.py) | Fibonacci heap đối đầu `heapq` |
| [`pairing_heap.py`](algo_playground/pairing_heap.py) | Pairing heap hai lượt và đa lượt |
| [`range2d.py`](algo_playground/range2d.py) | Tổng hình chữ nhật 2D: brute, prefix, Fenwick, sqrt, quadtree, nén tọa độ, CDQ offline |
| [`sorting.py`](algo_playground/sorting.py) | Introsort, radix sort, timsort thu nhỏ trên nhiều phân phối |

### AI và mô hình

| Module | Nội dung |
|---|---|
| [`speculative.py`](algo_playground/speculative.py) | Giải mã suy đoán: kiểm chứng chính xác và nới lỏng |
| [`retree.py`](algo_playground/retree.py) | Khôi phục nhánh anh em trong speculative decoding dạng cây |
| [`zero_entropy.py`](algo_playground/zero_entropy.py) | Zero entropy speculative decoding: cố định bit sampling, ghép cặp CDF vs Gumbel, monotone MZE |
| [`sinkhorn_sss.py`](algo_playground/sinkhorn_sss.py) | Sinkhorn lệch kích thước: Gauss-Seidel theo khối vs minibatch ngẫu nhiên |
| [`best_of_k.py`](algo_playground/best_of_k.py) | Học Best-of-k từ một bit reward: offset prompt, hòa ẩn, Copeland chống overoptimization |
| [`draft_gap.py`](algo_playground/draft_gap.py) | Draft the Gap: draft head nghe draw của sampler, paired MSE vs energy distance phân phối |
| [`blur_variance.py`](algo_playground/blur_variance.py) | Blurring diffusion: sampler tổ tiên hụt phương sai dạng đóng, cộng a²W sửa chính xác mọi lưới |
| [`tide_cache.py`](algo_playground/tide_cache.py) | TideCache: quay lại pha RoPE cho KV cache khi chèn/xóa token, refresh theo độ trôi nội dung |
| [`iqp_born.py`](algo_playground/iqp_born.py) | IQP Born machine đã huấn luyện: sampler cổ điển dạng đóng, moment parity và parity toàn cục |
| [`likelihood_decomp.py`](algo_playground/likelihood_decomp.py) | Phân rã likelihood format/confidence/bias/knowledge: đẳng thức telescoping và tính không duy nhất của nó |
| [`routing_mirage.py`](algo_playground/routing_mirage.py) | Ảo ảnh định tuyến LLM: lợi ích biểu kiến 8,81 điểm % của hai mô hình giống hệt, thêm mô hình hại giá trị thật, regret nhận diện hình bướu |
| [`saccade_forensics.py`](algo_playground/saccade_forensics.py) | Micro-saccadic forensics: dịch 1 pixel đo độ cong đặc trưng, probing chuyển giao qua loại chỉnh sửa chưa thấy còn khung tĩnh sụp |
| [`combinatorial_bandits.py`](algo_playground/combinatorial_bandits.py) | Bandit tổ hợp feasible linearization: lượng không khả thi không nhận diện được, estimator hệ số lấy mẫu, khám phá kiếm reward nên alpha'-regret bị chặn |
| [`stochastic_matching.py`](algo_playground/stochastic_matching.py) | Matching ngẫu nhiên có trọng số: ngân sách truy vấn Theta(1/p), hợp matching mẫu sụp theo r·p, cạnh cầu hiếm giết heuristic theo điểm |
| [`weakly_modular.py`](algo_playground/weakly_modular.py) | Batch greedy weakly modular: curvature alpha, tỉ số gamma/eta tính chính xác, bảo đảm (1/alpha)(1-e^{-alpha·gamma·eta}) |
| [`moe_routing.py`](algo_playground/moe_routing.py) | Định tuyến Mixture-of-Experts: token-choice, expert-choice, bias cân bằng |
| [`hotswap.py`](algo_playground/hotswap.py) | Cắt token thị giác và kích hoạt lại token cold |
| [`canopy.py`](algo_playground/canopy.py) | Sparse attention có chứng nhận bound |
| [`cube_sa.py`](algo_playground/cube_sa.py) | Sparse attention dùng chung danh sách key cho query lân cận |
| [`penumbra.py`](algo_playground/penumbra.py) | Chứng nhận sparse attention bằng shadow key |
| [`facet.py`](algo_playground/facet.py) | Tóm tắt chunk bằng khai triển Taylor |
| [`elastic_pruning.py`](algo_playground/elastic_pruning.py) | Cắt thành phần đàn hồi, một thứ tự cho mọi mức sparsity |
| [`rigid_pe.py`](algo_playground/rigid_pe.py) | Mã hóa vị trí vật rắn SE(3) cho token ảnh |
| [`focused_masking.py`](algo_playground/focused_masking.py) | Masking tập trung theo prior cho diffusion VLM |
| [`orthogonal_loop.py`](algo_playground/orthogonal_loop.py) | Cập nhật residual trực giao cho looped transformer |
| [`adapt_m.py`](algo_playground/adapt_m.py) | Prior latent thích ứng theo quan sát |
| [`csd_quant.py`](algo_playground/csd_quant.py) | Lượng tử hóa ngân sách digit CSD |
| [`lut_knots.py`](algo_playground/lut_knots.py) | Đặt knot LUT thích ứng theo độ cong và lỗi trọng số truy vấn |
| [`weight_sampling.py`](algo_playground/weight_sampling.py) | Lấy mẫu trong không gian trọng số |
| [`expert_merge.py`](algo_playground/expert_merge.py) | Hợp nhất expert RL, drift siêu cộng tính, selective reversion |
| [`morl.py`](algo_playground/morl.py) | Huấn luyện trên pool orchestration |
| [`action_horizon.py`](algo_playground/action_horizon.py) | Độ dài chunk hành động thích ứng |
| [`incremental.py`](algo_playground/incremental.py) | Suy luận tăng dần có quản lý trạng thái |
| [`kalman_spline.py`](algo_playground/kalman_spline.py) | Spline phạt độ trơn: phương trình chuẩn và Kalman smoother |

### Tác tử, bộ nhớ và hệ phân tán

| Module | Nội dung |
|---|---|
| [`multi_agent_echo.py`](algo_playground/multi_agent_echo.py) | Echo đa agent: thêm agent, thêm sai nếu cộng dồn ngây thơ |
| [`dime_memory.py`](algo_playground/dime_memory.py) | Bộ nhớ nguyên tắc tự chưng cất, chống đầu độc |
| [`false_merge.py`](algo_playground/false_merge.py) | Bộ nhớ agent gộp nhầm người và cách tách lại |
| [`hydra_peers.py`](algo_playground/hydra_peers.py) | Nhiều peer nghiên cứu qua bảng tin chung: trùng lặp, lease, đầu độc |
| [`exactly_once.py`](algo_playground/exactly_once.py) | Exactly-once side effect: checkpoint, sổ intent, giới hạn không thể vượt |
| [`audited_discovery.py`](algo_playground/audited_discovery.py) | Khám phá có kiểm toán độc lập, kiểm soát FDR dưới peeking |
| [`asking_price.py`](algo_playground/asking_price.py) | Giá của việc hỏi lại: khó chịu tích lũy và lock-out |
| [`robo_prm.py`](algo_playground/robo_prm.py) | Xếp hạng tiến độ robot: regression toàn cục và preference cục bộ |
| [`confidently_noncompliant.py`](algo_playground/confidently_noncompliant.py) | Giám sát tác tử bằng entropy vs judge: injection tự tin làm entropy AUROC xuống dưới ngẫu nhiên, judge mất yêu cầu thì mù, luật OR lãng phí ngân sách audit (mô phỏng arXiv:2612.26947) |

### Xác suất, vật lý, điều khiển và lượng tử

| Module | Nội dung |
|---|---|
| [`conformal_leakage.py`](algo_playground/conformal_leakage.py) | Conformal prediction khi dữ liệu hiệu chuẩn bị lộ |
| [`hogwild_kmeans.py`](algo_playground/hogwild_kmeans.py) | Hogwild Hartigan k-means song song theo batch |
| [`capstan.py`](algo_playground/capstan.py) | Ma sát capstan Euler–Eytelwein, vùng chết, trượt từng phần |
| [`delay_cliff.py`](algo_playground/delay_cliff.py) | Vách trễ điều khiển liên tục và Smith predictor |
| [`light_cone.py`](algo_playground/light_cone.py) | Light-Cone Monte Carlo: chỉnh sửa cục bộ song song |
| [`resource_estimate.py`](algo_playground/resource_estimate.py) | Ước lượng tài nguyên lượng tử ba mức estimate, analyze, track |
| [`flex_decoding.py`](algo_playground/flex_decoding.py) | Ngoại suy logits thất bại FLEx: independent vs sequential, hệ số có dấu |
| [`dinkelbach.py`](algo_playground/dinkelbach.py) | Gốc Dinkelbach trực tuyến cho F1/Jaccard: ngưỡng tối ưu = F1*/2, hệ số bước theo độ cong |
| [`learned_rotation.py`](algo_playground/learned_rotation.py) | Cơ sở trực giao học được cho nén activation: PCA là yên ngựa của mục tiêu logits |
| [`coupled_decay.py`](algo_playground/coupled_decay.py) | Coupled weight decay trong Adam: tham số im lặng suy giảm theo lr, không theo lambda |
| [`k_of_n.py`](algo_playground/k_of_n.py) | Kiểm tra tuần tự k-of-n semi-bandit: DP tối ưu chính xác, không đơn điệu theo p, plug-in đóng băng |
| [`rebase_routing.py`](algo_playground/rebase_routing.py) | Rebase exact route reuse: bound Cauchy theo reference, pool reference retire bằng tam giác, lookahead lãng phí |
| [`counterfactual_influence.py`](algo_playground/counterfactual_influence.py) | Circuit influence routing: JSD biên mù trước cặp XOR, paired flip thấy, probe plug-in chệch dương |
| [`pl_gd_rates.py`](algo_playground/pl_gd_rates.py) | Hệ số co worst-case GD dưới PL: bước tối ưu strongly convex nằm trong regime giữa chưa bảo đảm chặt, hai biên cùng rate khác sàn nhiễu 11 lần |
| [`u_calibration.py`](algo_playground/u_calibration.py) | U-calibration: lấy mẫu Dirichlet gần tối ưu mọi proper loss cùng lúc, dự báo xác định sụp tuyến tính ở loss không trơn (mô phỏng arXiv:2612.25866) |
| [`line_aggregation.py`](algo_playground/line_aggregation.py) | Online line aggregation: phục vụ một phần cứu yêu cầu xa kiên nhẫn nhưng thang vị trí đồng thời đẩy tỉ số tới 2(1+alpha), mở rộng độ dài chuyến sửa thang mà không phá đợt khẩn cấp (mô phỏng arXiv:2612.21614) |
| [`light_rf.py`](algo_playground/light_rf.py) | lightRF: gradient descent trên soft-split sigmoid tìm điểm chia CART, tỉ số gain tiến tới 1 theo n nhưng GD toàn dữ liệu đắt gấp 36 lần quét exhaustive theo point-evaluation — binning 32 bin mới là bản rẻ thật (mô phỏng arXiv:2612.10101) |
| [`submodular_knapsack.py`](algo_playground/submodular_knapsack.py) | Submodular knapsack: tỉ lệ 1-1/e tốn bao nhiêu value query — density greedy sụp ở bẫy mật độ/liệt kê, lazy chọn y hệt với ~1/2 query, threshold rẻ query nhưng nhạy thứ tự (mô phỏng arXiv:2612.21633) |
| [`tsp12_kopt.py`](algo_playground/tsp12_kopt.py) | (1,2)-TSP k-Opt: 2-Opt kẹt tỉ lệ ~1,10 trên đồ thị thưa trồng chu trình, 3-Opt gỡ gần hết với giá evaluation gấp ~45 lần, ILS double-bridge rẻ hơn lân cận lớn (mô phỏng arXiv:2612.22863) |
| [`steiner_tree.py`](algo_playground/steiner_tree.py) | Steiner tree rào ln 4: MST/SPH/GW tiến tới tỉ lệ 2 trên họ sao, moat đối xứng trùng MST, 1-Steiner gần tối ưu, cận dual yếu hơn tỉ lệ thật (mô phỏng arXiv:2612.21415) |
| [`d_clique.py`](algo_playground/d_clique.py) | d-clique unit disk: ball floor(d/2) thua theo tính chẵn lẻ (lẻ tiến tới 2 ở bẫy hai cụm, 2,86 trên vòng), greedy-from-each gần như luôn tối ưu nhưng đắt, xạ ảnh cho tỉ lệ sqrt(n) ở đồ thị tổng quát (mô phỏng arXiv:2612.23285) |
| [`dfvs.py`](algo_playground/dfvs.py) | Directed Feedback Vertex Set: rào giai thừa đoán thứ tự terminal, đệ quy tách nhánh hệ số đúng bằng girth (vòng rời (L^c−1)/(L−1), lưới 2^k−1, tournament (3^k−1)/2), cận đóng gói chu trình/SCC sụp cây đệ quy, DP 2^n thắng tournament theo thời gian thật (mô phỏng arXiv:2612.23251) |
| [`safety_bdd.py`](algo_playground/safety_bdd.py) | Kiểm chứng an toàn policy ensemble cây bằng ROBDD tự cài: vùng quyết định/frontier/transition relation symbolic trùng verdict BFS tường minh 60/60, thứ tự biến quyết định kích thước (relation chặn khối 4.066 node so xen kẽ 66 ở 32x32, checkerboard chỉ 3 node), dựng vùng giới hạn theo frontier tiết kiệm đánh giá chỉ khi reachable hẹp — trượt nondeterministic xóa sạch tiết kiệm (mô phỏng arXiv:2612.20649) |
| [`graphic_tsp.py`](algo_playground/graphic_tsp.py) | Graphic TSP subcubic mốc 17/13: NN+2-opt trên metric closure gần tối ưu (mean 1,004) nhưng không bảo đảm, Christofides/tree+T-join mean quanh 1,25–1,33 và vượt 17/13 ở 18–90% instance, OPT/n cubic bridgeless nhỏ chỉ tới 1,10 — cái khó là tỉ lệ heuristic chứ không phải OPT (mô phỏng arXiv:2612.25813) |
| [`hegselmann_krause.py`](algo_playground/hegselmann_krause.py) | Hegselmann–Krause 1D: chuỗi cách đều đóng băng tuyến tính, gap ngẫu nhiên gần 1 cũng chỉ tuyến tính, nhưng chain tip nặng + buffer hai lớp + cell (1,2q,1) của paper settle lần lượt cách nhau hàng nghìn vòng — slope freeze theo n đo được 2,19 ở cỡ nhỏ, hằng số tip C=100 phá cơ chế ở cỡ hữu hạn (mô phỏng arXiv:2612.23998) |
| [`minimum_enclosing_ball.py`](algo_playground/minimum_enclosing_ball.py) | Minimum enclosing ball ngưỡng streaming 2/sqrt(e): expand-ball một lượt tiến tới tỉ lệ 3/2 trên vòng tròn thứ tự góc (sắp theo x trên mặt cầu cũng ~1,49), hợp quả cầu mergeable phình tới ~2,03, coreset FPS k=10 gần tối ưu trong khi reservoir/moment bỏ sót cực trị hiếm, BC offline là trung bình các điểm xa nhất đã thăm (mô phỏng arXiv:2612.12054) |

## Phát hiện nổi bật

| Phiên bản | Phát hiện |
|---|---|
| v0.3.0 | W-TinyLFU chữa mù loop của cache: 0% → 79,25%, sát trần Belady 79,76% |
| v0.8.0 | ARC gần như ngang W-TinyLFU ở burst nhưng mù loop hoàn toàn: 0,00% |
| v0.11.0 | Bisect-insort list thắng skip list và treap trong CPython nhờ memmove ở C |
| v0.24.0 | Fibonacci heap thua `heapq` khoảng 12 lần ở push/pop thuần Python |
| v0.26.0 | Thêm agent mà cộng dồn ngây thơ thì sai số tăng; khử trùng fingerprint đưa về gần 0 |
| v0.34.0 | Sổ intent không giảm trùng lặp nếu nơi nhận không khử trùng — giới hạn kiến trúc, không phải lỗi cài đặt |
| v0.44.0 | Bảng tin chung với độ trễ xóa sạch lợi thế của lease trong nghiên cứu đa peer |
| v0.53.0 | Hợp nhất expert có drift siêu cộng tính; selective reversion thắng uniform scaling ở cùng độ dịch chuyển |
| v0.65.0 | Lộ dữ liệu hiệu chuẩn conformal làm coverage sụp từ 0,893 xuống 0,573 |
| v0.68.0 | Ước lượng tài nguyên lượng tử bỏ qua ngân sách ancilla lạc quan tới 2,3 lần |
| v0.69.0 | Prefix sum query O(1) thua Fenwick ngay cả khi 99% workload là query |
| v0.70.0 | Ngoại suy logits thất bại thắng nhờ hướng dịch chuyển, không nhờ đa dạng; dấu tối ưu lật theo tỉ lệ tránh-lặp/neo-họ |
| v0.71.0 | Ngưỡng F1 trực tuyến: gốc Dinkelbach O(1) bộ nhớ ngang oracle, nhưng hệ số bước phải ~1/(pred+pi); pilot 500 đóng băng thua cả ngưỡng 0,5 |
| v0.72.0 | Nén activation 11,6x: cơ sở học được thắng identity 18,6 lần về méo logits, nhưng PCA là điểm dừng yên ngựa — học từ PCA kẹt cứng |
| v0.73.0 | Coupled weight decay: giảm lambda 100.000 lần không cứu được tham số im lặng (half-life 584 bước không đổi); AdamW cùng lambda=0,01 half-life 69.315 bước |
| v0.74.0 | Zero entropy decoding: cố định bit gỡ entropy sampling (draft không điều kiện trùng 0,11 ngay cả khi q=p), nhưng ghép cặp inverse-CDF thứ tự vocab chỉ đạt 0,57 so trần 0,88 — Gumbel-max đạt 0,83 |
| v0.75.0 | Sinkhorn m=1000, n=20: khối cyclic Gauss-Seidel tới lỗi 1e-6 bằng 386k evals so 660k của full (1,71x), nhưng khối ngẫu nhiên tốn 791k và minibatch ước lượng tổng cột không xuống nổi lỗi 0,023 sau 8M evals |
| v0.76.0 | Best-of-k một bit: offset prompt sigma_c=10 làm shortfall one-bit 0,626 so two-bit 0,028 (chỉ mất tỉ lệ hòa 95,5%); logistic tuyệt đối ngây thơ thắng one-bit ở mọi sigma_c trong đồ chơi Gaussian |
| v0.77.0 | Draft the Gap: draft nghe draw thật giảm paired MSE 0,297→0,085 so head không-draw (draw độc lập vọt 0,487), nhưng thua reuse về energy vô điều kiện 0,023 so 0,002 vì tổ hợp tuyến tính lấp thung lũng hai mode; head tanh cứu cả hai |
| v0.78.0 | Blurring diffusion: denoiser hoàn hảo vẫn hụt 48–53% phương sai và thêm bước không cứu (N=400 còn hụt 50,6%); cộng a²W dạng đóng sửa chính xác mọi lưới, nhưng gain sai phổ bị khuếch đại qua phản hồi còn W sai thì bị chặn |
| v0.79.0 | TideCache: quay lại pha RoPE khôi phục KV cache chính xác tuyệt đối khi nội dung không trôi (stale sai 0,083, rẻ hơn tính lại 14,6x FLOPs); trôi nội dung chỉ chạm 2R token quanh điểm sửa nên refresh 15% theo độ trôi là chính xác, nhưng rephase tại chỗ trên cache lượng tử 8-bit 200 lần lỗi 0,744 so 0,013 nếu giữ master float |
| v0.80.0 | IQP Born machine đã huấn luyện lấy mẫu cổ điển được: marginal 1-bit khớp chính xác, lệch cặp dạng đóng mu_Q·sin²(2θ_ij), pair-MMD² suy giảm n^-2,1 ở coupling c/√n — nhưng parity toàn cục phía cổ điển bị giết về ~0 trong khi phía lượng tử còn 0,14–1,0, và TV toàn cục ở n=10 vẫn 0,20–0,36 |
| v0.81.0 | Phân rã likelihood format/confidence/bias/knowledge là đẳng thức telescoping đúng với mọi (tau, b): quét tau đưa knowledge từ 62% tới 293% tổng NLL mà tổng không đổi, và bias tự do từng prompt nuốt trọn knowledge về H(h) cho mọi model — chỉ hiệu chuẩn chung qua nhiều prompt mới tách được kiến thức, đảo thứ hạng 33/33 domain trong đồ chơi |
| v0.82.0 | Batch greedy weakly modular: bảo đảm có curvature khôi phục tối ưu cho modular (cũ kẹt 1-1/e), nhưng gamma/eta toàn cục lỏng tới mức bound 0,18–0,73 nằm dưới cả kỳ vọng ngẫu nhiên 0,76–0,87; clone redundancy làm batch một phát sụp 0,218 OPT trong khi tuần tự tối ưu, bẫy synergy alpha=0 mù mà bound 0,4915 gần chặt với tỉ lệ thật 0,5085, và ước lượng gamma/eta từ mẫu cắm vào công thức cho bảo đảm sai |
| v0.83.0 | Kiểm tra tuần tự k-of-n: thích ứng thắng thứ tự tĩnh tốt nhất tới 17% ở k giữa (0% ở hai đầu k=1/k=n, nơi c/p và c/(1-p) tối ưu), tăng p_i làm chi phí tối ưu tăng ở 163/200 instance khi k=n vì phá fail-fast, cheapest-first thắng mọi heuristic theo p (1,17 so 2,05), plug-in không khám phá thắng trên instance ngẫu nhiên nhưng đóng băng regret tuyến tính 18,5% ở instance bẫy — lạc quan phải theo giá trị hai đầu, lạc quan một chiều p cao thảm họa khi k=n (52,9 so 11,6) |
| v0.84.0 | Rebase exact route reuse: pool 4 reference (chunk chấm thật neo lại tại query, reference cũ retire bằng bất đẳng thức tam giác) chấm 38,8/500 chunk mỗi bước chính xác tuyệt đối, thắng re-anchor tốt nhất 49,4 và direct 131,5 — nhưng rebase toàn cục một reference đi vòng chấm 340/bước, lookahead chấm trước làm tổng tăng 7.765→10.271 mà bước đắt nhất không giảm, và thành phần chung của key phình bound 51→221 chunk trong khi centering (top-k không đổi) kéo về 52 |
| v0.85.0 | Circuit influence routing: influence chính xác khôi phục 100% bước pivotal so entropy 24,7% (ngang ngẫu nhiên) khi entropy chồng lấp, nhưng một cặp XOR đều làm JSD từng bước của *mọi* bước đúng bằng 0 trong khi paired flip = 1 và influence cặp = ln 2; probe JSD plug-in m=4 khôi phục 46,3% so paired flip cùng ngân sách 85,7% |
| v0.86.0 | GD dưới PL: bước tối ưu strongly convex gamma*=2/(L+mu) luôn nằm trong regime giữa mà bảo đảm chặt chưa bao phủ; hai biên regime được bảo đảm cho cùng rate (1-1/kappa)^2 (đắt gấp đôi số bước khi kappa lớn) nhưng sàn nhiễu gradient chênh 11 lần, và không họ PL phi lồi nào đo được vượt công thức strongly convex kể cả ở regime giữa |
| v0.87.0 | Smoothed online learning: switching cost L1 tạo vùng chết (dao động dưới 2c/a oracle đứng yên tuyệt đối), ramp đơn điệu không trễ nhưng cú nhảy bị co chiều cao soft-threshold D−c/(a·n); regret tĩnh quadratic giữ thang log (2,2→3,1 khi T 250→16.000) trong khi absolute thang sqrt (12,3→60,8), nhưng EW phạt di chuyển đuổi nhiễu Rademacher thua cả đứng yên (1.463–2.236 so 1.000) và dynamic regret theo P_T dốc ~1,0 với tuning cố định |
| v0.88.0 | Routing mirage: hai mô hình giống hệt p=0,5 đánh giá 10 lần/task cho lợi ích biểu kiến đúng 8,81 điểm % (46189/524288) dù lợi ích thật 0; thêm clone tệ hơn làm điểm biểu kiến tăng 0,60→0,88 trong khi giá trị thật giảm 0,60→0,552, ngân sách cố định thì ảo ảnh bão hòa trần 0,5; trừ mirage null sửa quá tay khi chuyên biệt hóa thật (0,114 so fresh 0,189 ở d=0,2), regret nhận diện đỉnh ở delta trung gian và delta=0,02 cần 3.381 lần đánh giá/mô hình để chọn sai dưới 5% |
| v0.89.0 | Micro-saccadic forensics: đáp ứng căn chỉnh của encoder tuyến tính là đạo hàm bậc hai chính xác (shift chẵn/stride-1 mù tuyệt đối, shift lẻ mọi cỡ cho cùng đáp ứng ở stride 2); ngưỡng STATIC hiệu chuẩn trên blur F1 0,939 sụp còn 0,014–0,054 ở loại sửa chưa thấy trong khi PROBE giữ 0,331–0,588, nhưng kernel lowpass giết tín hiệu noise/quantize và sửa giữ nguyên độ cong (contrast/dịch pha/swap cùng phổ) là điểm mù cấu trúc |
| v0.90.0 | Bandit tổ hợp: hai coverage trùng mọi tập khả thi |S|<=k nhưng marginal item thứ k+1 là 2, 1 hoặc 0 — lượng không khả thi không nhận diện được từ một lần chơi khả thi; estimator lượng tuyến tính khả thi với q đều trên 220 tập phình moment bậc hai đúng 220 lần so q tối ưu; plug-in UCB theo item (n tham số) regret T=8000 là 58–105 so EXP3 trên 220 tập 1.415–2.801 và full-info Hedge 208; commit sụp tuyến tính khi đổi pha đối kháng (1.200) còn plug-in thích ứng (37); khám phá epsilon t^-1/3 cho alpha-regret dốc log-log 0,668 nhưng alpha'-regret với alpha' nhỏ hơn bị chặn rồi âm |

| v0.91.0 | Stochastic matching: ngân sách truy vấn mỗi đỉnh Theta(1/p) — sao dạng đóng b cho 95% có b·p→ln 20, b cố định sụp 0,875→0,030 khi p 0,5→0,01; hợp r matching mẫu trên K8/K12 cho tỉ lệ sụp theo tích r·p (rp=1,6: 0,72–0,77 mọi p) nhưng bậc thực dùng xa dưới r (r=60 bậc 2,6 ở instance cầu) và thua greedy theo điểm trên instance ngẫu nhiên; cạnh cầu nặng p=0,05 bị top-p lẫn top-w·p bỏ sót (trần 0,803) trong khi hợp mẫu bắt dần 0,73→0,99 và tập tối ưu ngân sách 1 chứa cầu (0,924) mà greedy marginal oracle bỏ sót; đều hóa/hoán vị p_hat làm tỉ lệ sụp 0,80→0,41/0,35 còn phóng đại p vô hại |
| v0.92.0 | AstralCache Shapley semantic cache: bằng chứng tập thể lật top-1 (0,620→0,718 chính xác) nhưng nhân bản/bloc tương quan đếm trùng sụp xuống dưới top-1 (0,930→0,700), max-Shapley chỉ trì hoãn điểm lật; admission học chéo entry cứu entry mới (tái sử dụng đúng 0,000→0,667 ở lỗi ≤5%) nhưng ngưỡng cố định sau dịch chuyển độ tin cậy nhóm cho lỗi thực 17,1% (mô phỏng arXiv:2612.26411) |
| v0.93.0 | Confidently Noncompliant: semantic entropy gắn cờ độ lệch tốt khi chỉ mơ hồ (AUROC 0,715) nhưng injection lái worker về đáp án sai duy nhất làm entropy giảm đúng lúc lệch tăng — AUROC 0,249 dưới injection, gộp ba điều kiện 0,332, triệt tiêu qua ngẫu nhiên ở ~15% injection; judge thấy yêu cầu đạt 0,841 nhưng mất yêu cầu bị vi phạm thì 0,504 và bị listing khoe thuyết phục thì 0,141 (chỉ sai hướng); luật OR với entropy dưới ngân sách audit cố định bắt ít hơn judge đơn độc cùng ngân sách (0,249 so 0,311 ở gắn cờ 17,8%) (mô phỏng arXiv:2612.26947) |
| v0.94.0 | U-calibration: lấy mẫu Dirichlet Dir(N+1) regret worst-case chính xác trong 1,84–2,28 lần minimax riêng từng loss ở cả bốn chế độ (Brier 4,638 so 2,035; log 5,878 so 2,912; 0-1 10,357 so 5,635; pinball ngưỡng 4,207 so 2,252, T=200) trong khi dự báo trung bình xác định thắng loss trơn nhưng sụp tuyến tính ở loss không trơn (0-1 đúng T/4=50, pinball 32) vì argmax xác định luôn trỏ về nhãn vừa trội; đặc trưng hóa L_F Bernstein trùng đúng minimax ở loss không trơn nhưng lỏng hệ số log ở loss trơn (Brier L_F=0,5 hằng số so minimax 2,035); loss tuyến tính 1-p_y không proper nên lấy mẫu không cứu được (38,208 cả hai, ~0,19T) (mô phỏng arXiv:2612.25866) |
| v0.95.0 | Online line aggregation: ngưỡng tích lũy chờ phục vụ một phần (prefix gần) cứu yêu cầu xa kiên nhẫn khỏi bị kéo theo đợt gần khẩn cấp (tỉ số 1,536 so phục vụ tất cả 4,213 khi far_w=0,01) nhưng thang vị trí đồng thời 1,2,4,... làm mỗi bậc trả một chuyến riêng, tỉ số dạng đóng (1+alpha)(2^K-1)/2^(K-1) tiến tới 2(1+alpha) — alpha=1 chạm cận dưới 4 của paper; mở rộng độ dài chuyến theo factor 4 hoặc theta=0,25 sửa thang (2,988→1,887/1,520 ở K=8, alpha=0,5) mà không đổi ca xa kiên nhẫn, worst trên 7 họ instance 2,988→1,625; deadline từng yêu cầu bỏ qua số lượng đang chờ nên thua trickle dày (3,384), alpha ngẫu nhiên không giúp vì chi phí gần tuyến tính theo alpha trên các họ này (mô phỏng arXiv:2612.21614) |
| v0.96.0 | lightRF: gradient descent trên soft-split sigmoid tìm điểm chia CART đạt tỉ số gain 0,949/0,983/0,990 ở n=200/2.000/8.000 (sai số ngưỡng 0,022→0,002) đúng tinh thần nhất quán CUSUM của paper, nhưng đếm point-evaluation thì GD toàn dữ liệu tốn 286.933 so 7.999 candidate exhaustive ở n=8.000 — đắt gấp 36 lần, nguồn tăng tốc thật phải là binning/subsample/vector hóa chứ không phải bản thân gradient; binning 32 bin đạt 0,987 với 9.175 eval (rẻ hơn GD toàn dữ liệu 31 lần, ngang exhaustive) và thắng subsample ở cùng chi phí (m=250: 0,952 với 7.825 eval); bandwidth tối ưu h≈0,005 ở n=2.000, h quá nhỏ kẹt đỉnh nhiễu (min 0,606), h lớn chệch hệ thống; bump hai change-point có hai bồn GD (0,479 so 0,927) multi-start chọn đúng bồn nhưng trần soft-split vẫn dưới exhaustive; chọn feature theo gain subsample sụp winner's curse ở tín hiệu yếu (jump=0,25, d=20: đúng 4/10 so exhaustive 10/10); gain null exhaustive tăng chậm 4,67→6,24 khi n 200→8.000 (mô phỏng arXiv:2612.10101) |
| v0.97.0 | Submodular knapsack: density greedy không có bảo đảm nào nếu đứng một mình — bẫy mật độ đưa tỉ số về 2·eps (0,020 ở eps=0,01), thêm best singleton cứu bẫy đó nhưng vẫn kẹt 0,520 ở bẫy cần liệt kê seed, trong khi instance chặt unit-cost cho tỉ số đúng dạng đóng 1-(1-1/k)^k tiến về 1-1/e (0,636 ở k=50); trên instance ngẫu nhiên n=16 density đã đạt mean 0,976–0,996 tùy ngân sách nên liệt kê seed 1 chỉ mua thêm ~0,01 tỉ số với giá query gấp 11–15 lần (655–1.606 so 59–110), seed 2 ở n=20 tốn 18.192 query gấp 7,9 lần seed 1; lazy greedy chọn giống hệt density với khoảng một nửa query (n=160: 691 so 2.015); threshold một lượt quét chỉ tốn ~20 query nhưng mean 0,869 và spread theo thứ tự quét 0,163, lưới đoán OPT 8 tau tốn 138 query vẫn thua density (0,907 so 0,983); nhiễu oracle sigma=1 kéo mean 0,982 xuống 0,901, lặp query 4 lần lấy trung bình cứu về 0,948 với giá query gấp ~3,8 lần (mô phỏng arXiv:2612.21633) |
| v0.98.0 | (1,2)-TSP k-Opt: chi phí tour = n + số cạnh 2 nên tỉ lệ là đếm cạnh 2 thừa — 2-Opt kẹt tỉ lệ 1,1033 ở n=50 p=0,02 trồng chu trình (t thừa tăng tuyến tính, không pha loãng), 3-Opt gỡ t thừa 2,70 xuống 1,00 ở n=30 nhưng tốn 236.113 evaluation gấp ~45 lần 2-Opt; escalate 2→3 rẻ hơn 3-Opt trực tiếp ~10 lần, ILS double-bridge + 2-Opt đạt t 0,60 với 13.756 evaluation thắng cả hai; săn bẫy hill-climbing chỉ tìm được t thừa 3 cố định cho 2-Opt trong khi instance ngẫu nhiên thang lớn đã thừa mean 5,17 (mô phỏng arXiv:2612.22863) |
| v0.99.0 | Steiner tree: trên họ sao chặt MST/SPH/GW (cả moat đối xứng lẫn có gốc) tiến tới tỉ lệ 2 (1,9256 ở k=40) trong khi 1-Steiner tối ưu đúng và cận dual chỉ cách OPT 1/2; trên instance ngẫu nhiên tỉ lệ thật của MST chỉ mean 1,007–1,040 (0% vượt ln 4) nhưng chứng nhận dual phình tới mean 1,5860 ở k=9 — khoảng cách tới ln 4 nằm ở cận dưới chứ không ở cây tìm được; moat đối xứng trùng MST từng instance, GW có gốc tệ hơn (max 1,4056), bounded-component LS cần K=4 mới gỡ họ hai tâm và không thắng 1-Steiner trên họ ngẫu nhiên (mô phỏng arXiv:2612.21415) |
| v1.0.0 | d-clique unit disk: ball bán kính floor(d/2) thua OPT theo tính chẵn lẻ — bẫy hai cụm nối chuỗi cho tỉ lệ đúng 1,000 khi d chẵn và tiến tới 2 khi d lẻ (1,968 ở d=3, k=60), vòng tròn đường kính đúng bằng d đẩy tỉ lệ lên 2,86 (d=3, r=1,0) và 1,85 (d=2, r=0,65), xa dưới mốc chứng minh 13,2/250,8 của paper; trên instance ngẫu nhiên n=40 ball mean 1,000–1,025 khi d chẵn nhưng 1,285–1,599 khi d lẻ, hợp hai ball tâm kề nhau gỡ phần lớn phía lẻ (mean còn 1,000–1,152) và greedy expansion từ từng đỉnh tối ưu trên mọi instance ngẫu nhiên/cấu trúc đã thử trừ một ca cụm vòng 1,03 — nhưng greedy đắt gấp ~850 lần ball ở n=800 còn ball/two-ball chỉ tốn vài chục ms sau ma trận khoảng cách; đồ thị liên thuộc mặt phẳng xạ ảnh cho tỉ lệ ball 1,75→10,23 khi q=2→11 (~sqrt(n), cấu hình đồ thị tổng quát mà hình học unit disk cấm), ceil-ball prune kẹt đúng bằng ball ở đó (mô phỏng arXiv:2612.23285) |
| v1.1.0 | DFVS phá rào giai thừa: đệ quy tách nhánh trên chu trình ngắn nhất có hệ số nhánh đúng bằng girth — nút thiếu-một-ngân-sách dạng đóng (L^c−1)/(L−1) ở vòng rời (9.331 ở L=c=6, cận đóng gói giết ngay ở gốc còn 1 nút, tách SCC còn 17), 2^k−1 ở lưới hai chiều/planted hub, (3^k−1)/2 ở tournament; trên đồ thị ngẫu nhiên chọn chu trình ngắn nhất thay chu trình DFS cắt nút 10–68 lần, thêm cận đóng gói cắt tiếp ~6–10 lần; greedy tỉ lệ 1,09–1,29 ngẫu nhiên nhưng bẫy hill-climbing đẩy tới 2,25 và tournament 13–14 so OPT 9–10, Eades thua greedy ngẫu nhiên nhưng thắng ở tournament; DP 2^n nhiều trạng thái hơn vẫn nhanh hơn BST ở tournament (1,64 s so 8,56 s ở n=20) vì nút BST đắt, ngược lại ở lưới BST nhanh hơn 84 lần; số mũ 4^k k! chỉ vượt k(1+log* k) từ k≈10 khi hằng số ẩn = 1 (mô phỏng arXiv:2612.23251) |
| v1.2.0 | Kiểm chứng an toàn policy ensemble cây bằng BDD: ROBDD tự cài (apply/lượng tử/rename) cho verdict unsafe, lớp đầu chạm unsafe và |reached| trùng tuyệt đối BFS tường minh 60/60 instance, nhưng tính gọn phụ thuộc thứ tự biến và hình dạng tập — equality chặn khối phình 341 lần xen kẽ ở 12 bit, transition relation 4.066 so 66 node ở 32x32, trong khi checkerboard chỉ 3 node mọi cỡ lưới và disk/border lại thích chặn khối; vùng quyết định 40 cây depth 5 là 547 node so 2,61e57 tổ hợp lá; dựng vùng giới hạn theo frontier cắt đánh giá policy 1.024→57 khi deterministic nhưng trượt ngang làm reachable phủ kín lưới nên tiết kiệm về 0 (tường khôi phục một phần 852/1.024), và 26/60 policy an toàn theo chuyển động dự định hóa unsafe khi có trượt; manager BDD phình 93.138 node vì node trung gian apply không được thu gom (mô phỏng arXiv:2612.20649) |
| v1.3.0 | Graphic TSP subcubic mốc 17/13: OPT/n của cubic bridgeless nhỏ chỉ tới 1,10 (Petersen) và cubic ngẫu nhiên Hamiltonian 238/240 — cái khó là tỉ lệ heuristic chứ không phải OPT; NN+2-opt trên metric closure mean 1,004 max 1,083 nhưng kẹt 18/16 trên GP(8,3) và hill-climbing đẩy tới 1,143, trong khi Christofides mean 1,267 vượt 17/13 ở 47% instance n=16 và tree+T-join cây DFS mean 1,326 vượt ở 90%, bẫy hill-climbing cả hai cùng 1,429; chọn cây khung quan trọng hơn T-join (DFS 1,325 so Prim/Wilson ~1,25, best-of-500 cây vẫn 1,044 thua NN+2-opt); cầu/đỉnh bậc 2 mới đẩy OPT/n lên cao (cactus OPT=5t−2 so cận cầu 4t−2, Petersen subdivided tỉ lệ tiến tới 1,4) (mô phỏng arXiv:2612.25813) |
| v1.4.0 | [Hegselmann–Krause: freezing cubic, cell settle lần lượt và hằng số tip ở cỡ hữu hạn (mô phỏng arXiv:2612.23998)](docs/GHI-CHU-CHI-TIET.md#v140--hegselmannkrause-freezing-cubic-cell-settle-lần-lượt-và-hằng-số-tip-ở-cỡ-hữu-hạn-mô-phỏng-arxiv261223998) |
| v1.5.0 | [Minimum enclosing ball: ngưỡng streaming 2/sqrt(e) và các bản tóm tắt cổ điển đứng ở đâu (mô phỏng arXiv:2612.12054)](docs/GHI-CHU-CHI-TIET.md#v150--minimum-enclosing-ball-ngưỡng-streaming-2sqrte-và-các-bản-tóm-tắt-cổ-điển-đứng-ở-đâu-mô-phỏng-arxiv261212054) |

## Toàn bộ phiên bản

<details>
<summary>103 phiên bản, bấm để mở danh sách đầy đủ</summary>

| Phiên bản | Chủ đề |
|---|---|
| v0.1.0 | [Tìm chuỗi (string matching)](docs/GHI-CHU-CHI-TIET.md#v010--tìm-chuỗi-string-matching) |
| v0.2.0 | [Cache replacement + cache phân tầng](docs/GHI-CHU-CHI-TIET.md#v020--cache-replacement--cache-phân-tầng) |
| v0.3.0 | [W-TinyLFU: admission policy chống loop](docs/GHI-CHU-CHI-TIET.md#v030--w-tinylfu-admission-policy-chống-loop) |
| v0.4.0 | [Cấu trúc xác suất: Bloom filter, HyperLogLog, Count Sketch](docs/GHI-CHU-CHI-TIET.md#v040--cấu-trúc-xác-suất-bloom-filter-hyperloglog-count-sketch) |
| v0.5.0 | [Đường ngắn nhất: Dijkstra, A*, hai chiều, 0-1 BFS, Bellman–Ford](docs/GHI-CHU-CHI-TIET.md#v050--đường-ngắn-nhất-dijkstra-a-hai-chiều-0-1-bfs-bellmanford) |
| v0.6.0 | [Sắp xếp: introsort, radix sort, timsort thu nhỏ](docs/GHI-CHU-CHI-TIET.md#v060--sắp-xếp-introsort-radix-sort-timsort-thu-nhỏ) |
| v0.7.0 | [W-TinyLFU tự chỉnh window (hill-climbing kiểu Caffeine)](docs/GHI-CHU-CHI-TIET.md#v070--w-tinylfu-tự-chỉnh-window-hill-climbing-kiểu-caffeine) |
| v0.8.0 | [ARC: ghost list tổ tiên, không admission policy](docs/GHI-CHU-CHI-TIET.md#v080--arc-ghost-list-tổ-tiên-không-admission-policy) |
| v0.9.0 | [Cây khung nhỏ nhất: Kruskal, Prim, Borůvka + Union-Find](docs/GHI-CHU-CHI-TIET.md#v090--cây-khung-nhỏ-nhất-kruskal-prim-borůvka--union-find) |
| v0.10.0 | [LIRS: đo khoảng cách giữa hai lần dùng (IRR)](docs/GHI-CHU-CHI-TIET.md#v0100--lirs-đo-khoảng-cách-giữa-hai-lần-dùng-irr) |
| v0.11.0 | [Ordered map: skip list (span) + treap (split/merge)](docs/GHI-CHU-CHI-TIET.md#v0110--ordered-map-skip-list-span--treap-splitmerge) |
| v0.12.0 | [Truy vấn đoạn (range query): Fenwick / segment tree / sparse table / sqrt decomposition](docs/GHI-CHU-CHI-TIET.md#v0120--truy-vấn-đoạn-range-query-fenwick--segment-tree--sparse-table--sqrt-decomposition) |
| v0.13.0 | [Kết nối động offline: DSU rollback + segment tree trên trục thời gian](docs/GHI-CHU-CHI-TIET.md#v0130--kết-nối-động-offline-dsu-rollback--segment-tree-trên-trục-thời-gian) |
| v0.14.0 | [Cây đoạn bền vững (persistent segment tree): mọi phiên bản đều truy vấn được](docs/GHI-CHU-CHI-TIET.md#v0140--cây-đoạn-bền-vững-persistent-segment-tree-mọi-phiên-bản-đều-truy-vấn-được) |
| v0.15.0 | [Link-Cut Tree: rừng động *online* (link/cut/reroot/truy vấn đường)](docs/GHI-CHU-CHI-TIET.md#v0150--link-cut-tree-rừng-động-online-linkcutreroottruy-vấn-đường) |
| v0.16.0 | [B-tree: ordered map của database/filesystem (fanout lớn, cây thấp)](docs/GHI-CHU-CHI-TIET.md#v0160--b-tree-ordered-map-của-databasefilesystem-fanout-lớn-cây-thấp) |
| v0.17.0 | [Euler Tour Tree: rừng động với aggregate trên thành phần](docs/GHI-CHU-CHI-TIET.md#v0170--euler-tour-tree-rừng-động-với-aggregate-trên-thành-phần) |
| v0.18.0 | [LIRS chặn stack: metadata O(capacity) giá bao nhiêu?](docs/GHI-CHU-CHI-TIET.md#v0180--lirs-chặn-stack-metadata-ocapacity-giá-bao-nhiêu) |
| v0.19.0 | [B-tree rank/select bằng Fenwick trong node: sửa điểm yếu đo được ở v0.16.0](docs/GHI-CHU-CHI-TIET.md#v0190--b-tree-rankselect-bằng-fenwick-trong-node-sửa-điểm-yếu-đo-được-ở-v0160) |
| v0.20.0 | [Aggregate cây con cho Link-Cut Tree bằng virtual children](docs/GHI-CHU-CHI-TIET.md#v0200--aggregate-cây-con-cho-link-cut-tree-bằng-virtual-children) |
| v0.21.0 | [Suffix automaton + suffix array: index chuỗi con](docs/GHI-CHU-CHI-TIET.md#v0210--suffix-automaton--suffix-array-index-chuỗi-con) |
| v0.22.0 | [BWT + FM-index: index không giữ text](docs/GHI-CHU-CHI-TIET.md#v0220--bwt--fm-index-index-không-giữ-text) |
| v0.23.0 | [r-index: kích thước theo số run của BWT, không theo n](docs/GHI-CHU-CHI-TIET.md#v0230--r-index-kích-thước-theo-số-run-của-bwt-không-theo-n) |
| v0.24.0 | [Fibonacci heap: lời hứa sách giáo khoa gặp CPython](docs/GHI-CHU-CHI-TIET.md#v0240--fibonacci-heap-lời-hứa-sách-giáo-khoa-gặp-cpython) |
| v0.25.0 | [Pairing heap: bỏ hết máy móc, còn lại một phép link](docs/GHI-CHU-CHI-TIET.md#v0250--pairing-heap-bỏ-hết-máy-móc-còn-lại-một-phép-link) |
| v0.26.0 | [Echo đa agent: thêm agent, thêm sai (nếu cộng dồn ngây thơ)](docs/GHI-CHU-CHI-TIET.md#v0260--echo-đa-agent-thêm-agent-thêm-sai-nếu-cộng-dồn-ngây-thơ) |
| v0.27.0 | [Lượng tử hóa ngân sách digit CSD (mô phỏng arXiv:2612.20748)](docs/GHI-CHU-CHI-TIET.md#v0270--lượng-tử-hóa-ngân-sách-digit-csd-mô-phỏng-arxiv261220748) |
| v0.28.0 | [Giải mã suy đoán: kiểm chứng chính xác vs nới lỏng FLy](docs/GHI-CHU-CHI-TIET.md#v0280--giải-mã-suy-đoán-kiểm-chứng-chính-xác-vs-nới-lỏng-fly) |
| v0.29.0 | [Độ dài chunk hành động thích ứng (mô phỏng WM-Horizon)](docs/GHI-CHU-CHI-TIET.md#v0290--độ-dài-chunk-hành-động-thích-ứng-mô-phỏng-wm-horizon) |
| v0.30.0 | [Bộ nhớ ngữ cảnh phân tầng (mô phỏng SpillKV)](docs/GHI-CHU-CHI-TIET.md#v0300--bộ-nhớ-ngữ-cảnh-phân-tầng-mô-phỏng-spillkv) |
| v0.31.0 | [Bộ nhớ liên kết kích thước cố định: xóa chọn lọc (mô phỏng Delta-Softmax)](docs/GHI-CHU-CHI-TIET.md#v0310--bộ-nhớ-liên-kết-kích-thước-cố-định-xóa-chọn-lọc-mô-phỏng-delta-softmax) |
| v0.32.0 | [Sparse attention có chứng nhận bound (mô phỏng Canopy)](docs/GHI-CHU-CHI-TIET.md#v0320--sparse-attention-có-chứng-nhận-bound-mô-phỏng-canopy) |
| v0.33.0 | [Bộ nhớ nguyên tắc tự chưng cất: log thô vs nguyên tắc trừu tượng (mô phỏng DiME)](docs/GHI-CHU-CHI-TIET.md#v0330--bộ-nhớ-nguyên-tắc-tự-chưng-cất-log-thô-vs-nguyên-tắc-trừu-tượng-mô-phỏng-dime) |
| v0.34.0 | [Exactly-once side effect: checkpoint, sổ intent và giới hạn không thể vượt (mô phỏng không gian thiết kế của runtime bền vững kiểu Future AGI Omega)](docs/GHI-CHU-CHI-TIET.md#v0340--exactly-once-side-effect-checkpoint-sổ-intent-và-giới-hạn-không-thể-vượt-mô-phỏng-không-gian-thiết-kế-của-runtime-bền-vững-kiểu-future-agi-omega) |
| v0.35.0 | [Suy luận tăng dần có quản lý trạng thái (mô phỏng InferGen)](docs/GHI-CHU-CHI-TIET.md#v0350--suy-luận-tăng-dần-có-quản-lý-trạng-thái-mô-phỏng-infergen) |
| v0.36.0 | [Định tuyến Mixture-of-Experts (token-choice vs expert-choice vs bias cân bằng)](docs/GHI-CHU-CHI-TIET.md#v0360--định-tuyến-mixture-of-experts-token-choice-vs-expert-choice-vs-bias-cân-bằng) |
| v0.37.0 | [Cache expert MoE ngoài bộ nhớ nhanh: chính sách giữ expert + prefetch](docs/GHI-CHU-CHI-TIET.md#v0370--cache-expert-moe-ngoài-bộ-nhớ-nhanh-chính-sách-giữ-expert--prefetch) |
| v0.38.0 | [Cắt token thị giác vs token cold kích hoạt lại (mô phỏng HotSwap-VLM)](docs/GHI-CHU-CHI-TIET.md#v0380--cắt-token-thị-giác-vs-token-cold-kích-hoạt-lại-mô-phỏng-hotswap-vlm) |
| v0.39.0 | [Heavy-hitter cho streaming attention: bảo đảm giữ fact (mô phỏng Tally)](docs/GHI-CHU-CHI-TIET.md#v0390--heavy-hitter-cho-streaming-attention-bảo-đảm-giữ-fact-mô-phỏng-tally) |
| v0.40.0 | [Compute-Commit-Retrieve: đáp án sống ở recurrent hay KV? (mô phỏng arXiv:2612.23920)](docs/GHI-CHU-CHI-TIET.md#v0400--compute-commit-retrieve-đáp-án-sống-ở-recurrent-hay-kv-mô-phỏng-arxiv261223920) |
| v0.41.0 | [Cắt thành phần đàn hồi: một thứ tự cho mọi mức sparsity (mô phỏng BanDiT)](docs/GHI-CHU-CHI-TIET.md#v0410--cắt-thành-phần-đàn-hồi-một-thứ-tự-cho-mọi-mức-sparsity-mô-phỏng-bandit) |
| v0.42.0 | [Mã hóa vị trí vật rắn SE(3) cho token ảnh (mô phỏng RigidPE)](docs/GHI-CHU-CHI-TIET.md#v0420--mã-hóa-vị-trí-vật-rắn-se3-cho-token-ảnh-mô-phỏng-rigidpe) |
| v0.43.0 | [Xếp hạng tiến độ robot: regression toàn cục vs preference cục bộ (mô phỏng RoboPRM)](docs/GHI-CHU-CHI-TIET.md#v0430--xếp-hạng-tiến-độ-robot-regression-toàn-cục-vs-preference-cục-bộ-mô-phỏng-roboprm) |
| v0.44.0 | [Nhiều peer nghiên cứu qua bảng tin chung: trùng lặp, lease, đầu độc (mô phỏng Hydra)](docs/GHI-CHU-CHI-TIET.md#v0440--nhiều-peer-nghiên-cứu-qua-bảng-tin-chung-trùng-lặp-lease-đầu-độc-mô-phỏng-hydra) |
| v0.45.0 | [Ma sát capstan Euler–Eytelwein: khuếch đại hàm mũ, vùng chết, trượt từng phần (mô phỏng MuJoCo 4.2)](docs/GHI-CHU-CHI-TIET.md#v0450--ma-sát-capstan-eulereytelwein-khuếch-đại-hàm-mũ-vùng-chết-trượt-từng-phần-mô-phỏng-mujoco-42) |
| v0.46.0 | [False merge "my brother": bộ nhớ agent gộp nhầm người (mô phỏng arXiv:2612.25673)](docs/GHI-CHU-CHI-TIET.md#v0460--false-merge-my-brother-bộ-nhớ-agent-gộp-nhầm-người-mô-phỏng-arxiv261225673) |
| v0.47.0 | [Hogwild Hartigan k-means: chuyển từng mẫu, song song theo batch (mô phỏng arXiv:2612.24756)](docs/GHI-CHU-CHI-TIET.md#v0470--hogwild-hartigan-k-means-chuyển-từng-mẫu-song-song-theo-batch-mô-phỏng-arxiv261224756) |
| v0.48.0 | [Sparse attention dùng chung danh sách key cho query lân cận (mô phỏng CubeSA, arXiv:2612.25814)](docs/GHI-CHU-CHI-TIET.md#v0480--sparse-attention-dùng-chung-danh-sách-key-cho-query-lân-cận-mô-phỏng-cubesa-arxiv261225814) |
| v0.49.0 | [Tóm tắt chunk bị bỏ qua bằng khai triển Taylor (mô phỏng Facet, arXiv:2612.23927)](docs/GHI-CHU-CHI-TIET.md#v0490--tóm-tắt-chunk-bị-bỏ-qua-bằng-khai-triển-taylor-mô-phỏng-facet-arxiv261223927) |
| v0.50.0 | [Khám phá có kiểm toán độc lập (mô phỏng Audited Discovery, arXiv:2612.23740)](docs/GHI-CHU-CHI-TIET.md#v0500--khám-phá-có-kiểm-toán-độc-lập-mô-phỏng-audited-discovery-arxiv261223740) |
| v0.51.0 | [Huấn luyện trên pool orchestration (mô phỏng MORL/D-MORL, arXiv:2612.24687)](docs/GHI-CHU-CHI-TIET.md#v0510--huấn-luyện-trên-pool-orchestration-mô-phỏng-morld-morl-arxiv261224687) |
| v0.52.0 | [Chứng nhận sparse attention bằng shadow key (mô phỏng Penumbra, arXiv:2612.23910)](docs/GHI-CHU-CHI-TIET.md#v0520--chứng-nhận-sparse-attention-bằng-shadow-key-mô-phỏng-penumbra-arxiv261223910) |
| v0.53.0 | [Hợp nhất expert RL: drift siêu cộng tính + selective reversion (mô phỏng Merging RL Experts, arXiv:2612.24751)](docs/GHI-CHU-CHI-TIET.md#v0530--hợp-nhất-expert-rl-drift-siêu-cộng-tính--selective-reversion-mô-phỏng-merging-rl-experts-arxiv261224751) |
| v0.54.0 | [Prior latent thích ứng theo quan sát (mô phỏng ADAPT-M, arXiv:2612.25728)](docs/GHI-CHU-CHI-TIET.md#v0540--prior-latent-thích-ứng-theo-quan-sát-mô-phỏng-adapt-m-arxiv261225728) |
| v0.55.0 | [Gán danh tính đa góc nhìn = Minimum Cost Multicut (mô phỏng arXiv:2612.23742)](docs/GHI-CHU-CHI-TIET.md#v0550--gán-danh-tính-đa-góc-nhìn--minimum-cost-multicut-mô-phỏng-arxiv261223742) |
| v0.56.0 | [Chia sẻ prefix cache có cổng admission nhiễu (mô phỏng DP-Prefix, arXiv:2612.23651)](docs/GHI-CHU-CHI-TIET.md#v0560--chia-sẻ-prefix-cache-có-cổng-admission-nhiễu-mô-phỏng-dp-prefix-arxiv261223651) |
| v0.57.0 | [Khôi phục nhánh anh em trong speculative decoding dạng cây (mô phỏng ReTree, arXiv:2612.26034)](docs/GHI-CHU-CHI-TIET.md#v0570--khôi-phục-nhánh-anh-em-trong-speculative-decoding-dạng-cây-mô-phỏng-retree-arxiv261226034) |
| v0.58.0 | [Giá của việc hỏi lại: khó chịu tích lũy và lock-out (mô phỏng The Price of Asking Again, arXiv:2612.26901)](docs/GHI-CHU-CHI-TIET.md#v0580--giá-của-việc-hỏi-lại-khó-chịu-tích-lũy-và-lock-out-mô-phỏng-the-price-of-asking-again-arxiv261226901) |
| v0.59.0 | [Đặt knot LUT thích ứng theo độ cong + lỗi trọng số truy vấn (mô phỏng AKQ+UWE, arXiv:2612.26217)](docs/GHI-CHU-CHI-TIET.md#v0590--đặt-knot-lut-thích-ứng-theo-độ-cong--lỗi-trọng-số-truy-vấn-mô-phỏng-akquwe-arxiv261226217) |
| v0.60.0 | [Light-Cone Monte Carlo: chỉnh sửa cục bộ song song trên cache truyền thông điệp (mô phỏng arXiv:2612.26150)](docs/GHI-CHU-CHI-TIET.md#v0600--light-cone-monte-carlo-chỉnh-sửa-cục-bộ-song-song-trên-cache-truyền-thông-điệp-mô-phỏng-arxiv261226150) |
| v0.61.0 | [Spline phạt độ trơn: phương trình chuẩn ill-conditioned vs Kalman smoother (mô phỏng arXiv:2612.25804)](docs/GHI-CHU-CHI-TIET.md#v0610--spline-phạt-độ-trơn-phương-trình-chuẩn-ill-conditioned-vs-kalman-smoother-mô-phỏng-arxiv261225804) |
| v0.62.0 | [Masking tập trung theo prior cho diffusion VLM (mô phỏng FoDi, arXiv:2612.27166)](docs/GHI-CHU-CHI-TIET.md#v0620--masking-tập-trung-theo-prior-cho-diffusion-vlm-mô-phỏng-fodi-arxiv261227166) |
| v0.63.0 | [Cập nhật residual trực giao cho looped transformer (mô phỏng OLT, arXiv:2612.24410)](docs/GHI-CHU-CHI-TIET.md#v0630--cập-nhật-residual-trực-giao-cho-looped-transformer-mô-phỏng-olt-arxiv261224410) |
| v0.64.0 | [Chèn cạnh thoát nhóm phân cực: greedy tối ưu một bước, mù thượng nguồn (mô phỏng arXiv:2612.26490)](docs/GHI-CHU-CHI-TIET.md#v0640--chèn-cạnh-thoát-nhóm-phân-cực-greedy-tối-ưu-một-bước-mù-thượng-nguồn-mô-phỏng-arxiv261226490) |
| v0.65.0 | [Conformal prediction khi dữ liệu hiệu chuẩn bị lộ (mô phỏng arXiv:2612.27189)](docs/GHI-CHU-CHI-TIET.md#v0650--conformal-prediction-khi-dữ-liệu-hiệu-chuẩn-bị-lộ-mô-phỏng-arxiv261227189) |
| v0.66.0 | [Vách trễ điều khiển liên tục + Smith predictor (mô phỏng arXiv:2612.25689)](docs/GHI-CHU-CHI-TIET.md#v0660--vách-trễ-điều-khiển-liên-tục--smith-predictor-mô-phỏng-arxiv261225689) |
| v0.67.0 | [Lấy mẫu trong không gian trọng số: biên khớp nhiệt độ, phân phối chung thì không (mô phỏng arXiv:2612.27227)](docs/GHI-CHU-CHI-TIET.md#v0670--lấy-mẫu-trong-không-gian-trọng-số-biên-khớp-nhiệt-độ-phân-phối-chung-thì-không-mô-phỏng-arxiv261227227) |
| v0.68.0 | [Ước lượng tài nguyên lượng tử ba mức estimate/analyze/track (mô phỏng PennyLane 2.0)](docs/GHI-CHU-CHI-TIET.md#v0680--ước-lượng-tài-nguyên-lượng-tử-ba-mức-estimateanalyzetrack-mô-phỏng-pennylane-20) |
| v0.69.0 | [Tổng hình chữ nhật 2D: sáu cấu trúc, sáu giả định](docs/GHI-CHU-CHI-TIET.md#v0690--tổng-hình-chữ-nhật-2d-sáu-cấu-trúc-sáu-giả-định) |
| v0.70.0 | [Ngoại suy logits thất bại FLEx: dấu tối ưu lật theo tỉ lệ tránh-lặp/neo-họ (mô phỏng arXiv:2612.21487)](docs/GHI-CHU-CHI-TIET.md#v0700--ngoại-suy-logits-thất-bại-flex-dấu-tối-ưu-lật-theo-tỉ-lệ-tránh-lặpneo-họ-mô-phỏng-arxiv261221487) |
| v0.71.0 | [Gốc Dinkelbach trực tuyến cho F1/Jaccard: hệ số bước phải khớp độ cong (mô phỏng arXiv:2612.26310)](docs/GHI-CHU-CHI-TIET.md#v0710--gốc-dinkelbach-trực-tuyến-cho-f1jaccard-hệ-số-bước-phải-khớp-độ-cong-mô-phỏng-arxiv261226310) |
| v0.72.0 | [Cơ sở trực giao học được cho nén activation: PCA là yên ngựa (mô phỏng arXiv:2612.25732)](docs/GHI-CHU-CHI-TIET.md#v0720--cơ-sở-trực-giao-học-được-cho-nén-activation-pca-là-yên-ngựa-mô-phỏng-arxiv261225732) |
| v0.73.0 | [Coupled weight decay trong Adam làm quên catastrophic (mô phỏng arXiv:2612.24452)](docs/GHI-CHU-CHI-TIET.md#v0730--coupled-weight-decay-trong-adam-làm-quên-catastrophic-mô-phỏng-arxiv261224452) |
| v0.74.0 | [Zero entropy speculative decoding: cách biểu diễn bit quyết định tốc độ (mô phỏng arXiv:2612.25280)](docs/GHI-CHU-CHI-TIET.md#v0740--zero-entropy-speculative-decoding-cách-biểu-diễn-bit-quyết-định-tốc-độ-mô-phỏng-arxiv261225280) |
| v0.75.0 | [Sinkhorn lệch kích thước: Gauss-Seidel theo khối thắng, minibatch ngẫu nhiên thua (mô phỏng arXiv:2612.24791)](docs/GHI-CHU-CHI-TIET.md#v0750--sinkhorn-lệch-kích-thước-gauss-seidel-theo-khối-thắng-minibatch-ngẫu-nhiên-thua-mô-phỏng-arxiv261224791) |
| v0.76.0 | [Học Best-of-k từ một bit: offset prompt giết tín hiệu một-bit, hai-bit chỉ mất tỉ lệ hòa (mô phỏng arXiv:2612.26595)](docs/GHI-CHU-CHI-TIET.md#v0760--học-best-of-k-từ-một-bit-offset-prompt-giết-tín-hiệu-một-bit-hai-bit-chỉ-mất-tỉ-lệ-hòa-mô-phỏng-arxiv261226595) |
| v0.77.0 | [Draft the Gap: draft head nghe draw của sampler, thắng paired mà thua phân phối (mô phỏng arXiv:2612.26392)](docs/GHI-CHU-CHI-TIET.md#v0770--draft-the-gap-draft-head-nghe-draw-của-sampler-thắng-paired-mà-thua-phân-phối-mô-phỏng-arxiv261226392) |
| v0.78.0 | [Blurring diffusion: sampler tổ tiên hụt phương sai dạng đóng, thêm bước không cứu (mô phỏng arXiv:2612.25401)](docs/GHI-CHU-CHI-TIET.md#v0780--blurring-diffusion-sampler-tổ-tiên-hụt-phương-sai-dạng-đóng-thêm-bước-không-cứu-mô-phỏng-arxiv261225401) |
| v0.79.0 | [TideCache: quay lại pha RoPE cho KV cache khi chèn/xóa token (mô phỏng arXiv:2612.26137)](docs/GHI-CHU-CHI-TIET.md#v0790--tidecache-quay-lại-pha-rope-cho-kv-cache-khi-chènxóa-token-mô-phỏng-arxiv261226137) |
| v0.80.0 | [IQP Born machine đã huấn luyện thì lấy mẫu cổ điển được (mô phỏng arXiv:2612.25784)](docs/GHI-CHU-CHI-TIET.md#v0800--iqp-born-machine-đã-huấn-luyện-thì-lấy-mẫu-cổ-điển-được-mô-phỏng-arxiv261225784) |
| v0.81.0 | [Phân rã likelihood: format, confidence, bias, knowledge (mô phỏng arXiv:2612.25787)](docs/GHI-CHU-CHI-TIET.md#v0810--phân-rã-likelihood-format-confidence-bias-knowledge-mô-phỏng-arxiv261225787) |
| v0.82.0 | [Batch greedy weakly modular: curvature cứu bảo đảm 1-1/e (mô phỏng arXiv:2612.22912)](docs/GHI-CHU-CHI-TIET.md#v0820--batch-greedy-weakly-modular-curvature-cứu-bảo-đảm-1-1e-mô-phỏng-arxiv261222912) |
| v0.83.0 | [Kiểm tra tuần tự k-of-n semi-bandit: thích ứng, không đơn điệu, plug-in đóng băng (mô phỏng arXiv:2612.22510)](docs/GHI-CHU-CHI-TIET.md#v0830--kiểm-tra-tuần-tự-k-of-n-semi-bandit-thích-ứng-không-đơn-điệu-plug-in-đóng-băng-mô-phỏng-arxiv261222510) |
| v0.84.0 | [Rebase, đừng re-anchor: tái dùng route chính xác khi query trôi (mô phỏng arXiv:2612.23896)](docs/GHI-CHU-CHI-TIET.md#v0840--rebase-đừng-re-anchor-tái-dùng-route-chính-xác-khi-query-trôi-mô-phỏng-arxiv261223896) |
| v0.85.0 | [Circuit: định tuyến theo ảnh hưởng phản thực và phản ví dụ XOR (mô phỏng arXiv:2612.21581)](docs/GHI-CHU-CHI-TIET.md#v0850--circuit-định-tuyến-theo-ảnh-hưởng-phản-thực-và-phản-ví-dụ-xor-mô-phỏng-arxiv261221581) |
| v0.86.0 | [GD dưới PL: bước tối ưu nằm trong regime giữa chưa bảo đảm (mô phỏng arXiv:2612.26582)](docs/GHI-CHU-CHI-TIET.md#v0860--gd-dưới-pl-bước-tối-ưu-nằm-trong-regime-giữa-chưa-bảo-đảm-mô-phỏng-arxiv261226582) |
| v0.87.0 | [Smoothed online learning: vùng chết, nhảy co chiều cao, regret log vs sqrt (mô phỏng arXiv:2612.24094)](docs/GHI-CHU-CHI-TIET.md#v0870--smoothed-online-learning-vùng-chết-nhảy-co-chiều-cao-regret-log-vs-sqrt-mô-phỏng-arxiv261224094) |
| v0.88.0 | [Routing mirage: 8,81 điểm % ảo ảnh và ba rào cản định tuyến (mô phỏng arXiv:2612.26120)](docs/GHI-CHU-CHI-TIET.md#v0880--routing-mirage-881-điểm--ảo-ảnh-và-ba-rào-cản-định-tuyến-mô-phỏng-arxiv261226120) |
| v0.89.0 | [Micro-saccadic forensics: probing độ cong chuyển giao, khung tĩnh sụp (mô phỏng arXiv:2612.26024)](docs/GHI-CHU-CHI-TIET.md#v0890--micro-saccadic-forensics-probing-độ-cong-chuyển-giao-khung-tĩnh-sụp-mô-phỏng-arxiv261226024) |
| v0.90.0 | [Bandit tổ hợp: tuyến tính hóa khả thi, lượng không khả thi không nhận diện được (mô phỏng arXiv:2612.26992)](docs/GHI-CHU-CHI-TIET.md#v0900--bandit-tổ-hợp-tuyến-tính-hóa-khả-thi-lượng-không-khả-thi-không-nhận-diện-được-mô-phỏng-arxiv261226992) |
| v0.91.0 | [Stochastic matching: ngân sách truy vấn Theta(1/p), hợp matching mẫu sụp theo r·p (mô phỏng arXiv:2612.26918)](docs/GHI-CHU-CHI-TIET.md#v0910--stochastic-matching-ngân-sách-truy-vấn-theta1p-hợp-matching-mẫu-sụp-theo-rp-mô-phỏng-arxiv261226918) |
| v0.92.0 | [AstralCache: Shapley semantic cache, bằng chứng tập thể và admission học chéo entry (mô phỏng arXiv:2612.26411)](docs/GHI-CHU-CHI-TIET.md#v0920--astralcache-shapley-semantic-cache-bằng-chứng-tập-thể-và-admission-học-chéo-entry-mô-phỏng-arxiv261226411) |
| v0.93.0 | [Confidently Noncompliant: entropy mù trước injection tự tin, judge mất yêu cầu thì chỉ sai hướng (mô phỏng arXiv:2612.26947)](docs/GHI-CHU-CHI-TIET.md#v0930--confidently-noncompliant-entropy-mù-trước-injection-tự-tin-judge-mất-yêu-cầu-thì-chỉ-sai-hướng-mô-phỏng-arxiv261226947) |
| v0.94.0 | [U-calibration: lấy mẫu Dirichlet gần tối ưu mọi proper loss, dự báo xác định sụp tuyến tính ở loss không trơn (mô phỏng arXiv:2612.25866)](docs/GHI-CHU-CHI-TIET.md#v0940--u-calibration-lấy-mẫu-dirichlet-gần-tối-ưu-mọi-proper-loss-dự-báo-xác-định-sụp-tuyến-tính-ở-loss-không-trơn-mô-phỏng-arxiv261225866) |
| v0.95.0 | [Online line aggregation: phục vụ một phần, thang vị trí và mở rộng độ dài chuyến (mô phỏng arXiv:2612.21614)](docs/GHI-CHU-CHI-TIET.md#v0950--online-line-aggregation-phục-vụ-một-phần-thang-vị-trí-và-mở-rộng-độ-dài-chuyến-mô-phỏng-arxiv261221614) |
| v0.96.0 | [lightRF: gradient descent soft-split tìm điểm chia CART, binning mới là bản rẻ thật (mô phỏng arXiv:2612.10101)](docs/GHI-CHU-CHI-TIET.md#v0960--lightrf-gradient-descent-soft-split-tìm-điểm-chia-cart-binning-mới-là-bản-rẻ-thật-mô-phỏng-arxiv261210101) |
| v0.97.0 | [Submodular knapsack: tỉ lệ 1-1/e tốn bao nhiêu value query, bẫy mật độ và giá của liệt kê seed (mô phỏng arXiv:2612.21633)](docs/GHI-CHU-CHI-TIET.md#v0970--submodular-knapsack-tỉ-lệ-1-1e-tốn-bao-nhiêu-value-query-bẫy-mật-độ-và-giá-của-liệt-kê-seed-mô-phỏng-arxiv261221633) |
| v0.98.0 | [(1,2)-TSP k-Opt: tỉ lệ 11/10 sống ở đồ thị thưa, ILS rẻ hơn lân cận lớn (mô phỏng arXiv:2612.22863)](docs/GHI-CHU-CHI-TIET.md#v0980--12-tsp-k-opt-tỉ-lệ-1110-sống-ở-đồ-thị-thưa-ils-rẻ-hơn-lân-cận-lớn-mô-phỏng-arxiv261222863) |
| v0.99.0 | [Steiner tree: rào ln 4, moat đối xứng trùng MST và 1-Steiner gần tối ưu (mô phỏng arXiv:2612.21415)](docs/GHI-CHU-CHI-TIET.md#v0990--steiner-tree-rào-ln-4-moat-đối-xứng-trùng-mst-và-1-steiner-gần-tối-ưu-mô-phỏng-arxiv261221415) |
| v1.0.0 | [d-clique unit disk: ball floor(d/2) thua theo tính chẵn lẻ, greedy gần như luôn tối ưu (mô phỏng arXiv:2612.23285)](docs/GHI-CHU-CHI-TIET.md#v100--d-clique-unit-disk-ball-floord2-thua-theo-tính-chẵn-lẻ-greedy-gần-như-luôn-tối-ưu-mô-phỏng-arxiv261223285) |
| v1.1.0 | [DFVS: rào giai thừa, hệ số nhánh bằng girth và giá của chọn chu trình (mô phỏng arXiv:2612.23251)](docs/GHI-CHU-CHI-TIET.md#v110--dfvs-rào-giai-thừa-hệ-số-nhánh-bằng-girth-và-giá-của-chọn-chu-trình-mô-phỏng-arxiv261223251) |
| v1.2.0 | [Kiểm chứng an toàn policy ensemble cây bằng BDD: thứ tự biến, frontier và unsafe ẩn do trượt (mô phỏng arXiv:2612.20649)](docs/GHI-CHU-CHI-TIET.md#v120--kiểm-chứng-an-toàn-policy-ensemble-cây-bằng-bdd-thứ-tự-biến-frontier-và-unsafe-ẩn-do-trượt-mô-phỏng-arxiv261220649) |
| v1.3.0 | [Graphic TSP subcubic: mốc 17/13, heuristic cổ điển đứng ở đâu (mô phỏng arXiv:2612.25813)](docs/GHI-CHU-CHI-TIET.md#v130--graphic-tsp-subcubic-mốc-1713-heuristic-cổ-điển-đứng-ở-đâu-mô-phỏng-arxiv261225813) |

</details>

## Cách đọc một module

Mỗi chủ đề gồm ba phần khớp nhau:

- `algo_playground/<module>.py` — cài đặt và tài liệu trong docstring.
- `tests/test_<module>.py` — test đối chiếu oracle, bất biến và ca biên.
- `benchmarks/bench_<module>.py` — benchmark tái lập, in bảng số liệu dùng trong ghi chú.

Ghi chú phân tích đầy đủ của từng phiên bản ở [docs/GHI-CHU-CHI-TIET.md](docs/GHI-CHU-CHI-TIET.md).

## Giấy phép

MIT. Xem [LICENSE](LICENSE).
