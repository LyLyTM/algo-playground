# Ghi chú chi tiết từng phiên bản

Tài liệu này giữ nguyên ghi chú phân tích đầy đủ của từng phiên bản algo-playground. Trang chính ở [README](../README.md).

# algo-playground 🪷

Thuật toán viết lại từ đầu bằng Python thuần (chỉ thư viện chuẩn), mỗi thuật toán kèm **test đối chiếu với oracle** và **benchmark tái lập được** — để thấy rõ khi nào bản "thông minh" thật sự thắng bản naive, và khi nào không.

> **English summary:** Algorithms reimplemented from scratch in pure Python (stdlib only), each with oracle-checked tests and reproducible benchmarks. v0.1.0 covers string matching (naive, KMP, Boyer–Moore–Horspool, Rabin–Karp, Aho–Corasick); v0.2.0 adds cache replacement policies (FIFO, LRU, LFU, CLOCK, SIEVE, Belady oracle, two-tier exclusive cache); v0.3.0 adds W-TinyLFU admission policy (Count-Min Sketch frequency sketch with aging) that fixes the loop blind spot: 0% -> 79.25% hit-rate, near the 79.76% Belady ceiling; v0.4.0 adds probabilistic structures (Bloom filter, HyperLogLog, Count Sketch) with measured-vs-theory error tables; v0.5.0 adds shortest paths (Dijkstra, A*, bidirectional Dijkstra, 0-1 BFS, Bellman-Ford) benchmarked by expanded-node counts: A* expands 399 vs Dijkstra's 40,000 nodes on an open 200x200 grid, while bidirectional search expands 36x fewer nodes on a sparse random graph yet runs slower in Python once reverse-graph construction is counted; v0.6.0 adds sorting (introsort with Bentley-McIlroy 3-way partition, LSD radix sort for integers, a miniature TimSort with natural runs) benchmarked across eight data distributions: radix wins on random 32-bit ints, TimSort-lite wins on structured data (2 runs, ~100k comparisons on organ-pipe where introsort needs 169 heapsort rescues), and CPython's C Timsort beats all pure-Python versions by 10-70x; v0.7.0 adds an adaptive W-TinyLFU that hill-climbs its window size using per-slot hit density plus ghost-list regret: on a burst trace it expands the window 1% -> 85% and lifts hit-rate 38.94% -> 65.81% (best fixed ratio known in advance: 67.71%), while on Zipf/scan/loop it stays at 1% and matches the fixed optimum; on phase-change traces it beats every fixed ratio (68.03% vs 53.33% best fixed); v0.8.0 adds ARC (Megiddo & Modha, FAST'03) — T1 recency + T2 frequency + ghost lists B1/B2 with self-tuning target p, no admission policy — and pits the two philosophies against each other: ARC nearly matches the adaptive W-TinyLFU on burst (65.20% vs 65.81%) and hits the scan ceiling, but is completely loop-blind (0.00% vs 79.25%) because when the working set exceeds capacity T1 fills the whole cache, evictions bypass the ghost lists, and p never moves; v0.9.0 adds minimum spanning forests (Kruskal with union-find, Prim with a lazy heap, Boruvka) checked against a brute-force oracle on 300 random graphs: in pure Python Kruskal wins every density tested because Timsort runs in C and it stops after n-1 edges (examining only 2,080 of 244,650 edges on a dense graph), while Prim's heap pushes ~E entries through Python-level loops and Boruvka rescans all edges for each of its ~5 phases; v0.10.0 adds LIRS (Jiang & Zhang, SIGMETRICS'02) — inter-reference recency measured by a history stack with ghost entries, fixed 99/1 LIR/HIR split, no admission and no self-tuning: it fixes ARC's loop blindness (78.62% vs 0.00%, near W-TinyLFU's 79.25%) by pinning the first 126 loop keys as LIR and pruning the rest before they can return, and it matches the adaptive W-TinyLFU on phase-change traces (~68%), but it loses on burst (57.84% vs 65.81%) and Zipf (54.55% vs SIEVE 57.17%), a lir_ratio sweep shows no single fixed split wins everywhere (burst wants 50%, loop wants 99%), and its history stack grows to 20,266 entries on a scan trace at capacity 128 — metadata cost the other policies do not pay; v0.11.0 adds ordered maps (a span-augmented skip list and a treap with split/merge, both with rank/select/floor/ceiling/range) checked against a dict+sorted oracle over 3,000 random operations each: at n=30,000 the treap beats the skip list on lookup/rank/select (shallower constant, height 35 vs 8 express levels but far fewer Python-level hops), yet a plain bisect-insort list beats both on almost everything in CPython because its O(n) insert/delete memmove runs in C (random insert 142 ms vs ~270-280 ms; select 1.1 ms vs 102-138 ms) -- the ordered structures only pull ahead of dict+sort on repeated ordered scans, and their real value is the operations a list cannot do cheaply at scale: split/merge, rank/select under churn, and guaranteed log-depth on sorted input.; v0.12.0 adds range-query structures (Fenwick tree with find-kth by binary lifting, lazy segment tree with range add + sum/min/max, sparse table for O(1) idempotent RMQ, sqrt decomposition) benchmarked at n=100,000 across range lengths 10/1,000/50,000 against C slice baselines: sum(a[l:r]) wins on length-10 ranges (3.9 ms per 10k queries vs Fenwick 24.2) but collapses at length 50,000 (11,670 ms vs Fenwick's flat 24.0), the sparse table answers range-min in a flat ~3.8 ms at every length, static prefix sums are fastest of all (1.2-1.6 ms) but cannot absorb updates, and sqrt decomposition beats the recursive segment tree on every measured operation in CPython despite O(sqrt n) vs O(log n) -- the segment tree's value is generality (range add with sum+min+max together), not raw speed here. v0.13.0 adds offline dynamic connectivity (rollback DSU with parity + segment tree over time), answering connected/components/bipartite queries on an add/remove edge stream: it beats rebuild-a-DSU-per-query by 5.4x when edges live ~50 events and 61.2x when they live ~10,000, and giving up path compression (the price of rollback) costs 1.68x on a find-heavy workload. v0.14.0 adds persistent segment trees (immutable nodes in parallel arrays, shared null node): a versioned array where each point update creates O(log n) nodes and every old version stays queryable and branchable, plus merge/diff between versions that prune shared subtrees, and the chairman tree for k-th smallest / value-range counts in any subarray. Measured: at n=100,000 an update keeping all versions takes 23.2 ms per 2,000 vs 235.0 ms for list.copy() (and ~422 bytes per version vs 800,000), diffing versions diverged by 1 update takes 0.01 ms vs a 5.81 ms zip-scan, and k-th smallest over random windows of n=50,000 takes 22.4 ms per 2,000 queries vs 5,618 ms for sorted(slice) -- at the price of a 406 ms build and 16.7 nodes per element; at n=1,000 plain copying still wins on update time (2.7 vs 12.2 ms) because memmove in C is hard to beat. v0.15.0 adds a Link-Cut Tree (Sleator & Tarjan 1983) for *online* dynamic forests -- link/cut/reroot/path-aggregate/LCA in amortized O(log n) via preferred-path decomposition into splay trees, the online counterpart of v0.13.0's offline trick. Measured honestly against a BFS-per-query dynamic baseline and a static parent-climbing baseline: rewiring a 5,000-node spanning tree (path query + cut + relink, 1,000 cycles) runs 7.2x faster than BFS, and random path queries on a chain stay flat at ~0.09 ms/query from n=1,000 to 50,000 (26.8 splay rotations/query) while parent-climbing grows linearly 0.023 -> 1.210 ms/query; but on a static balanced tree parent-climbing wins by ~94x (paths are ~28 nodes, splay constants dominate), and on a sparse dynamic forest with small components plain BFS still beats the LCT 1.4x -- the structure only pays when components are large and paths are long. v0.16.0 adds a B-tree ordered map (Bayer & McCreight 1972, CLRS minimum-degree convention) with proactive-split insert, borrow/merge delete, O(n) bulk-load from sorted input, and subtree counts enabling rank/select -- the structure behind most databases and filesystems, where a node is a disk page and height is page reads. Measured at n=200,000: raising the minimum degree t from 2 to 256 cuts height 9 -> 2 and node touches per lookup 8.63 -> 2.00 (lookup 66.2 -> 23.7 ms per 20,000), beating the v0.11 treap's 45.9 ms (height 45) though not a static bisect list (13.3 ms); bulk-load is 7x faster than incremental sorted insert (62.3 vs 434.8 ms) and uses half the nodes (3,186 vs 6,452, height 3 vs 4); but rank/select scan child counts linearly in Python, so treap rank still wins (87.4 vs 105.2 ms) despite touching ~15x more nodes -- fanout buys page reads, not Python-level loops. v0.17.0 adds an Euler Tour Tree (Henzinger & King 1995) -- each tree stored as its Euler tour (3k-2 entries: one per vertex, two directed arcs per edge) in an implicit treap with parent pointers, so link/cut/reroot are split/merge rotations and whole-component aggregates (size, value sum) are read off the treap root. It complements the v0.15.0 Link-Cut Tree, which answers path aggregates but needs extra machinery for component aggregates, while a plain DSU cannot cut at all. Measured: rewiring a 5,000-node spanning tree (component-sum query + cut + query + relink, 1,000 cycles) runs 7.1x faster than BFS-per-query (276.7 vs 1,954.1 ms), and component-sum queries on a chain stay flat (~3.4 ms per 2,000) from n=1,000 to 50,000 while BFS grows 447 -> 27,405 ms; the price is ~48 us per link when building and 3k-2 treap nodes of memory, and there are no path/LCA queries. v0.18.0 bounds the LIRS history stack from v0.10.0, whose one measured flaw was unbounded metadata (20,266 stack entries at capacity 128 on a scan trace): capping the stack at 4x capacity -- forgetting bottom HIR/ghost entries and letting bottom LIR entries go 'orphan' (still resident, rejoining the stack on next access) -- keeps hit-rate identical on six of seven traces and within 0.02 points on Zipf, while scan metadata drops 20,266 -> 574; a 2x cap already costs 4 points on Zipf and 8.6 points on a burst-to-loop phase change, and a 1x cap collapses that trace 68.18% -> 30.98% because IRR evidence is forgotten before keys return. v0.19.0 fixes the B-tree's one measured weakness from v0.16.0 -- rank/select scanning child counts linearly in Python, which made treap rank win despite touching ~15x more nodes -- by keeping a small Fenwick tree over child slots inside every internal node (slot weight = subtree count + separator key), so prefix sums and slot lookup are O(log t) per level: at n=200,000 rank at t=64 drops 105.5 -> 36.7 ms per 20,000 queries (now beating the treap's 63.1 ms) and select at t=256 drops 598.5 -> 33.6 ms; the price is on the write side, where insert/delete churn runs 17-54% slower than v0.18.0 because every level now pays a Fenwick point update and structural changes rebuild node indexes -- a read/write trade-off worth taking only when rank/select are actually queried. v0.20.0 adds subtree aggregates to the Link-Cut Tree via virtual children -- each vertex keeps the aggregate of its non-preferred child subtrees (sum/size as running totals, min/max as lazy-deletion heaps), and access() moves segments in and out of that virtual aggregate as preferred paths switch; the price is giving up evert, since rerooting invalidates virtual aggregates, so this is a rooted forest (link a tree root under a parent, cut a vertex from its parent) with stable LCA. Measured: on a balanced 20,000-node tree the crossover against DFS-recompute sits at a subtree of roughly 100-250 vertices (depth 6, ~255 nodes: 78.4 vs 118.8 ms per 2,000 queries; depth 8, ~63 nodes: 120.8 vs 33.5 ms), rewiring a ~n/4 subtree 1,000 times with a root query each step runs 28.4 ms vs DFS 6,322.4 ms, and star-hub leaf churn beats C max() rescans 52.7x; but on a static tree an Euler-tour + Fenwick answers the same subtree sums 33.7x faster -- the LCT only pays when link/cut actually happen. v0.21.0 adds substring indexes -- a suffix automaton (Blumer et al. 1985, at most 2n-1 states, built online) and a suffix array with Kasai LCP (prefix-doubling + counting sort) -- answering occurrence counts (overlapping included), distinct-substring counts, longest repeated/common substrings and the k-th substring lexicographically. Measured at n=50,000: the SAM builds 2-13x faster than the SA (60-153 ms vs 295-800 ms; the SA's doubling rounds grow with the longest repeat, so repetitive text is its worst case while the SAM collapses to n+1 states on 'a'*n and the Fibonacci word), occurrence queries run 4-6x faster than SA binary search and 10-40x faster than rescanning with C `in` per pattern (but the ~130 ms build only amortises after roughly 1,500-5,000 patterns), counting distinct substrings by enumeration already costs 10.4 s at n=2,000 vs 4.0 ms for build+formula, and longest-common-substring against a second 50,000-char text takes 18.9 ms where difflib needs 173 ms at n=5,000. v0.22.0 adds the Burrows-Wheeler transform and an FM-index (Ferragina & Manzini 2000) -- backward search over the BWT with Occ checkpoints and a sampled suffix array, answering count/locate without storing the text at all (reconstruct/extract rebuild it from the BWT alone). Measured at n=50,000: the index is 124-168 KiB vs 830 KiB for suffix array + LCP + text (5-6.6x smaller; the Python SAM is ~11-17 MB of dicts), and the BWT collapses to 12 runs on the Fibonacci word and 1,384 runs on periodic text with 1% noise vs 37,346 runs on random DNA -- the compressibility the r-index exploits. The price is query speed: counting 5,000 patterns takes 30-90 ms vs the SAM's 6-13 ms (two rank queries per character, Python-level loop) and locate pays up to sa_step LF steps per occurrence (sa_step 4 -> 512 shrinks the index 671 -> 99 KiB while locate slows 3.7 -> 49.1 ms). v0.23.0 adds the r-index (Gagie, Navarro & Prezza) -- run-length BWT, suffix-array samples only at run boundaries, toehold backward search and phi-function enumeration, so the whole index is O(r) in the number of BWT runs with no tuning parameters. Measured at n=50,000 with packed array('I') storage (~36 bytes/run): on the Fibonacci word (12 runs) the index is 1.7 KiB vs the FM-index's 125.9 KiB (75x smaller) and on periodic text with 1% noise (1,384 runs) 56.2 vs 168.3 KiB, but on Zipf text (20,991 runs) and random DNA (37,346 runs) it is 4.5x and 10x *larger* than the FM-index -- in Python the break-even sits near r/n ~ 7%, so the r-index only pays on genuinely repetitive text. Counting is 3x slower than FM (bisect rank vs C bytes.count), but locate is 7-30x faster because each extra occurrence costs one phi predecessor search instead of up to sa_step LF steps (Fibonacci word, ~992k occurrences: 515 vs 9,494 ms; 'aaa' in 'a'*50,000 from a 1,104-byte index: 14.6 vs 442.8 ms). v0.24.0 adds a Fibonacci heap (Fredman & Tarjan 1987) -- lazy root list, consolidation on extract-min, cut-on-decrease-key with the marked-bit cascading rule, O(1) amortised insert/meld/decrease-key -- and measures the textbook promise against CPython reality: push+pop of 100,000 random keys takes 1,941 ms vs heapq's 167 ms (12x slower; even a pure-Python indexed binary heap takes 1,125 ms), and Dijkstra loses at both densities tested (sparse n=20,000: 379 vs 58 ms; dense n=2,000 degree~100: 52 vs 29 ms, because only ~7.5k of 200k edge relaxations actually improve a distance). The heap only wins under a decrease-key flood: with 20,000 nodes decreased 100 times each it takes 873 ms vs heapq-lazy's 3,199 ms and indexed-binary's 1,063 ms, crossing heapq somewhere between 5 and 20 decreases per node -- and most of that win is decrease on un-consolidated roots (cuts=0), i.e. a plain key write. Meld is O(1) as promised but irrelevant end-to-end: melding 100x1,000 then popping all takes 2,000 ms vs 62 ms for extend+heapify, because extract-min consolidation dominates everything. v0.25.0 adds a pairing heap (Fredman, Sedgewick, Sleator & Tarjan 1986, two-pass and multipass variants) -- one tree, one link operation, no degree/marked-bit/consolidation machinery -- and pits it against the Fibonacci heap it was designed to replace in practice: it is 1.3-2.7x faster than the Fibonacci heap on every scenario measured (push+pop 100,000 random keys 1,038 vs 1,916 ms; decreasing insertion, where pairing degenerates to a chain, 212 vs 573 ms; random delete of half of 50,000 nodes 272 vs 593 ms), beats heapq-lazy already at 5 decreases per node (186 vs 205 ms, where Fibonacci needed between 5 and 20) and indexed-binary from 20 decreases per node, because most decreases never cut (only 46,051 cuts out of 2,000,000 decreases at R=100 -- the parent is usually already smaller). Two-pass beats multipass except on sorted input. But heapq still wins plain push/pop 7x (148 ms) and Dijkstra at both densities (sparse 52 vs 213 ms, dense 22 vs 34 ms), so in CPython the pairing heap is the better *teaching* heap and the better decrease-heavy heap, not a heapq replacement. v0.26.0 simulates the multi-agent evidence echo (after 'More Agents, More Echo', arXiv:2612.24280): one strong shared fact plus weak private facts per agent, aggregated naively vs fingerprint-deduplicated (8-byte) vs sqrt/cap damping. When the shared fact misleads, naive accuracy *falls* as agents are added (34.8% at 1 agent -> 7.1% at 17 -> 1.9% at 25) while dedup rises (34.8% -> 99.7% at 17); damping only delays the collapse. When the shared fact is right 80% of the time, naive accuracy stalls near 82% and its Brier score worsens with more agents (0.120 -> 0.175) -- echo buys overconfidence, not correctness -- while dedup reaches 99.9%. Fingerprint size is nearly free insurance: 16 bits already loses only 0.68% of 1,000 distinct facts to collisions, 32/64 bits lose none measured; the real hole is paraphrase, where the same source under different ids defeats fingerprint dedup and only origin-based dedup catches it. v0.27.0 simulates digit-budget quantization (after arXiv:2612.20748): on hardwired silicon a weight costs one shift-add per non-zero canonical-signed-digit (CSD), so rounding minimises squared error plus lambda times CSD digit count instead of error alone. On a 128x128 Gaussian matrix with 1% x6 outliers (per-row symmetric scales), plain int8 already averages 2.209 CSD digits/weight vs 2.591 binary popcount; lambda=3 cuts digits 26.1% (2.209 -> 1.631, shift-adds 1.227 -> 0.691) while relative MSE rises 0.017% -> 0.140%, and lambda=15 halves the digits at 0.724% relative MSE -- still 4x more accurate than power-of-two weights (2.872%) at fewer shift-adds, and far ahead of int4 (5.445%) or ternary (34.5%). Weighting the error by per-column sensitivity (diagonal-Hessian proxy) dominates the uniform penalty: at lambda=0.5 it has both fewer digits (1.967 vs 2.046) and lower sensitivity-weighted error (0.023% vs 0.027%). Independent per-weight rounding only -- the paper's GPTQ error compensation is not reproduced. v0.28.0 simulates speculative decoding: exact rejection-sampling verification (output distribution provably equal to the target for any draft, checked by analytic enumeration in tests) vs FLy-style relaxed greedy verification (a mismatch in a high-entropy region is tentatively accepted and only rolled back if a second mismatch lands within window W). Measured on synthetic distributions with draft cost 0.1 target forwards/token: tokens/round tracks the (1-alpha^(gamma+1))/(1-alpha) theory within ~0.04, the optimal block length gamma shrinks as the draft worsens (gamma=8 best at alpha=0.89, gamma=1 at alpha<=0.40, and gamma=16 is *slower than autoregressive* once alpha<=0.58 because draft tokens still cost compute); FLy W=4 buys +34% tokens/round over exact greedy (3.21 -> 4.29) at 6.6% off-argmax tokens and 0.040 nats mean regret, W=1 buys +88% at 14.7% off-target, and the entropy gate only discriminates at intermediate temperatures (at T=1.2 thresholds 0.5 and 0.7 are indistinguishable because entropy is almost always high). v0.29.0 simulates adaptive action-chunk horizons for robot policies (after WM-Horizon, arXiv:2612.24268): a policy emits an open-loop chunk of actions and a cheap divergence signal decides whether to stop the chunk early and replan, benchmarked against fixed chunks 1/2/4/8/16 and a noiseless-signal oracle on identical disturbance streams (common random numbers). In the storm regime fixed-16 collapses to 77.2% success while adaptive threshold 0.15 holds 99.8% with 6.96 policy calls -- fewer than fixed-4's 9.02 calls at 99.2%; in calm conditions adaptive degenerates to fixed-16 (same 2.06 calls, 100%). Signal quality splits into two failure modes: symmetric measurement noise only causes false alarms (sigma 0 -> 0.4 raises calls 9.17 -> 16.80, success stays 99.8% -- fail-safe), while an under-reporting signal (scale 0.15) silently drops success to 84.8% -- calibration, not noise, is the dangerous axis. v0.30.0 simulates tiered context memory (after SpillKV, arXiv:2612.24831): a fact stream with shifting topics, one-shot rare keys and quiet updates flows through a sliding L0, a fixed-size salience summary L1, selective verbatim L2 segments and a host-side full-text L3 that is only fetched when the system *notices* its GPU answer is missing or stale (awareness probability). GPU tokens stay at a 3,584 cap while full context grows 32k -> 512k, but the bill moves to fetches (0.16 -> 0.85 per old-salient query as the stream lengthens 16x). Awareness is the main lever (old/rare exact recall 0-23% at awareness 0, ~90% at 0.9, same GPU cap); enlarging the summary converts misses into stale answers rather than only exact ones (L1 128 -> 384 slots: miss 67.7% -> 0%, exact 22.8% -> 63.5%, stale 9.5% -> 36.5%, because quiet updates lose to the old slot); and at equal GPU budget summary slots beat verbatim L2 segments for fact recall (63.5% vs 22.8% old-salient exact), since a slot costs 8 tokens/fact against 16 for a segment whose other facts are mostly never asked. v0.44.0 simulates Hydra-style multi-peer research over a shared message board (independent vs board vs claim-lease vs selective verification, fractional-knapsack oracle bound): at fixed cost budget independent peers hurt (K=1->8 reward 113.79 -> 77.25) and lease gains come from skill diversity, not parallelism (identical peers gain exactly nothing); board delay 0.5 collapses lease back to board-level duplication; selective verification of high-value shards pays from 10% extraction error while verify-everything is a tax; short lease TTLs only pay when peers hang outright; and sitting expensive peers out lifts reward 131.07 -> 148.71 at 4.7x makespan. v0.49.0 simulates Facet-style chunk summaries for sparse attention (arXiv:2612.23927): skipped chunks are kept as a second-order Taylor summary of the chunk log-partition around an anchor query (tilted key/value means, key covariance, cross-covariance Jacobian), with a certified tangent/curvature bracket on the log-mass and a diameter bound on the output remainder. Summarizing beats pruning by two orders of magnitude at equal exact budget (output error 0.0007 vs 0.2148 at 4/16 exact chunks) because dropped mass is lost whole while summarized mass is only approximated; but the full-Hessian summary costs more ops than exact attention at dim 16 / chunk 32 / 32 queries (12,928 vs 12,288) once the m*d^2 setup is amortized, while tangent/diagonal summaries are 2.4-2.6x cheaper than exact at nearly the same output error, and the certified bound overshoots the actual error ~1,354x, so using it as a stopping rule computes nearly every chunk exactly. v0.50.0 simulates Audited Discovery (arXiv:2612.23740): an agent tests 500 hypotheses on a discovery split and registers claims, an independent audit runs Benjamini-Hochberg on holdout p-values of the claims only; self-reporting is 39% false claims (88% when only 1% of hypotheses are real), BH on the discovery half finds 8.1 true discoveries while the audit finds 16.4 at FDR 0.018 (full-data BH ceiling 30.5, the price of splitting); peeking at 10 analyses per hypothesis destroys self-report (FDR 0.78) and BH on the peeked data (0.43) but the audit stays at 0.035 because null claim p-values on the holdout remain uniform regardless of how claims were selected — peeking only taxes audit power by diluting the claim pool (16.8 -> 13.0 true at 10 tries, 10.8 at 20); the split fraction has a plateau optimum at f=0.3-0.5, the claim threshold peaks at claim_alpha=0.1, and below f=0.3 skipping the claim filter entirely (BH on all holdout p-values) beats the audit because weak discovery drops true claims before they can be audited. v0.51.0 simulates MORL/D-MORL (arXiv:2612.24687): a policy with hidden skill trains on a pool of five orchestrations (simple ones teach early but cap low, complex ones only unlock once skill is high), GRPO groups give learning signal proportional to within-group reward variance times remaining headroom, and allocators only see mean rewards of arms they fund, so abandoned arms' estimates freeze while skill drifts. Reward-greedy and plain UCB stick at the simple orchestration's cap (skill 0.380-0.394), Discounted-UCB revives abandoned arms and reaches 0.685 with the best training reward, uniform allocation reaches 0.761 but wastes 40.8% dead groups, and a signal-objective Discounted-UCB (bandit on p_hat(1-p_hat) instead of reward) reaches 0.864 with 4.8% dead groups against a DP oracle ceiling of 0.990; gamma=1 collapses back to greedy, a pool with no bridging orchestration caps even the oracle at 0.398, and on a sparse bridge pool the signal bandit loses to uniform (0.404 vs 0.673) because its exploration scale cannot see the initially near-zero-signal bridge. v0.52.0 simulates Penumbra (arXiv:2612.23910): certified sparse attention where each skipped key carries a 4-bit shadow key plus its own quantization error norm, so its score interval q.k_hat +- ||q||.e certifies retained softmax mass per query row, against chunk-summary (center+radius) tile bounds, uncertified shadow top-k, and a minimum-exact oracle. At tau=0.90 on 512 clustered keys (dim 32) penumbra-4bit computes 26.2% of keys exactly (retained 0.941, certificate never violated) vs 66.4% for tile bounds and a 16.6% oracle floor -- the same ordering the paper reports on Llama-3.1-8B (31.8% vs 72.6%); cluster spread 0.15->0.70 collapses tile bounds 38.3%->93.4% exact while penumbra stays ~25%, because a shared bound pays for the worst key in the chunk. The hidden price is Cauchy-Schwarz slack: the interval is a median 8.5x wider than the actual score error at dim 32 (16.9x at dim 128) since quantization error is near-orthogonal to q, which is why retained overshoots to 0.941; 4 bits is the knee (2/3/4/6/8 bits: 78.8/39.6/26.2/18.6/17.1% exact). Uncertified shadow top-k matches the oracle count but silently violates tau (min retained 0.898), understating the stored error norm makes the certificate lie (norm=0: certified 100%, min retained 0.899), and one x30 outlier channel breaks a shared per-tensor scale (exact 20.1%->93.0%) while per-key scales are unaffected. v0.53.0 adds RL-expert merging (simulating Merging RL Experts, arXiv:2612.24751): each expert update carries skill on a disjoint private block plus a correlated push on a small shared sensitive coordinate set, general-domain drift is a Fisher quadratic form, and the merged drift is superadditive (measured ratio 1.69 at K=4, closed form 1+share*(K-1)*rho predicts 1.73; rho=0 is additive 1.03, rho=1 reaches 2.29, K=8 reaches 2.53 while sum retention falls to 0.657). Selective reversion of the 24 sensitive coordinates cuts drift 70% (1.625->0.485) while raising retention 0.912->0.960, and at matched L2 displacement uniform scaling has 3x the drift (1.454) at lower retention; ranking coordinates by sensitivity alone nearly matches the oracle set (0.485/0.960 vs 0.486/0.961) while the greedy Fisher-times-delta-squared score cuts drift further (0.360) but bites skill coordinates (retention 0.753), magnitude ranking is blind to Fisher (0.882/0.502) and random reversion barely helps (1.531). TIES trimming is surprisingly strong here (0.607/0.971) because the sensitive pushes are small, DARE is unbiased in expectation but pays a closed-form variance tax (drop 0.9: expected drift 0.542 vs average 0.073, retention -0.142), noisy Fisher estimates degrade reversion smoothly (lognormal sigma 2: drift 1.087), and even when real skill lives on the sensitive coordinates reversion still protects retention because the sum overshoots them K-fold (skill 0.10: sum retention -0.175, reverted 0.631). v0.54.0 simulates ADAPT-M observation-adaptive latent priors for ACT/CVAE action heads: a fixed N(0,I) prior pays 0.5*L*tau^2 nats for observation information it cannot use (expected KL 5.43 vs 2.51 diagonal-adaptive, sampling success 0.106 vs 0.457), the irreducible style term I(z;mode|obs) saturates at ln2 while the Gaussian-prior approximation price keeps growing, plugging in the prior mean lands exactly between the two style modes (success 0.000) yet a ridge-learned prior from only 20 demos plugs in at 0.844 because its mean error lies along the style direction - more data monotonically improves KL while driving plug-in success to 0.001, and the KL-optimal prior variance is about 5x wider than the success-optimal one. v0.55.0 simulates multi-view identity assignment as Minimum Cost Multicut (arXiv:2612.23742): masks are nodes, pairwise log-odds affinities (appearance + geometry channels) are edges, and the identity assignment is the globally optimal partition, checked against a brute-force Bell-number oracle at small n. The threshold connected-components heuristic collapses by chaining (F1 0.283 at noise 1.0, one cluster at noise 1.4) because among ~700 cross-object pairs a few accidentally positive affinities bridge everything, while average-linkage agglomerative merging stays at F1 1.000 and local search on the multicut objective reaches 0.976 even at noise 2.0. A systematic affinity bias is not noise but a cluster-count knob with a cliff at |bias| = total signal (3.2): beyond it the exact optimum itself merges everything (F1 0.186) or shatters, complete linkage is immune to positive bias (F1 1.000 at bias +3.5) but fragments under noise, missing edges and negative bias, and local search initialized from the chained CC partition gets stuck in over-merged clusters with a strictly worse objective than the same search from singletons. Lookalike objects that are identical in appearance merge until the geometry channel is weighted about 2x, missing edges are an information limit where all solvers converge (F1 0.177 at 10% observed), and agglomerative/local search hit the exact objective at moderate noise while CC leaves a gap of 66.6 at noise 1.6. v0.56.0 simulates DP-Prefix (arXiv:2612.23651): sharing a KV prefix cache across users leaks membership through hit/miss timing, so admission to the shared cache is gated by a noisy popularity count (distinct-user count plus one Laplace(1/epsilon) draw against a ln(1/delta)/epsilon threshold, sticky once admitted), against isolated per-user caches, ungated sharing, and deterministic k-anonymity admission. At cache 128 with 30% private prefixes, ungated sharing hits 0.638 with attacker membership advantage 0.995, isolation hits 0.104 (modeled TTFT 9.07 vs 4.26), k=5 admission hits 0.602 at advantage 0, and noisy epsilon=2 matches k=5 (0.602) while epsilon=4 reaches 0.613, both at measured advantage 0 (closed-form admission probability at count 1 is 0.0027 at epsilon=4); epsilon=8 nearly matches ungated hit (0.628) but advantage rises to 0.140. The gate is also cache hygiene: at capacity <=64 gated policies beat ungated sharing (0.404-0.412 vs 0.349 at 32) because private prefixes pollute the shared cache, while at capacity 512 ungated wins 0.983 vs 0.648 since gated policies never serve private repeats; when private traffic reaches 70% isolation beats the gate (0.322 vs 0.242). k-anonymity breaks sharply under Sybil identities (k=5: 3 Sybils advantage 0, 4 Sybils advantage 1.000), query-level counting is inflatable by one user repeating a private prefix 50 times while distinct-user counting and per-user contribution clipping are not, eviction erases the timing channel on its own (background 1,000 queries: shared advantage 0), and a newly popular prefix pays an admission delay of roughly the threshold in queries (first hit after ~10 queries at epsilon=1, ~20 at epsilon=0.5, vs 1 ungated). v0.57.0 simulates ReTree sibling-branch recovery in tree speculative decoding (arXiv:2612.26034): grafting an already-scored sibling subtree at a mismatch lifts accepted tokens per round 3.09 -> 3.45 at budget 16 (+11.5%, same direction as the paper) but exactness against the true greedy sequence falls to 83.5% when the target is context-sensitive, because the grafted logits were scored under the sibling prefix; a learned per-token frequency gate (path prior) recovers exactness to 93.7% with more exact tokens than a target-probability gate (3.147 vs 3.115), the probability gate stops working once context sensitivity dominates, and recovery is exactly lossless only at sensitivity 0 or under a context-match gate that almost never fires.
 v0.31.0 simulates constant-size associative memory (after Delta-Softmax Attention, arXiv:2612.20844): additive linear attention, decay, the delta rule (read the current prediction for a key and write only the error, selectively erasing its old contribution) and a sharpened-kernel variant, on a fact stream with persistent facts, overwrites and near-duplicate 'twin' keys carrying opposite values, all in a 64-float state. Additive memory cannot overwrite (55.7% on overwritten keys -- old and new cancel) but keeps persistent facts best (92.6%); delta beta=1.0 flips the profile (87.1% overwritten, 70.5% persistent, because every later write also erases the correlated component of old facts); beta=0.5 plus kernel sharpening p=5 is the best compromise (78.8% overall). The catch is write floods: 1,000 one-shot filler writes collapse delta below additive (47.8% vs 55.0%) because each filler write is a full selective-erase step, while additive filler is mere noise around a persistent signal -- selective erase needs an admission gate, not just a better update rule.
 v0.32.0 simulates bound-certified sparse attention (after Canopy, arXiv:2612.21620): keys form a coarse-to-fine chunk tree, each node keeps a ball sketch (centroid + radius) and a channel-range box giving upper/lower bounds on every attention score inside it, and chunks are expanded best-first either to a key budget or until the bounds *prove* the dropped softmax mass is at most epsilon. On clustered keys (n=4,096, dim 32) budget mode tracks the pooled-centroid flat heuristic almost exactly (85.2% vs 85.3% retained mass at 512 keys, oracle 86.5%) -- when chunks are topic-pure, centroid scoring is already near-optimal and the bound buys nothing for selection; what it buys is the certificate and needle robustness (a perfect-match key hidden in an adversarial chunk is found, retained mass 0.217 vs flat's 0.052). The certificate is expensive: proving at most 3% dropped mass still examines 85.1% of keys (true dropped mass 0.12%, a ~26x slack), and it degrades with cluster spread (sigma 0.1 -> 1.0: certified selection 56.6% -> 99.9%) and dimension (dim 8 -> 128: 51.7% -> 97.4%). Shuffling key order collapses both heuristics to random-level retained mass (19.1% vs oracle 86.5%) while the certified mode honestly degenerates to dense attention (100% examined) -- locality is the real assumption, and only the bound knows when it fails.
 v0.33.0 simulates self-distilled principle memory for agents (after DiME, arXiv:2612.24873): a stream of tasks from hidden regimes, each with one best method, a noisy cue naming the regime 85% of the time, and phase 2 drawn from entirely new task families. Distilling experience into a bounded (cue, method) principle table transfers to the new families at 81.0% success vs 58.5% for a context-free bandit and 90.0% oracle -- and a raw episodic log with kNN retrieval transfers just as well (80.8%) *while the surface embedding still carries the cue signal*, at 2,400 stored episodes and 2.74M distance evaluations against the distilled table's 20 entries; when family surface drowns the cue (surface_scale 4) the raw log collapses to 65.1% while distilled is invariant. The failure modes are the point: systematic poisoned feedback (always praising one wrong method) is aggregated away up to ~20% poison, but at 45% the distilled memory confidently adopts 2.25 wrong principles out of 4 and falls *below* the raw log (45.8% vs 49.7%) -- transfer is also blast radius. Principle drift (the regime-to-method map rotates mid-stream) leaves no-decay distilled memory at 53.5%, no better than the global bandit, while exponential decay 0.995 recovers to 78.3%; but decay fights the adoption gate (support shrinks below the threshold, gated+decay adopts 0.50 principles and stalls at 56.8%), and a gate whose fallback is the global bandit starves itself of evidence for non-majority methods (64.2% vs 80.4% with least-tried exploration). No exploration at all locks in early noise (72.6% vs 81.0% at epsilon 0.05). v0.34.0 simulates exactly-once side effects in a durable workflow (after the crash-recovery/ledger design space of runtimes such as Future AGI Omega): a DAG of tasks each applying one external effect at a sink, with crashes injected before the effect, after the effect but before the commit, or after the commit. Naive restart-from-scratch duplicates everything already applied and collapses exponentially with workflow length (at 2% crash probability per attempt, a 200-task chain needs 2,429 attempts and 2,213 duplicate effects on average, vs 202 attempts for checkpointing). Checkpointing after each task duplicates only in the after-effect-before-commit window (1.83 duplicates per 50-task DAG at 10% crash probability), but batching checkpoints is a trap: flushing every 50 tasks cuts durable writes 200 -> 4 while duplicates explode 3.6 -> 761, because rework is itself re-exposed to crashes. A write-ahead intent ledger with idempotency keys buys exactly nothing on its own -- with a plain sink, ledger+redo duplicates identically to checkpointing at twice the durable writes; what the ledger buys is the *choice* to skip instead, trading duplicates for lost effects (2.03 lost per 50 tasks at 10% crashes, zero duplicates). Exactly-once observable effects appear only when the sink itself deduplicates by idempotency key; attempts remain at-least-once. The tests enumerate every single-crash cell to prove no recovery policy wins both windows against a non-idempotent sink. v0.35.0 simulates incremental inference with managed state (after InferGen, arXiv:2612.18018): a toy causal sequence model run three ways -- full prefix recompute per new token, incremental state reuse, and sparse state checkpointing for edit/rollback/fork -- with outputs required to match the recompute oracle bitwise. Append-only generation is the easy case (steps drop by (n+1)/2, 128.5x at n=256, 59x in wall time); the cost moves to invalidation: editing a token at position p replays the whole suffix (512 steps at p=0 of n=512, 7 steps at p=0.99), sparse checkpoints add at most k-1 replay steps, and with no checkpoints even editing the last token replays all 512 steps. Branching (rollback to a random point, then diverge) replays ~k/2 steps per branch at n/k stored states (k=16: 7.8 replay steps/branch for 528 state floats vs 8,208 dense; no checkpoints: 257.1 steps/branch), and the cost model k* = sqrt(2*float_price*n*d/branches) usually lands below 1 -- dense checkpointing is optimal unless memory is priced high or branches are rare. Forgetting to invalidate is the silent failure: with a contractive model the stale-cache output error decays geometrically with distance from the edit (1.64 at the last token to 3e-5 ten tokens back at scale 0.5, exactly 0.0 in float64 from the start of a 120-token sequence), but with an expansive model (scale 2.5) the error stays ~5 at every distance -- a stale cache is then wrong forever, with no signal. v0.36.0 simulates Mixture-of-Experts routing -- token-choice with expert capacity (Switch/GShard style), expert-choice (each expert picks its top tokens), and aux-loss-free bias balancing (DeepSeek style) -- at equal assignment budget n*k on synthetic topic tokens (n=4,096, 16 experts, k=2, oracle quality 1.000). Under Zipf topic skew token-choice at capacity factor 1.25 drops 8.1% of tokens (quality 0.881, imbalance 1.62) and only recovers by loosening capacity (cf=2: 0.961 at imbalance 2.21; unbounded: 0.986 at 2.88); expert-choice is perfectly balanced by construction (imbalance exactly 1.00) but starves 13.3% of tokens entirely while others get up to 6 experts, landing at 0.822 -- balance and quality are different axes. Bias balancing over 20 batches reaches imbalance ~1.11 with zero drops at quality 0.928: it balances by price, pushing tokens to worse experts, so it beats capped token-choice but not free routing. At k=1 with tight capacity the ranking flips (expert-choice 0.610 vs token-choice 0.476, which drops 50.2% of tokens). A shared expert (floor 0.45) rescues dropped-token quality (0.883 -> 0.914 token-choice, 0.822 -> 0.884 expert-choice) without touching imbalance. Router noise hurts expert-choice more (sigma 0.6: 0.729 vs token-choice 0.816) because a starved token has no fallback. After a topic-distribution shift, yesterday's learned bias becomes today's prejudice (frozen bias: imbalance 3.10); adapting at lr=0.05 recovers to 1.39, lr=0.2 to 1.13 at lower quality, and lr=0.5 oscillates (1.39 -> 2.41, quality 0.833) -- the balancing controller has its own stability limit. v0.37.0 moves to the other side of MoE: experts that do not fit in fast memory live on SSD and only `capacity` of them are cached (64 experts, k=2, 20,000 steps; load 10 ms, compute 2 ms/step). Policy ranking flips with trace shape -- LFU beats LRU under independent Zipf tokens (0.692 vs 0.573 hit-rate at capacity 16) but collapses under persistent topics (0.736 vs 0.913); static pinning from a 10% profile matches the static oracle while the distribution holds (0.701) and crashes to 0.396 after a mid-trace popularity rotation, while LFU with aging recovers to 0.679, above even the static oracle. Refusing to insert on a miss beats the Belady ceiling on a loop trace (static pin 0.667 vs Belady 0.652, LRU/LFU 0.000): Belady bounds demand-insert policies only. Prefetching moves load timing, never load count (loads = baseline misses + wasted prefetches, test-checked): an oracle predictor at lookahead 5 cuts stall 2.32 -> 0.08 ms/step on the locality trace at identical loads, but online Markov/popularity predictors only reach 2.20/2.11 because LRU already captured the predictable locality and remaining misses are noise surprises; on independent Zipf the oracle/online gap is widest (1.02 vs 8.43 ms/step). Lookahead and buffer are a pair: lookahead 1 hides only one compute step (loop stall 20.00 -> 16.00), lookahead 5 hides all (0.01) only if the buffer holds the whole budget*lookahead window -- buffer 8 instead of 10 wastes 39,982 prefetches and stall returns to 20.00. Prefetching straight into the main cache poisons it (stall 2.67 -> 3.29 ms/step at budget 2, 19.32 at budget 8 with 33x the loads), while a separate buffer helps monotonically. Intermediate batching is the worst region: at capacity 16, loads/token go 0.854 (B=1) -> 1.066 (B=16, union 18.6 experts thrashes) -> 0.640 (B=64, union saturates). v0.38.0 simulates visual-token pruning vs cold-token reactivation (after HotSwap-VLM, arXiv:2612.24366): tokens carry layer-varying relevance (object-group focus drifting across layers plus a small 'answer' group suppressed early and decisive late), and static/progressive pruning is pitted against hotswap policies that keep low-scoring tokens 'cold' (KV-only, estimated score) and re-select the hot set every layer. At equal hot budget the mechanism's value scales with drift: at drift 0 hotswap matches static quality (0.357 vs 0.353 at 5% hot) at 2.4x the cost, while at drift 0.6 static collapses to 0.260 retained relevance mass and hotswap/group holds 0.532 near the 0.623 oracle. Answer-token recall is where permanent pruning fails absolutely (0.000 for static at <=10% hot at every drift, invisible in average quality), but reactivation only rescues what the cold estimator can see -- stale estimates leave answer recall at 0.000 at 1% hot (the cold trap), group-trend estimates reach 0.135, a gamma=0.8 blend toward the true previous-layer score 0.428, perfect 0.535; probing 2% of cold tokens per layer doubles answer recall (0.135 -> 0.269) for +0.013 cost, cheaper per unit than periodic dense refresh. At equal total cost everything hinges on the cold path's price: with kv_frac=1/6 (KV as 2 of 12 d-by-d matrices) the cost floor is 21.9% of dense even at zero hot budget and hotswap loses to static at 25% total cost (0.386 vs 0.639), breaking even only around kv_frac 0.02-0.05 -- so a '1% of prefill FLOPs' claim stands on the cold path being nearly free in the accounting. v0.39.0 simulates heavy-hitter streaming attention (after Tally, arXiv:2612.23871): facts evicted from a sliding window compete for M slots under weighted Misra-Gries with forward decay, overwrite-on-update and read refresh, against LRU, static top-salience (SnapKV-style) and an oracle, with recall measured under a fixed evaluation decay kept separate from the policy decay (measuring with the policy's own decay is self-deception). The 1/(M+1) retention guarantee is never violated and is nearly tight: an adversarial stream evicts a fact at 1.00-1.02x its closed-form guaranteed horizon. Static top-salience collapses under a phase shift (0.411 -> 0.271 at 64 slots) while Tally holds 0.580 -> 0.530; the best decay is the one matching the question horizon; averaging updated values leaves 15.2% stale answers where overwriting leaves 0%. v0.40.0 simulates Compute-Commit-Retrieve in hybrid recurrent+attention models (arXiv:2612.23920): a fixed-size recurrent associative state computes name->value bindings during prefill, evidence tokens commit results into a growing KV cache under the name's key, and queries retrieve from KV. Recurrent-only accuracy collapses with binding count (1.000 at 4 bindings -> 0.382 at 256, dim 32) while hybrid stays 1.000 at linearly growing KV; without commit, raw KV answers at 0.109 -- computing is not enough, the result must be written under a retrievable key. Swap interventions locate the answer: swapping the final recurrent state flips 0.000 of answers, swapping KV flips all of them, and a recurrent readout weight of 0.5/1.0 leaks 0.188/0.641 flips back in. Repairing a wrong fact by overwriting its commit costs 2 recomputed tokens instead of the whole prefix, but echo copies of the stale value under the same key defeat local repair (1 echo: 0.400 restored, 2 echoes: 0.000; overwriting every copy always works), and chained bindings keep the whole downstream stale after a local fix -- local repair is only valid for independent facts with no copies. Committing every token instead of evidence only dilutes margin (0.936 -> 0.068 at 800 mentions) and weak commits scale margin linearly. v0.41.0 simulates elastic component pruning (after BanDiT, arXiv:2612.25139): a 48-unit tanh-chain denoiser pruned by one nested ranking for every sparsity level. A first-order Jacobian proxy from a single dense pass matches or beats leave-one-out sensitivity ranking (48 passes) at 60% pruning (endpoint MSE 0.00814 vs 0.00975, top-19 overlap 17-18/19), while weight-magnitude ranking is 1.9x worse and degrades to 9.2x worse as saturation grows, because position in the chain dominates importance. A per-sparsity affine adapter (32 numbers) cuts MSE by 19-28% at high sparsity where a bias-only adapter does nothing; a gradually increasing compute budget along the trajectory beats a constant budget at equal active units, while front-loaded compute is 3x worse; greedy backward elimination nearly reaches the exhaustive oracle on a small model but costs ~136 passes per calibration context. v0.42.0 simulates rigid SE(3) positional encoding for image tokens (after RigidPE, arXiv:2612.23668): factorizing the relative-pose score q^T rho(T_i^-1 T_j) k through a homogeneous-matrix representation makes encoding O(N d) instead of O(N^2) pairwise bias and exactly invariant to the global reference frame (max score change 1.1e-14, vs 13.2 for absolute 3D sinusoidal PE), while 2D RoPE cannot tell two cameras' same-(u,v) tokens apart at all (score change exactly 0) and rotation-only encoding is blind to relative translation; the catch the simulation exposes is that the homogeneous representation is not orthogonal -- encoded norms grow linearly with distance from the origin (8.4 -> 3,234 at 1,000 m) even though scores are invariant, so float32 score error grows ~4,500x over the same shift and QK-norm breaks the invariance outright (0.30), with a length-scale parameter trading norm growth against translation sensitivity. v0.43.0 simulates robot progress ranking (after RoboPRM, arXiv:2612.23627): candidate branches from a shared history carry a true progress delta, a local alignment quality that the global progress label does not contain, and a slip penalty below an alignment threshold; a linear scorer sees noisy progress, noisy alignment and a shared scene context. Global progress regression learns an alignment weight of ~0.000 (quality is independent of the progress label) and ranks pairs at 0.626 with best-of-8 regret 0.116 and a 22.3% slip-pick rate, while local pairwise preference ranking on same-history counterfactual pairs reaches 0.848 / regret 0.020 / 0% slips, and the combined global+local objective is best at 0.889 / 0.009 -- regressing the oracle utility directly (0.836) still loses to the combined objective, because absolute utility regression wastes capacity on the shared-history offset that pairwise differences cancel. The advantage is conditional: when quality barely matters (quality_weight 0) global regression wins (0.853 vs local 0.814), at small quality weight local-only regret is 2x global's (pairwise logistic over-weights alignment, w=2.18 vs combined 0.19), and when alignment measurement noise reaches sigma=1-2 the combined scorer collapses below global (pair 0.28-0.37) through training instability at fixed learning rate while local degrades gracefully. Cross-history pairs learn a spurious scene weight (0.096 vs local -0.006) when scene context correlates with quality in training, but the damage under sign-flipped correlation is small in this linear model. Closed loop (target 1.1 in 16 steps, best-of-8 per step): global succeeds 29.7% with 3.22 slips/episode, local 99.7%, combined 100% in 9.44 steps vs oracle 8.82. v0.45.0 adds capstan friction (Euler-Eytelwein, simulating MuJoCo 4.2 spatial-tendon capstan constraints): each wrap multiplies the holdable load ratio by exp(2*pi*mu), the two-sided deadband is exp(2M) wide, partial slip rewrites only a load-side zone of depth log(load change)/2 leaving a history-dependent tension profile, static-to-kinetic mu creep gives a closed-form time-to-slip, and designing wraps at median mu holds only 50% of the time under lognormal mu uncertainty versus 1.8x more wraps for 95% reliability; v0.46.0 adds context-dependent reference false merge in agent memory (simulating arXiv:2612.25673): a phrase-keyed store merges every speaker's 'my brother' into one entity (purity 0, answer accuracy 0.375 and swap rate 0.625 at 4 speakers, decaying toward 1/n), naming entities fixes writes but not relative-phrasing reads, attribute-consistency entity resolution trades purity for fragmentation (49 keys for 16 true entities) without rescuing accuracy because the read side stays ambiguous, recency guessing without speaker metadata needs the metadata back, and only a provenance log makes a false merge exactly repairable; v0.47.0 simulates Hogwild Hartigan k-means (arXiv:2612.24756): Lloyd can sit at a partition where every point is already at its nearest center yet single-point Hartigan moves still cut SSE (hand case 5.0 -> 4.0), and from random-label init in high dimensions Hartigan reaches a different, better basin than Lloyd (d=64, k=8: NMI 0.983 vs 0.936) while polishing Lloyd's optimum with Hartigan recovers only ~0.1% SSE -- the basin is chosen by the path, not the polish. Hogwild mini-batches decide on a stale snapshot: batch 16 cuts modeled sequential rounds 2,000 -> 177 at +1.9% SSE, batch 600 oscillates in a cycle in 1/3 seeds, and a guarded variant (exact batch-delta check, split on increase) restores monotonicity and convergence with only ~2-3 rejected batches but recovers none of the quality (+2.84% SSE either way) -- monotonicity is not the same as a good basin. v0.48.0 simulates shared-key-list sparse attention for neighboring queries (after CubeSA, arXiv:2612.25814): queries on a 3D grid with a smooth topic field plus per-query noise, 520 topic-clustered keys plus needle keys only one region needs, full attention as oracle, and three cost axes counted separately (distinct KV loads, attention pairs, indexer scores). At equal k sharing always loses (cube 2x2x2 mean retained mass 0.438 vs per-query 0.607 at k=16) and coarse block selection loses on every axis (0.226 at higher loads); at equal loads per query the cube wins by affording 8x the k (mass 0.847, error 0.177 vs 0.631) -- the benefit is selecting *more* on a shared load budget, paid in attention pairs, so it evaporates if FLOPs rather than KV bandwidth is the bottleneck. Heterogeneity is the survival condition (shared mass 0.567 -> 0.171 as per-query noise grows) yet equal-loads cube still beats per-query at every noise level tested; mean aggregation dilutes needle keys (recall 0.742 at k=16) where max rescues them (0.851, and 1.000 at k=128); a rank-8 PCA indexer collapses per-query selection (mass 0.607 -> 0.311) but the cube's larger k buffers indexer error back above exact-indexer per-query; variance-adaptive cube splitting buys quality with loads along the same trade-off curve, sliding into per-query as the threshold drops. v0.58.0 simulates the price of asking again (after arXiv:2612.26901): clarifying questions accumulate user annoyance that recovers over time and makes later questions costlier, so ask/guess is an MDP with an imperfect ambiguity detector. Exact value iteration shows the static value-of-information rule is within 0.01% of optimal in 57.8% of a 192-cell parameter grid but catastrophically negative when annoyance does not recover or the detector is weak (it pins annoyance at the cap); the optimal threshold is the current cost plus a future-annoyance premium that humps with state and drops at the cap. With unknown user tolerance, a pessimistic greedy assistant locks out forever (never asks, never learns), while Thompson sampling escapes at the price of exactly one exploratory question. v0.59.0 simulates adaptive LUT knot placement with usage-weighted error (after AKQ+UWE, arXiv:2612.26217): a 1-D look-up table on a 257-point grid with a narrow high-curvature bump and concentrated query usage, compressed to k piecewise-linear knots by uniform stride (ShiftLUT-style), curvature-density sampling (w|f''|^2)^alpha, greedy insertion, and exact DP segmentation per objective (usage-weighted / plain MSE / minimax) as each objective's ceiling. At k=17 uniform stride's usage-weighted MSE is 36.6x the DP ceiling and its max error 0.582 (the bump falls between knots); density sampling at the L2-optimal exponent alpha=1/5 lands within 1.8x of the ceiling and beats greedy insertion at small k, while alpha=0.8 (density proportional to curvature itself) is worse than uniform. The three error objectives genuinely conflict: minimax DP halves max error but pays 4.7x usage-weighted MSE, and meeting a 0.01 max-error tolerance needs 218 uniform knots vs 29 minimax knots. Usage weighting buys 2.29x when queries concentrate, but the bill arrives under distribution shift -- compressing for usage at x~0.30 and querying at the bump x~0.72 makes pure UWE lose to plain-MSE knots, while a 5% uniform weight floor costs +8.5% at home and cuts shift damage by 40%. Knot index bytes eat the compression claim (17 adaptive knots match 40 uniform knots in error, but at 1-byte values storage only drops 15%, not 57.5%), a kink in the function makes the uniform/DP error ratio grow to 247x, and greedy per-axis knot allocation under a 1,024-cell 2-D budget beats equal split 3.5x by starving the gentle axis. v0.60.0 simulates Light-Cone Monte Carlo (arXiv:2612.26150): Metropolis sampling where the energy comes from an L-layer message-passing network on a fixed graph, so a local edit only touches a radius-L light cone of the cached activations and many edits can be evaluated in parallel from one snapshot. The simulation pins down where the parallelism is exact and where it silently stops being so: merging overwrite patches is exact (cache error exactly 0.0) iff every pair of edits is more than 2L hops apart -- at distance exactly 2L the error is already 0.0003-0.44 depending on L, and relaxing the spacing to gain parallelism corrupts the cache permanently (spacing 2 instead of 5 at L=2: reported mean energy -22.49 vs true -16.58, and periodic refresh only partly repairs it). Delta-merge rescues overlapping cones only for a linear network (superposition), not a nonlinear one. The second trap is the readout: with a nonlinear pooled-summary energy E(S) = -S + kappa*S^2/2, disjoint edits' energy deltas are not additive (cross term exactly kappa*d1*d2), so accepting each edit independently from the batch-start state biases the stationary distribution away from Boltzmann (total variation 0.013 at kappa=0.02 growing to 0.79 at kappa=0.3), while sequential acceptance -- updating the scalar summary in O(1) per edit, since disjoint cones' summary deltas do not change -- is exact (TV ~1e-16): parallelism lives in cone evaluation, acceptance stays a sequential scalar chain, the method's Amdahl bottleneck. Batching buys depth, not work: a sweep's total node-layer work is identical to sequential local recomputation (rejected proposals still cost a cone), depth falls at most n/(2L+1)-fold, a full sweep needs 2L+1 offset batches, and at equal processor count P the speedup over sequential local is 1.0x at P=1, 10.7x at P=32 and capped at 192x (the max batch size) no matter how many processors are added; with correct spacing the light-cone, sequential-local and full-recompute chains produce bit-identical trajectories. v0.61.0 simulates the Kalman-filter spline solver (arXiv:2612.25804): a smoothness-penalized spline written as an integrated-Wiener state-space MAP problem, solved four ways on the identical objective -- dense normal equations, diagonally equilibrated normal equations, Cholesky, and a covariance-form Kalman filter + RTS smoother -- against an exact Fraction oracle. On clustered designs the normal equations lose the solution entirely (max error 0.03-1.04 on a y~1 scale, Cholesky breaks down because the matrix loses positive-definiteness in float64, equilibration does not rescue) while the smoother stays at ~1e-11; even a uniform design at k=3 already costs the normal equations 1.7e-3. The covariance smoother has its own ceiling: a diffuse prior kappa>=1e16 breaks it (error 0.15 at 1e16, singular at 1e18), which is why the original uses modified Bryson-Frazier / exact diffuse initialization. The objective itself is so stiff on clustered designs that float64-rounded exact states evaluate to ~5.8e13 instead of ~4, so solver error against the exact solution, not objective value, is the meaningful metric. v0.62.0 simulates prior-focused masking for diffusion VLMs (after Focused Diffusion / FoDi, arXiv:2612.27166): tokens carry cross-modal importance a_i and learning scale tau_i, a mask budget buys concave gain a_i(1-exp(-m_i/tau_i)), and uniform masking is pitted against prior-proportional allocation score^gamma with cap-and-redistribute, top-k, a clip-and-lose implementation bug, type-only/noisy/shifted priors, an epsilon uniform floor, and the exact KKT water-filling oracle. Focused masking is worth 11.2x uniform at mask ratio 0.01 and 4.0x at 0.15 (10% important tokens, 99.5% of oracle) but only 1.13x at 0.8; the concentration exponent has an interior optimum (gamma=3 beats top-k when the budget is smaller than the important set), magnitude-aware scores only pay when the budget is tight (type-only prior matches gamma=1 at rho=0.15 because proportional allocation saturates big tokens), prior noise is nearly free (sigma=4 still doubles uniform) while distribution shift is not (85% swapped importance drops below uniform), and the uniform floor is pure tax until the prior is worse than uniform. Over epochs static focused masking saturates (4.0x uniform at epoch 1, 1.01x at epoch 20) while residual-adaptive re-scoring reaches the cumulative oracle; clipping mask probabilities at 1 without redistributing the overflow silently loses 76% of the budget at rho=0.3, gamma=2. v0.63.0 simulates orthogonal residual updates for looped transformers (after OLT, arXiv:2612.24410): each loop's update has its component parallel to the hidden state projected out before the residual add, compared against standard, norm-rescaled orthogonal, and parallel-only updates on exact-oracle tasks. The win is real where the parallel component is pure self-amplification: when each update proposes a new orthonormal component contaminated by beta times the current direction, projection recovers every component exactly at any beta while standard accumulation skews coefficients toward early components (7.02 down to 1.00 at beta=1, K=8, relative error 2.39), and with a fixed random block the step-direction participation ratio at 16 loops is 4.56 vs 1.60 standard. The price is geometric and unavoidable: the hidden norm can never decrease, so an ideal correction delta=alpha*(t-h) rotates exactly onto the target direction yet keeps an error floor set by the norm overshoot (0.52 at 30 degrees when the target is half the initial norm; pure rescaling makes zero progress), and rescaling the orthogonal step back to the original norm diverges in exactly that regime (norm 1 -> 9.05) while helping when the target is larger. Norm growth itself changes law: log-log slope 1.08 standard (linear), 0.50 rescaled (square root, Pythagoras), 0.17 orthogonal, because the block's proposed updates align with h ever more strongly as loops accumulate (cos(delta,h) -0.02 -> 0.95 by loop 16, retained energy sin^2 down to 0.089) -- projection discards the parallel part but does not stop the block from proposing it. On quadratic descent the projection floors the energy at conservative step sizes yet acts as a trust region at aggressive ones (kappa=1000, eta=2/(1+kappa): energy 2.85 vs 1085 standard), while the rescaled variant diverges there. v0.64.0 adds link insertions for escaping polarized groups (simulating arXiv:2612.26490): for the expected one-step random-walk escape objective on directed graphs the objective separates per source node, f_u(k) = (c+k)/(d+k) with decreasing marginals, so greedy budget allocation is exactly optimal (gap 0.0 against brute force on 80 small graphs; n=2,000, budget 250 in 17.6 ms), and the optimal sources are low-degree nodes, not hubs (degree-high heuristic 0.0187 vs greedy 0.0583 at budget 20 with no pre-existing cross edges, where degree-low is exactly optimal). Undirected insertions couple both endpoints and break exactness, but only just (a concrete counterexample loses 0.0021; 0 of 160 random SBM cases are suboptimal). The one-step objective is blind to upstream structure: on a constructed graph its optimal single edge leaves all 12 source nodes with infinite hitting time while the hitting-optimal bridge from the hub makes all of them finite (mean 32.9), and on random small graphs the one-step optimum is hitting-suboptimal in 19/30 cases. Personalized PageRank interpolates: greedy is near-oracle, but as the restart alpha shrinks the PPR-optimal edges pull away from the one-step-optimal ones (mass 0.698 vs 0.473 at alpha=0.05). v0.65.0 adds conformal prediction under calibration-data leakage (arXiv:2612.27189): a synthetic 4-class classifier whose calibration examples are memorized (logit boost on the true label) reproduces the paper's scale — nominal 90% coverage falls to 57.3% with full leakage at two epochs, set size 2.19 -> 0.89, 14.5% empty sets; half leakage saturates at an analytic floor ((1-alpha)-f)/(1-f) = 0.80 no matter how strong memorization gets, a power-law score model gives closed-form two-regime coverage (unsaturated vs saturated) matching simulation to 0.004, larger calibration sets only shrink the confidence interval around the wrong coverage (0.602 -> 0.575 mean, sd 0.056 -> 0.009 as n grows 100 -> 10,000), membership filtering by p_true nearly matches the oracle filter at the right drop rate but overcovers when overdone, fresh-data dilution needs 9x fresh examples to approach nominal, genuine improvement on both sides preserves coverage exactly while one-sided memorization breaks it, and Mondrian calibration hides a leaked class (marginal 0.843, leaked class 0.606). v0.66.0 simulates the delay cliff in continuous control (after Surviving the Delay Cliff, arXiv:2612.25689): an LQR policy for an unstable linearized pendulum (cost 2.092 undelayed) degrades gently for 1-3 steps of observation delay (2.18/2.71/7.37) then falls off a cliff at delay 4 (cost 5,900, failure from delay 5); a re-anchored Smith predictor that rolls the delayed state forward through the queued actions exactly recovers the undelayed oracle at every delay under a perfect model, and survives 0.5-1.5x model mismatch, while the classic open-loop Smith form is internally unstable on an unstable plant -- its model state diverges and any mismatch or process disturbance kills it (100% failure at 5% mismatch), even though its filtered innovation is the best pure-noise remedy (cost 3.59 vs 96.1 raw at sigma=0.1); action smoothing (lambda=2) and observation EMA (beta=0.4) each cut noisy cost ~2.7x but excess smoothing (lambda=10) or excess filtering (beta=0.2, extra phase lag) is catastrophic, gain detuning rescues the naive policy up to delay 6 with best gain shrinking 1.00 -> 0.50, and the scalar analytic window (integrator k_max = 2 sin(pi/(4d+2)), unstable plant needs k > a-1) closes entirely at finite delay. v0.67.0 simulates weight-space sampling (after arXiv:2612.27227): perturbing a toy autoregressive LM's weights with per-tensor RMS-relative Gaussian noise and decoding greedily reproduces a temperature distribution at each single position (best-fit JSD 0.0000-0.0094 nats, equivalent temperature roughly 2*sigma), and norm-gain-only noise (2.6% of toy parameters) recovers over half the entropy -- but the joint distribution over sequences matches no temperature at all (joint JSD 0.365 of a 0.693 ceiling while the marginal JSD is 0.0012; only 177 of 1,296 sequences have positive probability), because a fixed perturbed model samples coherent modes, not sequences: the exact greedy sequence survives 19.5% of weight samples vs 0.39% under matched-temperature token sampling (pass@16 0.969 vs 0.061), incoherent sequences are unreachable, resampling noise per token collapses back to token sampling, and the Gaussian flip tail Phi(-gap/(s*sqrt(2))) is super-exponential where softmax is exponential (4,500x apart at gap 3). v0.68.0 simulates three-level quantum resource estimation (after PennyLane 2.0's estimate/analyze/track): an operator decomposition graph where estimate is a memoized DP over decomposition rules (26 ops visited at depth 25) while analyze expands the shared DAG fully (67,108,863 nodes), gate counts are a Pareto vector (32 frontier points on the toy workload) and a non-convex frontier point (T=40, CNOT=70) is optimal for no scalarization weight yet uniquely feasible under hard caps, ignoring the clean-ancilla budget makes estimate optimistic by up to 2.3x in cost as the budget tightens 7 -> 0, parallel subcircuits sum ancilla where a sequential assumption takes the max (28 vs 7), nominal estimate of a repeat-until-success loop plus a rare expensive branch sits at the 77th percentile of tracked cost (p95 is 5.8x the estimate, worst case unbounded), adjacent-gate cancellation makes raw counting overcount up to 100% on structured gate streams, and splitting a rotation-synthesis error budget across n rotations costs ~3n log2(n) more T gates than the naive per-rotation estimate (40% short at n=10,000). v0.69.0 compares six ways to answer 2D rectangle-sum queries with point updates (brute force, prefix sums, 2D Fenwick, sqrt decomposition, sparse quadtree, coordinate-compressed BIT, plus CDQ offline divide and conquer): prefix sums answer in 4 cell touches but one average update touches W*H/4 cells, erasing the query advantage of ~2,048 queries on a 512x512 grid, and prefix still loses to Fenwick at 99% queries; the sqrt block minimizing touched cells (b=4) is not the block minimizing wall time (b=16) because per-block Python overhead is uncounted; a quadtree needs 2,005 nodes for 5,000 clustered points vs 73,001 for uniform points, and a thin 1024x64 strip visits 245 nodes vs 37 for an equal-area square; compressed BIT stores 7.17 entries per point on a 10^9 x 10^9 domain but rejects undeclared points; CDQ offline is ~3x slower than online Fenwick when the grid fits in memory, and only wins where dense structures cannot be built at all.

## v0.1.0 — Tìm chuỗi (string matching)

Mọi hàm trả về vị trí bắt đầu của **mọi** lần xuất hiện, kể cả chồng lấn. Pattern rỗng → `ValueError`. Hỗ trợ cả `str` (Unicode) và `bytes`.

| Thuật toán | Độ phức tạp | Khi nào dùng |
|---|---|---|
| `naive_search` | O(n·m) | Oracle kiểm chứng; text/pattern rất ngắn |
| `kmp_search` | O(n+m) | Pattern tự lặp nhiều; cần bảo đảm tuyến tính |
| `horspool_search` | ~O(n/m) trung bình, O(n·m) xấu nhất | Văn bản tự nhiên, bảng chữ cái lớn |
| `rabin_karp_search` | O(n+m) trung bình | Lọc bằng rolling hash; nền cho tìm nhiều pattern cùng độ dài |
| `AhoCorasick` | O(n + Σ\|pattern\| + kết quả) | **Nhiều pattern** trong một lượt quét: lọc từ khóa, quét log, motif DNA |

``python
from algo_playground import kmp_search, AhoCorasick

kmp_search("ababab", "abab")            # [0, 2]  (chồng lấn)
ac = AhoCorasick(["he", "she", "hers"])
ac.search("ushers")                     # [(1, 1), (2, 0), (2, 3)]
``

## Benchmark (tái lập: `python benchmarks/bench_string_search.py`)

Trung vị 5 lần chạy, dữ liệu seed cố định, text 200.000 ký tự (đối kháng: 100.000). Số tuyệt đối tùy máy — đọc tỉ lệ.

| Kịch bản | naive | KMP | Horspool | Rabin–Karp |
|---|---:|---:|---:|---:|
| Văn bản ngẫu nhiên, pattern hiếm | 43,9 ms | 37,6 ms | **10,1 ms** | 190,6 ms |
| DNA ngẫu nhiên (bảng chữ cái 4) | 47,2 ms | **31,2 ms** | 38,0 ms | 174,7 ms |
| Đối kháng `a…ab` (pattern 100 ký tự) | 842,0 ms | **24,3 ms** | 28,5 ms | 81,2 ms |

Nhiều pattern: **Aho–Corasick 59 ms** so với chạy KMP cho từng pattern trong 200 pattern: **4.955 ms** → nhanh hơn **~84×**.

Đọc số liệu cho đúng:

- **Horspool thắng trên văn bản tự nhiên** nhờ nhảy qua nhiều ký tự; bảng chữ cái càng nhỏ (DNA) lợi thế càng teo.
- **Naive sụp ở ca đối kháng** (chậm hơn KMP ~35×) — đây là lý do KMP tồn tại: bảo đảm, không phải tốc độ trung bình.
- **Rabin–Karp chậm nhất ở đây** vì vòng lặp hash thuần Python; giá trị của nó nằm ở mở rộng đa-pattern/2D, không phải đua tốc độ đơn pattern trong Python.
- Horspool ở ca đối kháng không sụp như lý thuyết vì phép so sánh cửa sổ dùng slice (chạy ở C) — nhắc rằng hằng số cài đặt đôi khi quan trọng ngang độ phức tạp.


## v0.2.0 — Cache replacement + cache phân tầng

Mọi chính sách dùng chung giao diện `access(key) -> bool` nên cùng một trace chạy qua tất cả để so hit-rate công bằng. **Belady** (biết trước tương lai, đẩy key dùng lại xa nhất) là trần tối ưu — mốc đo "còn cách tối ưu bao xa". **SIEVE** (NSDI'24) chèn phần tử mới ở đầu, hit chỉ bật bit `visited`, kim quét từ đuôi xóa bit và đẩy phần tử chưa từng được hit lại. **TieredCache** hai tầng loại trừ nhau (L1 nhỏ/nhanh, L2 lớn/chậm; hit L2 thăng lên L1, bị đẩy khỏi L1 giáng xuống L2) mô phỏng nạp weight SSD→RAM→VRAM theo chi phí từng tầng.

``python
from algo_playground import SieveCache, TieredCache, simulate

cache = SieveCache(capacity=128)
simulate(cache, trace)          # -> hit-rate
tiered = TieredCache(32, 512, cost_l1=1, cost_l2=10, cost_miss=100)
tiered.access(key)              # 'l1' | 'l2' | 'miss'
``

### Benchmark (tái lập: `python benchmarks/bench_cache.py`)

100.000 truy cập/kịch bản, dung lượng 128, seed cố định. Hit-rate:

| Kịch bản | FIFO | LRU | LFU | CLOCK | SIEVE | Belady (trần) |
|---|---:|---:|---:|---:|---:|---:|
| Zipf α=1.0, 5.000 key | 41,17% | 46,26% | 55,94% | 44,98% | **57,17%** | 65,01% |
| Hotset 64 + scan dùng-một-lần 20% | 65,74% | 78,24% | **79,73%** | 75,42% | **79,73%** | 79,73% |
| Loop working-set 160 > dung lượng 128 | 0% | 0% | 0% | 0% | 0% | 79,76% |
| Hotset 100 dịch chuyển giữa chừng | **99,80%** | **99,80%** | 63,78% | **99,80%** | 99,43% | 99,80% |

Đọc số liệu cho đúng:

- **SIEVE thắng cả LFU trên Zipf** (57,17% vs 55,94%) dù cơ chế đơn giản hơn nhiều, và **chạm trần Belady** ở kịch bản scan — phần tử dùng-một-lần bị đẩy trước khi kịp phá hotset.
- **LFU sụp khi hotset dịch chuyển** (63,78%): tần suất quá khứ không giảm nên key hot cũ "bám" cache, key hot mới bị đẩy lẫn nhau. Đây là lý do LFU thật luôn kèm aging/decay.
- **Loop là điểm mù của mọi chính sách trực tuyến ở đây**: working-set chỉ lớn hơn cache 25% mà hit-rate = 0, trong khi Belady đạt 79,76%. Muốn qua được loop cần admission policy / nhận diện vòng lặp (hướng LIRS, ARC) — để dành cho bản sau, ghi rõ thay vì giấu.
- **Phân tầng theo chi phí** (trace Zipf, hit nhanh = 1, miss = 100): LRU một tầng dung lượng 128 tốn **54,20**/truy cập; hai tầng L1=32 (chi phí 1) + L2=512 (chi phí 10) tốn **38,15** (−30%). Lưu ý tổng dung lượng hai tầng lớn hơn — điểm của mô hình là tầng chậm-rẻ chứa được nhiều hơn tầng nhanh-đắt, đúng bài toán VRAM/RAM/SSD.

## v0.3.0 — W-TinyLFU: admission policy chống loop

Vấn đề của v0.2.0: khi working-set lặp vòng lớn hơn cache một chút, **mọi** chính sách trực tuyến đều đạt 0% — key vừa bị đẩy ra là key sắp dùng lại. Thuốc không nằm ở thứ tự đẩy ra mà ở **quyết định cho ai vào**: W-TinyLFU (Einziger et al. 2017, nền của Caffeine) giữ một *window* LRU nhỏ (~1%) hấp thụ burst, phần chính chia *probation* (~20%) / *protected* (~80%). Key rời window muốn vào main phải **đấu tần suất** với nạn nhân ở đuôi probation, tần suất ước lượng bằng **Count-Min Sketch** (bộ đếm 4-bit bão hòa, chia đôi định kỳ để aging). Thua đấu → loại thẳng, không phá cache.

``python
from algo_playground import WindowTinyLFUCache, simulate

cache = WindowTinyLFUCache(capacity=128)
simulate(cache, trace)          # cache.rejections = số ứng viên bị từ chối
``

Cùng benchmark v0.2.0 (100.000 truy cập, dung lượng 128):

| Kịch bản | SIEVE (tốt nhất v0.2) | W-TinyLFU | Belady (trần) |
|---|---:|---:|---:|
| Zipf α=1.0, 5.000 key | **57,17%** | 56,68% | 65,01% |
| Hotset 64 + scan dùng-một-lần 20% | **79,73%** | **79,73%** | 79,73% |
| Loop working-set 160 > dung lượng 128 | 0% | **79,25%** | 79,76% |
| Hotset 100 dịch chuyển giữa chừng | 99,43% | 99,35% | 99,80% |

Đọc số liệu cho đúng:

- **Loop từ 0% lên 79,25%, sát trần Belady 79,76%**: mọi key trong vòng có tần suất ngang nhau nên ứng viên mới không thắng được key đang giữ chỗ (20.624 lần từ chối admission) — cache đứng yên giữ ~128/160 key thay vì quay vòng vô ích. Đây là sức mạnh của việc *từ chối nạp*, thứ LRU/FIFO/SIEVE không có.
- **Scan chạm trần** như SIEVE/LFU: key dùng-một-lần thua đấu tần suất nên không quét sạch hotset.
- **Hotset dịch chuyển không sụp như LFU** (99,35% vs 63,78%): aging chia đôi bộ đếm sketch khiến tần suất hot cũ phai dần, key hot mới thắng đấu sau một thời gian ngắn.
- **Zipf thua SIEVE một chút** (56,68% vs 57,17%): window 1% + admission bảo thủ không tối ưu cho phân phối lệch mượt; Caffeine thật dùng hill-climbing tự chỉnh tỉ lệ window — để dành nghiên cứu sau, ghi rõ thay vì giấu.

## v0.4.0 — Cấu trúc xác suất: Bloom filter, HyperLogLog, Count Sketch

Ba câu hỏi, bộ nhớ cố định, sai số có kiểm soát — hàm băm ổn định (blake2b) nên mọi số liệu tái lập được. **Bloom filter**: "đã thấy key này chưa?" — không bao giờ âm tính giả, dương tính giả theo tỉ lệ chọn trước, kích thước suy từ công thức tối ưu. **HyperLogLog**: "bao nhiêu key phân biệt?" — sai số ~1,04/√m, có hiệu chỉnh linear counting cho vùng nhỏ, gộp được (merge = hợp). **Count Sketch**: "key này xuất hiện mấy lần?" — ước lượng không thiên lệch bằng trung vị các hàng có dấu, khác Count-Min Sketch (v0.3.0) vốn chỉ ước lượng cao hơn thật.

``python
from algo_playground import BloomFilter, HyperLogLog, CountSketch

bf = BloomFilter(capacity=100_000, false_positive_rate=0.01)
bf.add("key"); "key" in bf          # True, không bao giờ âm tính giả
hll = HyperLogLog(precision=14)     # 16 KiB cố định, sai số ~0,81%
hll.update(stream); hll.estimate()
cs = CountSketch(width=4096, depth=5)
cs.add(key); cs.estimate(key)
``

### Benchmark (tái lập: `python benchmarks/bench_probabilistic.py`)

Bloom filter, 100.000 key, dò 100.000 key lạ:

| bit/key | k | FPR đo thật | FPR lý thuyết | Bộ nhớ |
|---:|---:|---:|---:|---:|
| 4 | 3 | 14,54% | 14,66% | 49 KiB |
| 8 | 6 | 2,10% | 2,16% | 98 KiB |
| 10 | 7 | 0,88% | 0,82% | 122 KiB |
| 16 | 11 | 0,042% | 0,046% | 195 KiB |
| 24 | 17 | 0,001% | 0,001% | 293 KiB |

Để so sánh: `set` Python chứa 100.000 int tốn ~4.096 KiB (chưa kể object int) — Bloom 10 bit/key nhỏ hơn ~34×. Tốc độ Python thuần: add ~448 ms/100k, dò ~331 ms/100k (k=7).

HyperLogLog, n=100.000: p=8 (0,25 KiB) sai +6,17%; p=12 (4 KiB) +1,80%; **p=14 (16 KiB) +0,29%** (1σ lý thuyết 0,81%); p=16 (64 KiB) +0,03%. Theo n với p=14: n=10 → 10,0; n=1.000 → +0,42%; n=1.000.000 → −1,02% — cùng 16 KiB cho mọi n, và linear counting giữ vùng nhỏ chính xác (thiếu nó, n=10 sẽ ước lượng ra hàng nghìn).

Count Sketch, stream Zipf 200.000 lượt / 5.000 key, depth=5:

| width | Bộ nhớ (int64) | MAE toàn bộ | Heavy-hitter (top 20) sai | Key hiếm (≤5 lần) MAE |
|---:|---:|---:|---:|---:|
| 256 | 10 KiB | 103,83 | 4,72% | 91,47 |
| 1.024 | 40 KiB | 23,12 | 0,77% | 22,78 |
| 4.096 | 160 KiB | 4,13 | 0,26% | 4,13 |
| 16.384 | 640 KiB | 0,23 | 0,03% | 0,29 |

Đọc số liệu cho đúng:

- **FPR Bloom bám lý thuyết sát** ở mọi mức bit/key — công thức chọn kích thước đáng tin, nhưng chỉ khi không vượt capacity: nạp 10× capacity thì FPR vọt trên 50% (có test), filter không tự cảnh báo nên phải tự đếm hoặc dùng `estimated_fpr()`.
- **HLL đánh đổi bộ nhớ–sai số rất rẻ**: 16 KiB đếm được cả triệu key trong ~1%; nhưng sai số là ngẫu nhiên theo dữ liệu (n=100.000 ở p=12 sai +1,80%, hơn 1σ) — đừng dùng khi cần con số chính xác tuyệt đối.
- **Count Sketch giỏi heavy-hitter, tệ key hiếm**: width=4.096 thì top-20 chỉ sai 0,26% nhưng key xuất hiện ≤5 lần có MAE 4,13 — nhiễu va chạm nuốt tín hiệu nhỏ. Muốn đếm key hiếm cần width lớn hơn nhiều hoặc cấu trúc khác.
- **Không thiên lệch ≠ chính xác hơn**: cùng 5.120 bộ đếm trên stream nhỏ, Count-Min MAE 1,68 nhưng thiên lệch +1,68 (luôn ước lượng cao hơn thật, sai số nhỏ nhất = 0); Count Sketch MAE 2,56 nhưng thiên lệch chỉ +0,06. Chọn theo nhu cầu: chặn trên an toàn (admission policy) → Count-Min; ước lượng trung thực để cộng/trung bình → Count Sketch.

## v0.5.0 — Đường ngắn nhất: Dijkstra, A*, hai chiều, 0-1 BFS, Bellman–Ford

Năm thuật toán cho năm tình huống, cùng định dạng đồ thị `node -> [(neighbor, weight)]`, mỗi hàm đếm **số đỉnh đã mở** để benchmark đo phần việc thật chứ không chỉ thời gian. **Dijkstra** (binary heap, lazy deletion, dừng sớm khi có target) là mốc chuẩn. **A\*** thêm heuristic admissible dẫn đường, phá hòa `f` bằng `g` lớn hơn (đỉnh sâu hơn). **Dijkstra hai chiều** chạy frontier xuôi + frontier ngược trên đồ thị đảo cạnh, dừng theo điều kiện `top_f + top_b >= mu` (dừng ở lần chạm nhau đầu tiên là sai — có test phản ví dụ). **0-1 BFS** dùng deque thay heap khi trọng số chỉ 0/1. **Bellman–Ford** nhận trọng số âm, ném `NegativeCycleError` khi chu trình âm tới được từ nguồn (chu trình âm không tới được thì bỏ qua).

``python
from algo_playground import dijkstra, a_star, bidirectional_dijkstra, zero_one_bfs, bellman_ford

dist, prev, expanded = dijkstra(graph, source, target=goal)
path, cost, expanded = a_star(graph, source, goal, heuristic)  # heuristic(node) -> ước lượng còn lại
path, cost, expanded = bidirectional_dijkstra(graph, source, goal)
``

### Benchmark (tái lập: `python benchmarks/bench_graph.py`)

Trung vị 3–5 lần chạy, seed cố định. Số tuyệt đối tùy máy — đọc tỉ lệ và số đỉnh mở.

| Kịch bản | Dijkstra dừng sớm | A* Manhattan | Hai chiều |
|---|---:|---:|---:|
| Lưới mở 200×200, góc → góc (chi phí 398) | mở 40.000, ~175 ms | **mở 399, ~10 ms** | mở 39.800, ~291 ms |
| Lưới 200×200, tường chắn khe xa (chi phí 579) | mở 39.810, ~148 ms | **mở 19.291, ~63 ms** | mở 39.710, ~309 ms |
| Đồ thị thưa ngẫu nhiên n=20.000, ~160k cạnh | mở 8.427, ~151 ms | — | **mở 234**, ~182 ms |

Đọc số liệu cho đúng:

- **Heuristic tốt là phép màu**: lưới mở A* mở 399 đỉnh so với 40.000 của Dijkstra (~100× ít việc, ~18× nhanh hơn) — gần như đi thẳng tới đích. Phá hòa `f` bằng `g` lớn đóng vai trò lớn ở đây; phá hòa FIFO sẽ mở tràn mọi đỉnh cùng `f` tối ưu.
- **Heuristic bị đánh lừa thì A* vẫn không thua Dijkstra**: tường chắn buộc đi vòng xa, Manhattan vẫn kéo frontier vào ngõ cụt, nhưng số đỉnh mở vẫn chỉ ~một nửa Dijkstra. Heuristic admissible không bao giờ làm A* mở nhiều hơn Dijkstra về lý thuyết — chỉ làm lợi thế teo lại.
- **Hai chiều thắng số đỉnh mở, thua thời gian ở Python**: trên đồ thị thưa nó mở ít hơn ~36× (234 vs 8.427) nhưng vẫn chậm hơn (~182 vs ~151 ms) vì phải dựng đồ thị đảo cạnh O(E) cho mỗi truy vấn và hằng số hai heap. Trên lưới góc→góc, hai frontier phủ gần như toàn bộ lưới nên không lợi gì mà còn chậm ~1,7×. Bài học: hai chiều chỉ đáng khi truy vấn lặp lại trên cùng đồ thị (dựng đảo cạnh một lần) hoặc đồ thị rất lớn — số đỉnh mở đẹp không tự động thành thời gian đẹp.
- **0-1 BFS chỉ nhanh hơn Dijkstra ~1,2×** trên lưới 300×300 trọng số 0/1 (~407 vs ~484 ms) dù độ phức tạp O(V+E) so với O((V+E) log V): hằng số Python (deque, vòng lặp) ăn gần hết lợi thế log. Vẫn đáng dùng khi trọng số thật sự 0/1 vì đơn giản và không bao giờ thua.
- **Bellman–Ford đắt**: n=400 mật độ 5% tốn ~20 ms so với ~3 ms của Dijkstra (~7×), kể cả khi đã hội tụ sớm. Chỉ trả giá đó khi có trọng số âm thật.


## v0.6.0 — Sắp xếp: introsort, radix sort, timsort thu nhỏ

Ba triết lý cho cùng một bài toán, mọi hàm nhận `stats=SortStats()` để đếm số lần so sánh/di chuyển thật. **Introsort**: quicksort phân hoạch 3 chiều Bentley–McIlroy (phần tử bằng pivot dồn về hai đầu rồi hoán vào giữa), pivot median-of-3, đoạn ≤16 dùng insertion sort, độ sâu vượt `2·floor(log2 n)` thì heapsort cứu hộ — bảo đảm O(n log n) kể cả ca đối kháng. Không ổn định. **Radix sort**: LSD theo cụm 11 bit, mỗi lượt counting sort ổn định, khóa dịch bởi `-min` nên nhận cả số âm/số rất lớn; số lượt suy từ khoảng giá trị, không so sánh phần tử nào. **Timsort thu nhỏ**: phát hiện run tự nhiên tăng/giảm, kéo run ngắn lên minrun (32–64) bằng insertion sort ổn định, gộp theo bất biến ngăn xếp TimSort; ổn định, nhưng bỏ galloping của bản gốc.

``python
from algo_playground import SortStats, introsort, radix_sort_int, timsort_lite

stats = SortStats()
introsort(data, stats=stats)        # stats.comparisons, stats.heapsort_fallbacks
radix_sort_int(data)                # khóa int, âm/lớn đều được, ổn định
timsort_lite(data, key=len)         # ổn định, khai thác trật tự sẵn có
``

### Benchmark (tái lập: `python benchmarks/bench_sorting.py`)

n = 50.000, trung vị 5 lần, seed cố định. `sorted()` là Timsort C của CPython — mốc tham chiếu, không phải đối thủ công bằng.

| Phân phối | introsort | radix | timsort-lite | sorted() C |
|---|---:|---:|---:|---:|
| Ngẫu nhiên 32-bit | 213 ms / 889k cmp | **148 ms / 0 cmp** | 356 ms / 1.143k cmp | 17,0 ms |
| Đã sắp xếp | 101 ms / 654k cmp | 83 ms | **20 ms / 50k cmp** | 0,3 ms |
| Đảo ngược | 99 ms / 654k cmp | 86 ms | **27 ms / 50k cmp** | 0,4 ms |
| Gần sắp xếp (1% hoán đổi) | 91 ms / 656k cmp | **86 ms** | 151 ms / 551k cmp | 1,4 ms |
| Ít giá trị phân biệt (5) | **51 ms / 130k cmp** | 58 ms | 256 ms / 979k cmp | 4,6 ms |
| Toàn bằng nhau | 28 ms / 50k cmp | 29 ms | **19 ms / 50k cmp** | 0,3 ms |
| Organ pipe | 325 ms / 2.140k cmp | 84 ms | **38 ms / 100k cmp** | 0,7 ms |
| Sawtooth (chu kỳ 97) | 71 ms / 338k cmp | **61 ms** | 155 ms / 545k cmp | 1,9 ms |

Radix theo khoảng giá trị (n = 50.000): 0..255 → 1 lượt, 54 ms; 0..2¹⁶ → 2 lượt, 105 ms; 0..2³² → 3 lượt, 137 ms; 0..2⁶⁴ → 6 lượt, 271 ms.

Đọc số liệu cho đúng:

- **Không thuật toán nào thắng mọi phân phối.** Radix thắng dữ liệu ngẫu nhiên/không cấu trúc vì chi phí chỉ phụ thuộc khoảng giá trị (3 lượt cho 32-bit) chứ không phụ thuộc trật tự; nhưng khoảng 64-bit (6 lượt, 271 ms) thì thua cả introsort. Timsort-lite thắng dữ liệu có cấu trúc; introsort thắng khi ít giá trị phân biệt nhờ phân hoạch 3 chiều loại cả cụm bằng nhau trong một lượt (130k so sánh).
- **Cách phân hoạch quan trọng hơn vẻ ngoài**: bản đầu dùng phân hoạch Dutch national flag, trên dữ liệu đã sắp xếp nó tự xáo trộn đến mức pivot median-of-3 chia lệch liên tục — 567 ms, 2,67 triệu so sánh, 14 lần heapsort cứu hộ. Đổi sang Bentley–McIlroy (quét hai đầu, ít phá trật tự): 101 ms, 654k so sánh, 0 lần cứu hộ. Cùng độ phức tạp lý thuyết, khác nhau 5,6×.
- **Organ pipe là ca đối kháng của median-of-3**: pivot luôn gần giá trị nhỏ nhất nên introsort phải cứu hộ heapsort 169 lần (325 ms) — đúng vai trò của introsort là *không sụp* O(n²), không phải nhanh. Cùng dữ liệu đó timsort-lite chỉ thấy 2 run nên xong trong 38 ms/100k so sánh. Bài học: thuật toán khai thác cấu trúc thắng thuật toán chống đối kháng khi cấu trúc có thật.
- **Timsort-lite thua trên dữ liệu ngẫu nhiên** (356 ms, nhiều so sánh nhất): run tự nhiên ngắn, phải insertion-sort kéo lên minrun rồi gộp nhiều tầng — trả giá cho tính ổn định và khả năng thích ứng mà dữ liệu ngẫu nhiên không dùng tới. Và **sorted() C nhanh hơn mọi bản Python thuần 10–70×**: trong Python thật, đừng tự viết sắp xếp để đua tốc độ; viết để hiểu, hoặc khi khóa/cấu trúc đặc biệt (radix cho số nguyên khoảng hẹp là ngoại lệ đáng cân nhắc ở ngôn ngữ biên dịch).


## v0.7.0 — W-TinyLFU tự chỉnh window (hill-climbing kiểu Caffeine)

v0.3.0 để lại một điểm yếu ghi rõ: window cố định 1%. Quét tỉ lệ cố định 1%–90% cho thấy **không có con số đúng cho mọi trace**: Zipf/loop/scan tối ưu ở 1%, nhưng trace *burst* (đợt 40 key mới lặp dồn dập trên nền Zipf — key sống ngắn, tần suất tích lũy không kịp thắng admission, nhưng lặp đủ dày để window lớn giữ được) tối ưu ở ~70% (38,94% → 67,71%). `AdaptiveWindowTinyLFUCache` tự chỉnh kích thước window mỗi `sample_size` truy cập (mặc định 10× dung lượng):

- **Tín hiệu chính — mật độ hit mỗi slot**: hit của window/kích thước window so với hit của main/kích thước main. Đo thật, tỉ lệ này là 0–0,3 ở Zipf/scan/loop và 1,2–3,7 ở burst/hotset-dịch-chuyển. Slot window năng suất hơn → mở rộng; kém hơn một nửa → thu hẹp; vùng chết [0,5, 1] giữ nguyên tránh dao động.
- **Tín hiệu dự phòng — ghost-list regret**: key bị từ chối admission / bị đẩy khỏi main vào ghost list kèm mốc truy cập cuối; quay lại nhanh (trong vòng `capacity` truy cập, trọng số giảm tuyến tính) là "hối tiếc". Hối tiếc vượt 1% mẫu thì phá vùng chết. Đo thật hối tiếc đẩy-ra gần như luôn ~0, nên mật độ hit mới là tín hiệu thu hẹp chính.
- **Hill-climbing trên bước nhảy**: đi tiếp cùng hướng bước nhân đôi (trần 1/8 dung lượng), đảo hướng bước chia đôi; chạm biên thì bước reset để pha workload sau không nhảy vọt. Window chặn trong [1, 90% dung lượng]; thu hẹp thì key window đi qua admission như thường, mở rộng thì main đẩy LRU probation trước, protected sau.

``python
from algo_playground import AdaptiveWindowTinyLFUCache, simulate

cache = AdaptiveWindowTinyLFUCache(capacity=128)
simulate(cache, trace)
cache.window_history   # [(0, 1), (1280, 5), ..., (10240, 109)] quá trình thích ứng
``

### Benchmark (tái lập: `python benchmarks/bench_adaptive.py`)

100.000 truy cập/kịch bản, dung lượng 128, seed cố định. "Cố định tốt nhất" là tỉ lệ tốt nhất khi quét 1%–90% *biết trước trace* — mốc thực tế không đạt được.

| Kịch bản | Cố định 1% | Cố định tốt nhất | Adaptive | Window cuối |
|---|---:|---:|---:|---:|
| Zipf α=1.0 | 56,68% | 56,68% (@1%) | 56,59% | 1% |
| Hotset 64 + scan 20% | 79,73% | 79,73% (@5%) | **79,73%** | 1% |
| Loop working-set 160 | 79,25% | 79,25% (@1%) | **79,25%** | 1% |
| Hotset dịch chuyển | 99,35% | 99,80% (@90%) | 99,35% | 1% |
| Burst key mới + nền Zipf | 38,94% | 67,71% (@70%) | **65,81%** | 85% |
| Đổi pha loop → burst | 58,75% | 58,75% (@1%) | **71,27%** | 87% |
| Đổi pha burst → loop | 45,86% | 53,33% (@30%) | **68,03%** | 1% |

Đọc số liệu cho đúng:

- **Đổi pha là nơi adaptive thắng mọi tỉ lệ cố định**, kể cả tỉ lệ tốt nhất biết-trước: burst→loop đạt 68,03% so với 53,33% của cố định tốt nhất, vì nó mở window ở pha burst rồi thu hẹp về 1% ở pha loop (lịch sử: 1 → … → 109 → … → 1). Đây là giá trị thật của tự chỉnh: workload thật đổi pha liên tục.
- **Không phá trace cũ**: Zipf/scan/loop giữ window 1% và chạm mức cố định tối ưu (Zipf mất 0,09 điểm vì dao động nhỏ 1↔3 slot khi mật độ mẫu nhiễu — chi phí thật của việc luôn lắng nghe tín hiệu).
- **Hai bản tín hiệu đầu tiên đều sụp và bị loại bằng số liệu**: đếm hối tiếc thô khiến loop mở window tới 90% (hit 79,25% → 11,15%) vì key loop bị từ chối *luôn* quay lại; thêm trọng số theo khoảng cách vẫn sụp vì mốc tính từ lúc bị từ chối — key loop nằm trong window suốt hàng trăm lượt hit của main nên khoảng cách đo được ngắn giả tạo. Phải tính từ lần truy cập cuối của key, và cuối cùng mật độ hit mỗi slot mới là tín hiệu tách bạch nhất.
- **Hotset dịch chuyển không mở window** dù tỉ lệ cố định 90% tốt hơn 0,45 điểm: mật độ hit đo theo mẫu dao động quanh ngưỡng nên bộ điều khiển ở lại vùng chết. Chấp nhận được — phần thưởng nhỏ, rủi ro dao động lớn — nhưng ghi rõ thay vì giấu.

## v0.8.0 — ARC: ghost list tổ tiên, không admission policy

`ARCCache` cài đúng thuật toán gốc của Megiddo & Modha (FAST 2003) — nguồn gốc ý tưởng ghost list mà v0.7.0 mượn. Hai danh sách LRU thật: **T1** cho key mới thấy một lần (recency), **T2** cho key đã thấy từ hai lần (frequency); hai **ghost list B1/B2** chỉ giữ key vừa bị đẩy khỏi T1/T2. Tham số `p` (kích thước mục tiêu của T1) tự dịch theo hối tiếc: key B1 quay lại → tăng `p` thêm `max(1, |B2|/|B1|)`, key B2 quay lại → giảm đối xứng. Điểm khác triết lý với W-TinyLFU: **không có admission policy** — mọi key miss đều vào T1 chiếm chỗ thật, kể cả key scan dùng-một-lần.

```python
from algo_playground import ARCCache, simulate

cache = ARCCache(capacity=128)
simulate(cache, trace)
cache.p, cache.t1_size, cache.t2_size        # trạng thái thích ứng
cache.ghost_hits_b1, cache.ghost_hits_b2     # bằng chứng hối tiếc hai phía
```

### Benchmark (tái lập: `python benchmarks/bench_arc.py`)

100.000 truy cập/kịch bản, dung lượng 128, cùng trace/seed với `bench_cache.py` và `bench_adaptive.py`.

| Kịch bản | LRU | SIEVE | ARC | W-TinyLFU 1% | Adaptive v0.7 | Belady |
|---|---:|---:|---:|---:|---:|---:|
| Zipf α=1.0 | 46,26% | **57,17%** | 55,59% | 56,68% | 56,59% | 65,01% |
| Hotset 64 + scan 20% | 78,24% | **79,73%** | **79,73%** | **79,73%** | **79,73%** | 79,73% |
| Loop working-set 160 | 0,00% | 0,00% | **0,00%** | 79,25% | **79,25%** | 79,76% |
| Hotset dịch chuyển | **99,80%** | 99,43% | 99,76% | 99,35% | 99,35% | 99,80% |
| Burst key mới + nền Zipf | 65,97% | 53,04% | 65,20% | 38,94% | **65,81%** | 74,78% |
| Đổi pha loop → burst | 32,89% | 26,16% | 32,65% | 58,75% | **71,27%** | 77,18% |
| Đổi pha burst → loop | 33,04% | 33,80% | 32,80% | 45,86% | **68,03%** | 77,24% |

Đọc số liệu cho đúng:

- **ARC mù loop hoàn toàn (0,00%)**, và cơ chế đo được rõ: working set 160 > dung lượng 128, mọi key đều "thấy một lần" nên T1 chiếm hết cache; nhánh thuật toán khi `|T1| = c` đẩy thẳng LRU của T1 *không qua ghost list*, nên B1/B2 trống, ghost hit = 0, `p` đứng yên ở 0 — ARC thoái hóa thành LRU thuần. Đây là khác biệt cấu trúc với admission policy: W-TinyLFU từ chối key mới ngay từ cửa nên giữ được 79,25%. Tự chỉnh tỉ lệ không cứu được khi tín hiệu hối tiếc không bao giờ được ghi.
- **Burst là sân của ARC**: 65,20% sát adaptive v0.7.0 (65,81%) và bỏ xa W-TinyLFU cố định 1% (38,94%) — `p` tự nới tới 21, T1 giữ 27 slot cho key mới lặp dày. Nhưng LRU thuần còn nhỉnh hơn cả hai ở trace này (65,97%): burst thưởng recency thuần túy, mọi cơ chế bảo vệ frequency đều trả giá một ít.
- **Scan và hotset dịch chuyển: ARC chạm trần** (79,73% và 99,76%, sát Belady 99,80%) — đúng danh tiếng chống scan của nó, dù không có admission: key scan vào T1 rồi bị đẩy nhanh vì `p` co về 2.
- **Zipf ARC thua SIEVE** (55,59% vs 57,17%): T2 phình tới 119/128 slot, `p` chỉ còn 8 — ARC đặt cược gần hết vào frequency, trong khi đuôi Zipf thưởng cơ chế "tha" của SIEVE hơn.
- Đổi pha có chứa loop thì ARC sụp cùng LRU (~33%) vì pha loop kéo hit về 0 bất kể pha kia tốt thế nào; ghost B2 ở burst→loop lên tới 50.391 lần — bằng chứng hối tiếc ngập tràn nhưng không có admission thì không hành động được.

## v0.9.0 — Cây khung nhỏ nhất: Kruskal, Prim, Borůvka + Union-Find

Ba triết lý cho cùng một bài toán (đồ thị vô hướng, cạnh `(u, v, w)`, đỉnh `0..n-1`): **Kruskal** sắp xếp mọi cạnh rồi lấy cạnh rẻ nhất không tạo chu trình (Union-Find nén đường + hợp theo hạng, dừng sớm khi đủ n−1 cạnh); **Prim** mọc một cây duy nhất bằng binary heap + lazy deletion, tự khởi động lại ở mỗi thành phần; **Borůvka** cho mỗi thành phần đồng thời chọn cạnh rẻ nhất ra ngoài (phá hòa theo chỉ số cạnh để trọng số bằng nhau không tạo chu trình), số thành phần giảm ít nhất một nửa mỗi pha. Cả ba trả **rừng khung nhỏ nhất** khi đồ thị rời, bỏ self-loop, nhận trọng số âm. `MSTStats` đếm cạnh đã xét / heap push / số pha.

```python
from algo_playground import MSTStats, boruvka, kruskal, prim

stats = MSTStats()
result = kruskal(n, edges, stats=stats)   # result.edges, .total_weight, .components
prim(n, edges); boruvka(n, edges)         # cùng total_weight, cạnh có thể khác khi hòa
```

### Benchmark (tái lập: `python benchmarks/bench_mst.py`)

Trung vị 5 lần, seed cố định, ba thuật toán luôn khớp tổng trọng số (benchmark tự assert):

| Kịch bản | Kruskal | Prim | Borůvka |
|---|---:|---:|---:|
| Thưa n=5.000, E=20.000 (4n) | **31,6 ms** (xét 19.362 cạnh) | 68,7 ms (20.000 push) | 123,4 ms (5 pha) |
| Vừa n=2.000, E=80.000 (40n) | **77,6 ms** (xét 8.283) | 366,8 ms | 458,9 ms (5 pha) |
| Dày đầy đủ n=700, E=244.650 | **213,4 ms** (xét 2.080) | 1.258,4 ms | 1.166,4 ms (5 pha) |
| Euclid đầy đủ n=700 | **229,7 ms** (xét 2.908) | 1.267,7 ms | 1.214,4 ms (5 pha) |
| Cây rẻ + 200k cạnh nặng, n=2.000 | **88,8 ms** (xét 1.999) | 1.249,9 ms | 309,3 ms (1 pha) |

Đọc số liệu cho đúng:

- **Kruskal thắng mọi mật độ ở Python thuần**, ngược trực giác sách giáo khoa "đồ thị dày thì Prim": sắp xếp chạy ở C (Timsort) và Kruskal **dừng sớm** — đồ thị dày đầy đủ chỉ xét 2.080/244.650 cạnh đầu tiên đã đủ cây, phần còn lại chỉ tốn chi phí sắp xếp. Prim đẩy ~E mục qua heap bằng vòng lặp Python (244.650 push) nên chậm ~6× ở đồ thị dày dù độ phức tạp tiệm cận đẹp hơn.
- **Borůvka chỉ có ~5 pha** (đúng lý thuyết log) nhưng mỗi pha quét lại toàn bộ E cạnh bằng Python: 5 × 244.650 lượt xét. Giá trị của Borůvka là song song hóa (mỗi thành phần chọn độc lập) — ở một luồng Python nó không có cửa; ca "cây rẻ + cạnh nặng" nó xong trong 1 pha nên nhanh hơn Prim 4×.
- **Dừng sớm là siêu năng lực của Kruskal**: ca cây rẻ + 200k cạnh nặng, Kruskal xét đúng 1.999 cạnh; Prim/Borůvka vẫn phải chạm mọi cạnh ít nhất một lần. Ngược lại đồ thị thưa trọng số đều thì Kruskal xét gần hết cạnh (19.362/20.000) — lợi thế dừng sớm teo lại, chỉ còn lợi thế hằng số C.
- Trọng số hòa toàn bộ là ca bẫy của Borůvka (các thành phần chọn vòng tròn tạo chu trình); phá hòa theo chỉ số cạnh toàn cục giải quyết — có test đồ thị đầy đủ mọi cạnh trọng số 1 và oracle brute-force 300 đồ thị ngẫu nhiên (kể cả trọng số âm, đồ thị rời) cho cả ba thuật toán.


## v0.10.0 — LIRS: đo khoảng cách giữa hai lần dùng (IRR)

LIRS (Jiang & Zhang, SIGMETRICS 2002) không đo "lâu rồi chưa dùng" mà đo *khoảng cách giữa hai lần dùng liên tiếp* tính bằng số key phân biệt chen giữa (inter-reference recency). Cache chia cố định: **LIR ~99%** cho key IRR thấp (gần như không bị đẩy thẳng, chỉ bị giáng khi key khác chứng minh IRR thấp hơn) và **HIR ~1%** quay vòng LRU — nơi duy nhất xảy ra eviction thật. Cơ chế đo là một stack lịch sử `S` chứa key LIR, key HIR resident và cả ghost (key HIR đã bị đẩy, chỉ giữ tên): key HIR/ghost quay lại khi còn trong `S` thì thăng lên LIR, key LIR ở đáy `S` giáng xuống HIR, và `S` luôn được prune để đáy là LIR. Không admission policy, không tự chỉnh tỉ lệ — đối trọng triết lý với cả ARC (v0.8.0) lẫn W-TinyLFU (v0.3.0/v0.7.0).

```python
from algo_playground import LIRSCache, simulate

cache = LIRSCache(capacity=128)            # LIR 126 + HIR 2
simulate(cache, trace)                     # -> hit-rate
cache.promotions, cache.ghost_hits, cache.stack_size
```

### Benchmark (tái lập: `python benchmarks/bench_lirs.py`)

100.000 truy cập, dung lượng 128, cùng trace/seed với v0.2.0–v0.8.0:

| Kịch bản | LRU | SIEVE | ARC | W-TinyLFU | adaptive | **LIRS** | Belady |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zipf alpha=1.0 | 46,26% | **57,17%** | 55,59% | 56,68% | 56,59% | 54,55% | 65,01% |
| Hotset 64 + scan 20% | 78,24% | 79,73% | 79,73% | 79,73% | 79,73% | **79,73%** | 79,73% |
| Loop working-set 160 | 0,00% | 0,00% | 0,00% | **79,25%** | **79,25%** | 78,62% | 79,76% |
| Hotset dịch chuyển | **99,80%** | 99,43% | 99,76% | 99,35% | 99,35% | 99,73% | 99,80% |
| Burst key mới + nền Zipf | **65,97%** | 53,04% | 65,20% | 38,94% | 65,81% | 57,84% | 74,78% |
| Đổi pha: loop → burst | 32,89% | 26,16% | 32,65% | 58,75% | **71,27%** | 68,11% | 77,18% |
| Đổi pha: burst → loop | 33,04% | 33,80% | 32,80% | 45,86% | 68,03% | **68,18%** | 77,24% |

Quét `lir_ratio` (tỉ lệ LIR): Zipf 51,16% (50%) → 54,55% (99%); loop 39,94% → 78,62%; burst ngược lại 65,09% (50%) → 57,84% (99%); hotset dịch chuyển ~99,7% mọi tỉ lệ.

Đọc số liệu cho đúng:

- **LIRS chữa được mù loop của ARC mà không cần admission**: loop 78,62% (ARC/LRU/SIEVE đều 0,00%, W-TinyLFU 79,25%). Cơ chế đo được: 126 key đầu tiên bị "ghim" làm LIR, 34 key còn lại bị prune khỏi stack trước khi quay lại nên *không bao giờ thăng được* (promotions = 0, prune = 21.216) — hit-rate ổn định đúng ~126/160. Đây là mặt trái của cùng một cơ chế: LIRS quyết định rất sớm ai là "dân thường trú" và gần như không xét lại.
- **Đổi pha thì LIRS ngang ngửa bản adaptive** (68,11%/68,18% vs 71,27%/68,03%) dù tỉ lệ cố định — ghost trong stack cho nó bằng chứng quay lại giống ARC, cộng thêm LIR ghim giữ phần ổn định của pha mới.
- **Burst và Zipf là điểm yếu**: burst 57,84% thua xa LRU/ARC/adaptive (~65–66%) vì key burst mới cần thời gian "chứng minh IRR" qua tầng HIR chỉ có 2 chỗ; Zipf 54,55% thua SIEVE 57,17%. Quét tỉ lệ cho thấy không tỉ lệ cố định nào thắng mọi trace (burst muốn LIR 50%, loop muốn 99%) — đúng bài học v0.7.0/v0.8.0: thích ứng tỉ lệ là thứ đáng giá, LIRS gốc không có.
- **Chi phí metadata thật**: stack lịch sử phình tới **20.266 mục** ở trace scan (dung lượng 128) vì ghost scan nằm trên các LIR hotset và không bị prune cho tới khi đáy stack được chạm tới. Các chính sách khác trong repo giữ metadata O(capacity); LIRS đổi bộ nhớ metadata lấy chất lượng quyết định — khi cài thật phải chặn độ sâu stack và chấp nhận đổi chất lượng lấy giới hạn đó.


## v0.11.0 — Ordered map: skip list (span) + treap (split/merge)

Hai cách cân bằng *xác suất* cho cùng một giao diện map có thứ tự (`m[k]=v`, `floor_key`/`ceiling_key`, `rank` = số key nhỏ hơn x, `select(i)` = key nhỏ thứ i, `range_items`). **Skip list** (Pugh 1990, p=0,25 như Redis) dùng "làn cao tốc" ngẫu nhiên, không xoay cây; mỗi con trỏ kèm *span* (nhảy qua bao nhiêu node tầng 0) nên rank/select là O(log n) chứ không phải quét tuyến tính. **Treap** gán mỗi key một priority ngẫu nhiên, giữ BST theo key + heap theo priority, kích thước cây con cho rank/select, và đặc biệt **split/merge theo key trong O(log n)** — phép toán nền của ordered set bền vững (persistent). Cả hai seed cố định nên tái lập được; chèn theo thứ tự đã sắp xếp (ca làm BST thường thoái hóa thành danh sách liên kết) vẫn giữ chiều cao log.

```python
from algo_playground import SkipListMap, TreapMap

m = TreapMap(seed=1)
m[10] = "a"; m[3] = "b"; m[7] = "c"
list(m.keys())        # [3, 7, 10]
m.rank(7), m.select(0), m.floor_key(8)   # 1, 3, 7
left, right = m.split(7)                 # (<7, >=7), tiêu thụ m
left.merge(right)                        # gộp lại O(log n)
```

### Benchmark (tái lập: `python benchmarks/bench_ordered.py`)

n = 30.000 key, trung vị 3 lần, ms (thấp hơn tốt hơn). Đối thủ trung thực là **bisect-insort list**: chèn/xóa O(n) nhưng memmove chạy ở C.

| Kịch bản | skip list | treap | bisect list | dict |
|---|---:|---:|---:|---:|
| Chèn thứ tự ngẫu nhiên | 266,8 | 280,4 | **142,2** | 2,5 |
| Chèn thứ tự đã sắp xếp | 216,7 | 154,4 | **7,2** | 3,0 |
| Lookup 30k probe (nửa miss) | 103,5 | 60,2 | **27,5** | 3,1 |
| rank(x) 30k probe | 132,9 | 82,9 | **16,1** | — |
| select(i) 30k probe | 137,7 | 102,3 | **1,1** | — |
| Quét toàn bộ theo thứ tự | 10,1 | 9,8 | **0,1** | 18,2 (sort lại) |
| Xóa nửa số key (chỉ pha xóa) | 113,3 | 111,2 | **53,6** | — |

Chiều cao đo thật ở n=30.000: skip list 8 tầng, 1,339 con trỏ/node (lý thuyết 1/(1−p)=1,333); treap cao 35. Treap build + split tại trung vị + merge lại: 280,0 ms — gần như toàn bộ là chi phí build, split/merge tự thân là O(log n).

Đọc số liệu cho đúng:

- **Ở Python thuần, bisect list thắng gần như mọi thứ ở n=30k** — kể cả chèn ngẫu nhiên (142 vs ~270–280 ms) và xóa nửa key, dù độ phức tạp tiệm cận thua: memmove ở C rẻ hơn hàng chục bước nhảy con trỏ ở Python. Đây là bài học lặp lại của repo (Kruskal thắng Prim, Horspool không sụp nhờ slice C): hằng số cài đặt và "phần nào chạy ở C" thường quyết định trước độ phức tạp. Lợi thế tiệm cận của skip list/treap chỉ lộ ở n lớn hơn nhiều hoặc khi key là đối tượng đắt để di chuyển/so sánh.
- **Treap thắng skip list ở lookup/rank/select** (60/83/102 vs 104/133/138 ms) dù cao hơn (35 vs 8 tầng): mỗi bước treap là một phép so sánh + rẽ nhánh, còn skip list phải duyệt nhiều node tầng thấp và cộng span. Ngược lại skip list chèn ngẫu nhiên nhỉnh hơn một chút và quét tuần tự tự nhiên hơn (danh sách liên kết tầng 0).
- **Thứ dict không làm được mới là lý do tồn tại**: rank/select/floor/ceiling/range và quét có thứ tự lặp lại (10 ms vs sort lại 18 ms mỗi lần, và khoảng cách giãn theo n). Nếu chỉ cần tra cứu theo key, dict nhanh hơn ~30–40× — đừng dùng ordered map cho việc đó.
- **Split/merge là siêu năng lực riêng của treap**: cắt/gộp hai map theo key trong O(log n) thay vì O(n) dựng lại — nền cho persistent set, rope, và các bài toán "cắt đoạn [l, r) ra xử lý rồi ghép lại". Skip list không có phép tương đương rẻ như vậy.
- Test đối chiếu oracle dict+sorted trên 3.000 thao tác ngẫu nhiên mỗi cấu trúc (chèn/ghi đè/xóa/tra/rank/select/floor/ceiling), chèn sorted/reverse 5.000 key kiểm chiều cao ≤ 64, split/merge round-trip ở 6 điểm cắt kể cả ngoài biên, merge chồng lấn bị từ chối và không làm hỏng hai phía.



## v0.12.0 — Truy vấn đoạn (range query): Fenwick / segment tree / sparse table / sqrt decomposition

Bốn cấu trúc trả lời các câu hỏi chồng lấn nhau với đánh đổi khác nhau; mọi khoảng là nửa mở `[l, r)`. **Fenwick tree** (binary indexed tree): cập nhật điểm + tổng tiền tố/đoạn O(log n), dựng O(n), và khi giá trị không âm còn tìm phần tử thứ k bằng binary lifting trên mảng BIT. **Segment tree** lazy propagation: cộng cả đoạn + hỏi tổng/min/max cùng lúc, đều O(log n) — cấu trúc tổng quát nhất. **Sparse table**: mảng tĩnh, dựng O(n log n), hỏi O(1) bằng cách chồng hai khối độ dài lũy thừa 2 — chỉ đúng với phép *idempotent* (min/max/gcd, nơi `op(x,x)=x`), sai với tổng, và không cập nhật được. **Sqrt decomposition**: khối ~√n với tag cộng lười theo khối, O(√n) nhưng vòng lặp chặt, không đệ quy.

```python
from algo_playground import FenwickTree, SegmentTree, SparseTable, SqrtDecomposition

ft = FenwickTree([0, 1, 0, 1, 1])
ft.range_sum(1, 4)     # 2
ft.find_kth(1)         # 3 (vị trí số 1 thứ hai)

st = SegmentTree([5, 1, 4, 2])
st.range_add(0, 3, 10)
st.range_min(0, 4), st.range_sum(0, 4)   # (2, 42)

SparseTable([5, 1, 4, 2]).query(0, 4)    # 1, O(1)
```

### Benchmark (tái lập: `python benchmarks/bench_range.py`)

n = 100.000, 10.000 truy vấn mỗi ô, trung vị 3 lần, ms. Đối thủ trung thực: `sum(a[l:r])`/`min(a[l:r])` là vòng lặp C trên bản sao slice; mảng tổng tiền tố tĩnh trả lời tổng đoạn O(1) nhưng không hấp thụ được cập nhật.

| Truy vấn | độ dài 10 | độ dài 1.000 | độ dài 50.000 |
|---|---:|---:|---:|
| `sum(a[l:r])` (C) | **3,9** | 228,4 | 11.670,2 |
| Tổng tiền tố tĩnh O(1) | **1,2** | **1,4** | **1,6** |
| Fenwick tổng đoạn | 24,2 | 24,3 | 24,0 |
| Segment tree tổng | 93,3 | 135,7 | 156,7 |
| Sqrt decomposition tổng | 7,2 | 87,9 | 149,8 |
| `min(a[l:r])` (C) | 5,4 | 296,6 | 14.749,9 |
| Sparse table min O(1) | **3,7** | **3,9** | **3,8** |
| Segment tree min | 101,1 | 146,3 | 184,2 |
| Sqrt decomposition min | 8,6 | 114,9 | 155,9 |

Chi phí dựng: sqrt decomposition 6,1 ms, tổng tiền tố 4,7 ms, Fenwick 25,5 ms, segment tree 101,0 ms, sparse table 253,6 ms (n log n phần tử). Cập nhật (2.000 thao tác cộng đoạn + hỏi tổng, *đã gồm* chi phí dựng lại cấu trúc): độ dài 10 — naive slice 4,0 ms thắng cả hai; độ dài 1.000 — sqrt 136,6, naive 161,1, segment 225,1; độ dài 50.000 — sqrt 216,7, segment 270,3, naive sụp 5.500,4. Cập nhật điểm + tổng đoạn 1.000 (10.000 thao tác, gồm dựng): Fenwick 69,9 vs naive 238,4 ms.

Đọc số liệu cho đúng:

- **Đoạn ngắn thì đừng dùng cấu trúc nào cả**: ở độ dài 10, `sum` slice chạy ở C (3,9 ms) nhanh hơn Fenwick ~6× và segment tree ~24×. Điểm giao nhau nằm giữa độ dài 10 và 1.000 — ở 1.000 Fenwick đã thắng slice ~9×, ở 50.000 thắng ~486× vì chi phí Fenwick phẳng theo độ dài đoạn (24,0–24,3 ms ở mọi độ dài).
- **Tĩnh thì tổng tiền tố/sparse table là vua**: tổng tiền tố 1,2–1,6 ms và sparse table min ~3,8 ms phẳng mọi độ dài — nhanh hơn mọi cấu trúc có cập nhật. Giá phải trả: không cập nhật được (tổng tiền tố) và chỉ phép idempotent + bộ nhớ n log n (sparse table, dựng 253,6 ms đắt nhất). Nếu dữ liệu không đổi, đừng trả giá cho khả năng cập nhật không dùng.
- **Sqrt decomposition thắng segment tree ở mọi ca đo được trong CPython** (tổng đoạn ngắn 7,2 vs 93,3 ms; cộng đoạn dài 216,7 vs 270,3 ms kể cả dựng) dù O(√n) thua O(log n) trên giấy: đệ quy + push/pull của segment tree là hàng chục lời gọi hàm Python mỗi thao tác, còn sqrt là vài vòng lặp chặt và `sum`/`min` slice chạy ở C cho khối lẻ. Segment tree chỉ thật sự cần khi cần đồng thời cộng đoạn với nhiều aggregate (tổng+min+max) hoặc n lớn hơn nhiều, nơi √n bắt đầu đau.
- **Fenwick là điểm ngọt cho cập nhật điểm + tổng đoạn**: đơn giản nhất, bộ nhớ n+1 số, phẳng theo độ dài đoạn, cộng thêm `find_kth` O(log n) mà các cấu trúc còn lại không có sẵn.
- Test đối chiếu oracle list thường: Fenwick/segment/sqrt mỗi cấu trúc hàng nghìn thao tác ngẫu nhiên (cập nhật + hỏi) ở 5–6 kích thước, `find_kth` kiểm mọi k trên mảng 0/1/trọng số, sparse table kiểm min/max/gcd, và một ca chéo segment-vs-sqrt cùng workload; ca riêng cho tag lười chồng nhau và cập nhật lẻ bên trong khối đã có tag (chỗ sqrt decomposition hay sai sổ sách nhất).


## v0.13.0 — Kết nối động offline: DSU rollback + segment tree trên trục thời gian

DSU thường chỉ *thêm* cạnh được — xóa cạnh thì chịu, vì không biết cạnh đó có phải cầu nối duy nhất hay không. Nhưng nếu **biết trước toàn bộ dòng sự kiện** (offline), mỗi cạnh sống trong một khoảng `[thêm, xóa)`: đặt cạnh lên segment tree theo khoảng thời gian đó, duyệt DFS — vào nút thì union mọi cạnh của nút, ra nút thì **rollback**. Tại lá `t`, DSU chứa đúng các cạnh đang sống ở thời điểm `t`. Tổng số union là O((E+Q) log T) thay vì dựng lại đồ thị cho mỗi truy vấn.

Điều kiện tiên quyết là rollback được, và **path compression phá điều đó** (một lần find sửa O(depth) con trỏ). Nên `RollbackDSU` chỉ union-by-size: cây cao tối đa log2(n), find O(log n) không nén. DSU còn mang **parity** (xor tới gốc): `union(u, v, w)` ép `parity[u] ^ parity[v] == w`; với `w=1` cho mọi cạnh, mâu thuẫn parity ⇔ đồ thị không hai phía. Cùng một máy móc trả lời cả ba loại truy vấn tại mọi thời điểm — kể cả sau khi cạnh bị xóa làm đồ thị "lành" lại thành hai phía. Đa cạnh được hỗ trợ (thêm k lần phải xóa k lần), tự vòng là mâu thuẫn hiển nhiên, xóa cạnh không tồn tại → `ValueError`.

```python
from algo_playground import solve_offline

events = [("add", 0, 1), ("add", 1, 2), ("query", 0, 2),
          ("remove", 0, 1), ("query", 0, 2), ("components",), ("bipartite",)]
solve_offline(3, events)   # [True, False, 2, True]
```

### Benchmark (tái lập: `python benchmarks/bench_dynamic.py`)

Dòng sự kiện trộn thêm/xóa/truy vấn (T đã gồm các sự kiện xóa phát sinh), tuổi thọ cạnh phân phối mũ, trung vị 3 lần (naive ở quy mô lớn chạy 1 lần). Đối thủ trung thực: dựng lại DSU nén đường từ mọi cạnh đang sống tại mỗi truy vấn, và BFS trên adjacency đang sống.

| n | T | tuổi thọ cạnh | truy vấn | offline | dựng lại mỗi truy vấn | BFS mỗi truy vấn |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 7.240 | ~50 | 2.738 | **33,1 ms** | 177,2 ms (5,4×) | 300,1 ms |
| 500 | 6.422 | ~2.000 | 2.738 | **43,1 ms** | 810,1 ms (18,8×) | 624,6 ms |
| 2.000 | 28.966 | ~200 | 10.938 | **191,3 ms** | 2.868,6 ms (15,0×) | — |
| 2.000 | 25.108 | ~10.000 | 10.938 | **241,0 ms** | 14.751,4 ms (61,2×) | — |
| 5.000 | 281.020 | ~20.000 | 109.940 | **4.024,9 ms** | (không chạy — quá chậm) | — |

Giá của việc bỏ path compression (n=100.000, 100.000 union + 200.000 find): DSU nén đường 113,4 ms vs rollback 190,8 ms — **1,68×**. Đó là toàn bộ cái giá; đổi lại được khả năng xóa cạnh.

Đọc số liệu cho đúng:

- **Lợi thế offline lớn dần theo tuổi thọ cạnh**: cạnh sống càng lâu, đồ thị đang sống càng dày, dựng lại càng đắt (5,4× ở tuổi thọ ~50 → 61,2× ở ~10.000), trong khi chi phí offline chỉ tăng theo log T. Cạnh chớp tắt nhanh + ít truy vấn thì naive vẫn sống được — offline thắng nhờ *biết trước tương lai*, không phải phép màu.
- **Bỏ nén đường rẻ hơn tưởng tượng**: union-by-size giữ cây cao ≤ log2(n) nên find chỉ chậm 1,68× ở workload nặng find, không phải bậc độ lớn. Nhiều người tránh rollback vì sợ mất path compression; số đo nói cái giá đó nhỏ.
- **Giới hạn thật**: phải biết trước toàn bộ dòng sự kiện. Kết nối động *online* (không biết trước lần xóa) là bài toán khó hơn hẳn (Euler tour tree / link-cut tree cho rừng, thuật toán Holm–de Lichtenberg–Thorup cho đồ thị tổng quát) — bản này không giả vờ giải nó.
- Test đối chiếu oracle BFS/tô màu dựng lại từ đầu: 60 dòng sự kiện ngẫu nhiên (n=1–30, tới 300 sự kiện, gồm đa cạnh/tự vòng/ba loại truy vấn), ca cạnh chuỗi sống suốt dòng + cạnh chớp tắt, rollback khôi phục *chính xác* parent/size/parity/conflicts, và chiều cao cây ≤ log2(4096)=12 sau union chuỗi.

## v0.14.0 — Cây đoạn bền vững (persistent segment tree): mọi phiên bản đều truy vấn được

Node bất biến lưu trong 3 mảng song song (`left`/`right`/`total`), node 0 là node null dùng chung (toàn 0). Hai cấu trúc:

- **`PersistentSegmentTree`** — mảng có phiên bản: `update(root, pos, value)` / `add(...)` trả về root mới, chỉ tạo O(log n) node mới, root cũ không bao giờ bị đụng vào. Phiên bản **rẽ nhánh** được (sửa từ bất kỳ root cũ nào, không chỉ bản mới nhất). `range_sum`/`point_query` trên mọi phiên bản; `merge(a, b)` cộng từng phần tử hai phiên bản (subtree null/chia sẻ được tái dùng); `diff_positions(a, b)` liệt kê vị trí khác nhau, cắt tỉa subtree dùng chung trong O(1) nên chi phí O(k log n) với k lần sửa lệch nhau. Build mảng thưa: đoạn toàn 0 sụp về node null chung.
- **`KthInSubarray`** — "chairman tree": một cây tần suất bền vững cho mỗi tiền tố trên giá trị đã nén tọa độ. `kth(l, r, k)` tìm phần tử nhỏ thứ k trong `a[l:r]` bằng cách đi trên hiệu hai root tiền tố, O(log σ); `count_leq` / `count_between` đếm theo khoảng giá trị cùng cơ chế.

### Benchmark (tái lập: `python benchmarks/bench_persistent.py`)

Cập nhật điểm giữ mọi phiên bản (2.000 lần sửa, trung vị 3 lần):

| n | PST | `list.copy()` | node/lần sửa | byte/phiên bản PST | byte/phiên bản copy |
|---|---|---|---|---|---|
| 1.000 | 12,2 ms | **2,7 ms** | 10,9 | 262 | 8.000 |
| 10.000 | **17,5 ms** | 23,3 ms | 14,2 | 341 | 80.000 |
| 100.000 | **23,2 ms** | 235,0 ms | 17,6 | 422 | 800.000 |

- Tổng đoạn lịch sử: 1.000 phiên bản của n=20.000, 2.000 truy vấn đoạn dài TB ~4.954 trên phiên bản ngẫu nhiên — PST 18,1 ms vs `sum(slice)` 73,9 ms; PST giữ 55.035 node tổng cộng, bản copy giữ ~160 MB con trỏ.
- k-th smallest: n=50.000, 2.000 truy vấn cửa sổ ngẫu nhiên dài TB ~12.438 — chairman tree 22,4 ms vs `sorted(slice)[k-1]` 5.618,1 ms (~250×). Cái giá: build 406 ms và 832.778 node (16,7 node/phần tử) — chỉ đáng khi truy vấn nhiều.
- Diff hai phiên bản n=100.000 lệch k lần sửa: k=1 → 0,01 ms vs quét zip 5,81 ms; k=100 → 0,33 ms; k=1.000 → 2,85 ms (vẫn thắng quét toàn bộ, nhưng lợi thế teo dần khi hai bản lệch nhau nhiều).

Đọc số liệu cho đúng:

- **Ở n nhỏ, copy thắng**: n=1.000 thì `list.copy()` (memmove C) nhanh hơn 4,5× dù tốn bộ nhớ hơn 30×. Persistent chỉ thắng thời gian từ n≈10.000, nhưng thắng bộ nhớ ở mọi n — đó mới là lý do tồn tại của nó: giữ *mọi* phiên bản với chi phí log.
- **Diff nhanh nhờ chia sẻ node, không nhờ phép màu**: hai phiên bản build độc lập (không dùng chung node nào) thì diff thoái hóa thành đi toàn cây O(n) — vẫn đúng, chỉ hết nhanh. Test có kiểm ca này.
- **Chairman tree là đánh đổi build lấy truy vấn**: build O(n log σ) node; nếu chỉ hỏi vài lần thì `sorted(slice)` rẻ hơn tổng thể. Điểm hòa vốn ở benchmark này khoảng vài trăm truy vấn cửa sổ lớn.
- Test đối chiếu oracle list-copy: phiên bản rẽ nhánh ngẫu nhiên (200 lần sửa từ parent ngẫu nhiên × 5 kích thước), bất biến node/lần sửa ≤ ceil(log2 n)+1, build thưa 100.000 phần tử 2 giá trị khác 0 tốn <68 node, merge/diff đối chiếu oracle, kth/count đối chiếu `sorted(slice)` trên 1.200 truy vấn có trùng lặp và số âm.

## v0.15.0 — Link-Cut Tree: rừng động *online* (link/cut/reroot/truy vấn đường)

v0.13.0 giải kết nối động *offline* — biết trước toàn bộ dòng sự kiện. Nếu cạnh bị xóa không báo trước (online) và đồ thị là **rừng**, đáp án kinh điển là Link-Cut Tree (Sleator & Tarjan, 1983): link/cut/reroot/truy vấn tổng hợp trên đường đi/LCA, tất cả O(log n) **khấu hao**.

Cơ chế: cây thật được chia thành các *preferred path* (mỗi đỉnh một con ưu tiên — con vừa truy cập gần nhất), mỗi đường lưu trong một **splay tree** khóa theo độ sâu; con trỏ parent dùng chung hai vai (cha trong splay, hoặc path-parent khi là gốc splay). `access(x)` biến đường gốc→x thành một preferred path duy nhất — phép duy nhất thật sự làm việc. `make_root(x)` (evert) = access + bật cờ lật lười; nhờ đó link = make_root(u) + gắn u dưới v, cut = make_root(u) + access(v) + tách con trái, truy vấn đường u–v = make_root(u) + access(v) rồi đọc aggregate (tổng/min/max/độ dài) của splay chứa v. Kiểm tra cùng cây dùng mẹo `access(u); access(v); _p[u] != -1` — chỉ 2 lần access cho mỗi phép.

Giới hạn ghi rõ: chỉ cho rừng (link hai đỉnh đã cùng cây trả False; đồ thị tổng quát online cần Holm–de Lichtenberg–Thorup); `path_aggregate`/`cut`/`link` có tác dụng phụ reroot tại u nên `lca` là theo gốc *hiện tại*; aggregate cây con (subtree) chưa hỗ trợ (cần virtual-children + multiset cho min/max); một set cạnh giữ song song chỉ để `cut` hụt không reroot oan.

```python
from algo_playground import LinkCutTree

lct = LinkCutTree(5, [10, 20, 30, 40, 50])
for i in range(4):
    lct.link(i, i + 1)
lct.path_aggregate(0, 4)   # PathAggregate(total=150, minimum=10, maximum=50, length=5)
lct.cut(1, 2); lct.link(1, 4)
lct.path_aggregate(0, 2).total   # 150 (đi vòng qua cạnh mới)
```

### Benchmark (tái lập: `python benchmarks/bench_link_cut.py`)

Trung vị 3 lần (baseline naive quy mô lớn chạy 1 lần), seed cố định, checksum hai bên đối chiếu bằng nhau. Hai đối thủ trung thực: adjacency + BFS mỗi truy vấn (động thật nhưng O(n)/truy vấn) và leo parent trên cây tĩnh có gốc (không link/cut được, nhưng vòng lặp đơn giản).

| Kịch bản | Link-Cut Tree | Baseline | Kết quả |
|---|---:|---:|---|
| Chuỗi n=20.000, 500 truy vấn đường ngẫu nhiên (dài TB ~6.666) | **44,9 ms** (26,5 rotation/truy vấn) | leo parent 240,6 ms | LCT nhanh hơn **5,4×** |
| Cây nhị phân cân bằng n=32.767, 5.000 truy vấn (đường ~28 đỉnh) | 719,6 ms | leo parent **7,6 ms** | leo parent nhanh hơn **~94×** |
| Rừng động thưa n=5.000, 20.000 thao tác trộn link/cut/connected/path | 188,2 ms | BFS **135,5 ms** | BFS nhanh hơn **1,4×** |
| Rewire cây khung n=5.000, 1.000 chu kỳ (hỏi đường + cut + link lại) | **357,3 ms** | BFS 2.590,0 ms | LCT nhanh hơn **7,2×** |

Khấu hao theo n (chuỗi, 500 truy vấn cặp ngẫu nhiên, đã warmup splay):

| n | LCT ms/truy vấn | rotation/truy vấn | leo parent ms/truy vấn |
|---:|---:|---:|---:|
| 1.000 | 0,074 | 22,6 | **0,023** |
| 10.000 | **0,088** | 26,1 | 0,234 |
| 50.000 | **0,089** | 26,8 | 1,210 |

Đọc số liệu cho đúng:

- **LCT chỉ đáng khi thành phần lớn và đường đi dài**: rewire cây khung 5.000 đỉnh thắng BFS 7,2× và thời gian/truy vấn phẳng theo n (0,074→0,089 ms khi n tăng 50 lần, rotation/truy vấn 22,6→26,8 — khấu hao log hiện rõ bằng số), trong khi leo parent tăng tuyến tính. Nhưng rừng thưa thành phần nhỏ thì BFS thắng 1,4×: BFS trên thành phần vài chục đỉnh rẻ hơn hằng số splay Python.
- **Cây tĩnh cân bằng là sân của leo parent** (thắng ~94×): đường chỉ ~28 đỉnh, vòng lặp leo đơn giản không có đối thủ; hơn nữa cây tĩnh còn dùng được prefix-sum từ gốc + LCA nhị phân cho tổng đường O(log n) với hằng số nhỏ hơn nữa. LCT mua khả năng *thay đổi cấu trúc*, không mua tốc độ truy vấn tĩnh.
- **Dựng chuỗi bằng 20.000 lần link tốn ~72–90 ms** — link từng cạnh một qua access/splay đắt hơn hẳn dựng adjacency set; ai chỉ cần dựng một lần rồi hỏi tĩnh thì đừng dùng LCT.
- Test đối chiếu oracle adjacency+BFS: 30 rừng ngẫu nhiên × 400 thao tác trộn (link/cut cạnh thật + cắt bừa/set_value/make_root/connected/path aggregate tổng-min-max-độ dài), LCA đối chiếu leo parent trên cây gốc cố định 200 đỉnh × 500 truy vấn, chuỗi 5.000 đỉnh cắt giữa nối chéo, cắt cạnh không tồn tại không phá cây.

## v0.16.0 — B-tree: ordered map của database/filesystem (fanout lớn, cây thấp)

Skip list/treap ở v0.11.0 là cây nhị phân/mức — chiều cao ~log2 n. B-tree (Bayer & McCreight, 1972) đi hướng ngược lại: mỗi node chứa **nhiều khóa** (bậc tối thiểu t: node có t−1..2t−1 khóa, t..2t con), nên chiều cao chỉ ~log_t n. Trong database/filesystem, một node = một trang đĩa (page 4–16 KiB chứa hàng trăm khóa), và chiều cao = số lần đọc đĩa cho một tra cứu — đó là toàn bộ lý do B-tree thắng cây nhị phân ngoài đời, dù cùng O(log n) trên giấy.

Bản này: chèn tách node đầy trên đường đi xuống (proactive split, một lượt), xóa mượn từ anh em/gộp để node con luôn ≥ t khóa trước khi đi xuống (một lượt), `bulk_load` dựng từ danh sách đã sắp xếp trong O(n) (chọn chiều cao trước, chia đều), và mỗi node giữ `count` số khóa cây con nên có thêm `rank`/`select` — thứ B-tree thật thường không có, thêm vào để so công bằng với v0.11.0. `node_visits` đếm số node chạm khi tra cứu, mô phỏng số lần đọc trang. `validate()` kiểm mọi bất biến (số khóa/node, lá cùng độ sâu, khoảng khóa, count) và test gọi nó sau từng đợt thao tác ngẫu nhiên.

```python
from algo_playground import BTreeMap

tree = BTreeMap.bulk_load([(k, k * k) for k in range(200_000)], min_degree=64)
tree.height()        # 3
tree[123_456]        # 15241383936
tree.rank(123_456)   # 123456
tree.select(999)     # 999
tree[200_000] = 0; del tree[0]
```

### Benchmark (tái lập: `python benchmarks/bench_btree.py`)

Trung vị 3 lần, seed cố định, checksum đối chiếu bằng nhau. n=200.000, tra cứu 20.000 khóa ngẫu nhiên, cây dựng bằng bulk-load:

| Cấu trúc | Chiều cao | Node chạm/lookup | Lookup (ms) | Tổng node |
|---|---:|---:|---:|---:|
| B-tree t=2 | 9 | 8,63 | 66,2 | 73.687 |
| B-tree t=4 | 6 | 5,85 | 47,1 | 28.673 |
| B-tree t=16 | 4 | 3,97 | 29,8 | 6.476 |
| B-tree t=64 | 3 | 2,99 | 25,5 | 1.587 |
| B-tree t=256 | 2 | 2,00 | 23,7 | 392 |
| Treap (v0.11.0) | 45 | — | 45,9 | — |
| Bisect list tĩnh | — | — | **13,3** | — |

Chèn ngẫu nhiên 50.000 khóa / xóa 25.000 khóa: t=2 → 791,7/504,3 ms; t=16 → 148,4/95,4 ms; t=64 → 117,9/77,0 ms; t=256 → 106,5/70,1 ms (node sau chèn 28.537 → 129). Bulk-load vs chèn dần đã sắp xếp (t=32, n=200.000): **62,3 ms / 3.186 node / cao 3** vs 434,8 ms / 6.452 node / cao 4. Rank/select 20.000 truy vấn: B-tree t=64 rank 105,2 ms, select 179,7 ms; treap rank **87,4 ms**.

Đọc số liệu cho đúng:

- **Fanout mua số lần chạm node, và ở Python nó cũng mua luôn thời gian tra cứu**: t=2→256 giảm node chạm 8,63→2,00 và lookup nhanh dần đều (66,2→23,7 ms), vượt treap (45,9 ms, cao 45) từ t≈16. Nhưng list tĩnh + bisect vẫn nhanh nhất (13,3 ms) — B-tree chỉ đáng khi cần chèn/xóa mà vẫn giữ thứ tự, đúng bài toán database.
- **Bulk-load thắng chèn dần cả tốc độ lẫn độ đầy**: nhanh ~7×, nửa số node, thấp hơn một tầng — vì chèn dần theo thứ tự sắp xếp để lại node đầy ~một nửa sau mỗi lần tách, còn bulk-load chia đều ngay từ đầu. Đây là lý do import dữ liệu vào database luôn có đường bulk riêng.
- **Rank/select là điểm yếu thật của bản này**: mỗi tầng phải quét tuyến tính count của các con (tới 128 con ở t=64) bằng vòng lặp Python, nên treap rank thắng (87,4 vs 105,2 ms) dù chạm nhiều node hơn ~15×. Ngoài đời, muốn rank nhanh trong B-tree phải lưu thêm mảng tổng tiền tố trong node và cập nhật khi sửa — đánh đổi ghi lấy đọc.
- **t càng lớn càng tốt trong RAM ở các mức đo này** (chèn/xóa/lookup đều nhanh dần tới t=256) vì dịch chuyển list trong node là memmove C, còn số tầng giảm thì tiết kiệm vòng lặp Python. Giới hạn thật của t lớn là trang đĩa: node phải vừa một page, và ghi lại cả page khi sửa một khóa — chi phí không hiện trong benchmark RAM này.
- Test đối chiếu oracle dict+sorted: 4 giá trị t × 20 lượt × 600 thao tác trộn chèn/xóa kèm `validate()` định kỳ, rank/select/floor/ceiling/range đối chiếu danh sách đã sắp xếp, chèn/xóa toàn bộ theo thứ tự tăng/giảm, bulk-load mọi n=0..299 + 1.000/4.095/4.096/10.000 ở 5 giá trị t rồi xóa một nửa và validate lại.


## v0.17.0 — Euler Tour Tree: rừng động với aggregate trên thành phần

Bổ sung cho Link-Cut Tree v0.15.0 theo hướng ngược lại: LCT trả lời aggregate trên **đường** u–v, còn Euler Tour Tree (Henzinger & King 1995) trả lời aggregate trên **cả thành phần liên thông** (số đỉnh, tổng giá trị) và vẫn link/cut/reroot online — thứ DSU thường không làm được (DSU không cắt được cạnh). Mỗi cây được lưu thành *tour Euler* của nó: dãy 3k−2 mục gồm một mục cho mỗi đỉnh và hai cung có hướng cho mỗi cạnh, chứa trong implicit treap có con trỏ cha. `link` xoay hai tour để hai đầu mút đứng đầu rồi nối bằng hai cung mới; `cut` dùng hai cung của cạnh để chia tour thành hai đoạn; `make_root` là xoay vòng dãy (split + merge ngược); aggregate thành phần đọc thẳng ở gốc treap.

```python
from algo_playground import EulerTourTree

ett = EulerTourTree(5, [10, 20, 30, 40, 50])
ett.link(0, 1); ett.link(1, 2); ett.link(3, 4)
ett.component(0)        # ComponentAggregate(size=3, total=60.0)
ett.cut(1, 2); ett.link(2, 3)
ett.connected(0, 4)     # True
ett.make_root(4)
```

### Benchmark (tái lập: `python benchmarks/bench_euler_tour.py`)

Đối thủ là adjacency + BFS mỗi truy vấn (cách ngây thơ nhưng hiển nhiên đúng, cũng là oracle của test):

| Kịch bản | Euler Tour Tree | BFS mỗi truy vấn |
|---|---:|---:|
| Rewire cây khung n=5.000, 1.000 chu kỳ (hỏi tổng + cut + hỏi + link) | **276,7 ms** | 1.954,1 ms (chậm hơn 7,1×) |
| Hỏi tổng thành phần trên chuỗi, 2.000 lần, n=1.000 | **2,5 ms** | 447,3 ms |
| … n=10.000 | **3,3 ms** | 4.766,1 ms |
| … n=50.000 | **3,4 ms** | 27.405,4 ms |
| Thành phần nhỏ ~10 đỉnh, 2.000 truy vấn | **2,1 ms** | 7,0 ms |
| Dựng cây khung n=20.000 bằng link | 958,0 ms (~47,9 µs/link) | — |

Đọc số liệu cho đúng:

- **Truy vấn aggregate gần như miễn phí và phẳng theo n** (2,5→3,4 ms khi n tăng 50×): chỉ leo con trỏ cha tới gốc treap rồi đọc tổng đã duy trì sẵn. Đây là điểm ETT thắng cả LCT (LCT muốn aggregate thành phần phải thêm virtual children) lẫn BFS.
- **Rewire thắng BFS 7,1×** ở n=5.000, tương đương mức LCT đạt được ở workload rewire của v0.15.0 (7,2×, nhưng LCT hỏi aggregate trên đường còn ETT hỏi trên thành phần) — hai cấu trúc cùng họ "rừng động O(log n)" nhưng trả lời hai loại câu hỏi khác nhau.
- **Cái giá nằm ở link và bộ nhớ**: ~48 µs/link khi dựng cây (mỗi link là vài lần split/merge treap) và 3k−2 node treap cho cây k đỉnh, so với adjacency chỉ lưu 2(k−1) đầu cạnh. Nếu rừng gần như tĩnh và chỉ hỏi vài lần, BFS trên adjacency rẻ hơn nhiều ở khâu dựng.
- **Giới hạn ghi rõ**: chỉ rừng (link hai đỉnh đã cùng cây bị từ chối), không truy vấn đường/LCA, không aggregate cây con theo gốc cố định (reroot tự do nên "cây con" không cố định), độ sâu treap là kỳ vọng nhờ priority ngẫu nhiên chứ không bảo đảm trường hợp xấu nhất.
- Test đối chiếu oracle adjacency+BFS: 30 rừng × 400 thao tác trộn link/cut/make_root/set_value, kiểm connected + size + tổng sau **mỗi** thao tác và `validate()` (tour là vòng đi kín, đúng 3k−2 mục, cung đi thành cặp ngược) định kỳ; chuỗi 5.000 cắt giữa nối hai đầu; thao tác sai (link cùng cây, cut cạnh không tồn tại) đều báo lỗi.


## v0.18.0 — LIRS chặn stack: metadata O(capacity) giá bao nhiêu?

v0.10.0 đo được một điểm yếu thật của LIRS: stack lịch sử `S` phình **không giới hạn** — trên trace scan ở capacity 128 nó đạt 20.266 mục, metadata lớn hơn cache 158 lần, vì ghost của key dùng-một-lần không bao giờ bị prune (LIR hotset chặn ở đáy). Bản này thêm `stack_limit`: khi `|S|` vượt giới hạn, cắt từ đáy — HIR/ghost bị quên hẳn, còn LIR ở đáy thành **"LIR mồ côi"**: vẫn resident, vẫn hit, chỉ tạm rời stack lịch sử và vào lại đỉnh `S` ở lần dùng kế. Metadata bị chặn cứng ở `stack_limit + lir_capacity`.

```python
from algo_playground import LIRSCache

cache = LIRSCache(128, stack_limit=512)   # chặn stack ở 4x capacity
cache.access(key)                          # -> True/False như cũ
cache.metadata_size                        # <= 512 + 126, luôn luôn
```

### Benchmark (tái lập: `python benchmarks/bench_lirs_bounded.py`)

Cùng trace/seed/dung lượng với `bench_lirs.py`. Hit-rate theo giới hạn stack:

| Kịch bản | 1x cap | 2x cap | **4x cap** | 8x cap | Không chặn |
|---|---:|---:|---:|---:|---:|
| Zipf α=1.0 | 46,29% | 50,51% | **54,53%** | 54,55% | 54,55% |
| Hotset 64 + scan 20% | 78,62% | 79,73% | **79,73%** | 79,73% | 79,73% |
| Loop working-set 160 | 78,62% | 78,62% | **78,62%** | 78,62% | 78,62% |
| Hotset dịch chuyển | 99,73% | 99,73% | **99,73%** | 99,73% | 99,73% |
| Burst + nền Zipf | 50,46% | 56,84% | **57,84%** | 57,84% | 57,84% |
| Đổi pha loop → burst | 64,62% | 67,64% | **68,11%** | 68,11% | 68,11% |
| Đổi pha burst → loop | 30,98% | 59,62% | **68,18%** | 68,18% | 68,18% |

Metadata cuối trace (stack + LIR mồ côi) ở ca bệnh scan: 1x → 192, 2x → 318, **4x → 574**, 8x → 1.086, không chặn → **20.266**.

Đọc số liệu cho đúng:

- **4x capacity là điểm ngọt**: hit-rate giống hệt bản không chặn ở 6/7 trace, Zipf chỉ hụt 0,02 điểm (đúng 3 lần mồ côi hóa + 7 lần quên trong 100k truy cập), trong khi metadata scan giảm ~35 lần. Lý do: trừ scan, stack tự nhiên không bao giờ vượt ~4x (đỉnh đo được: Zipf 522, burst 325, đổi pha ~330, loop 160) — phần phình duy nhất là ghost dùng-một-lần, và quên chúng không mất gì.
- **2x đã bắt đầu trả giá** ở nơi lịch sử dài có ích: Zipf −4,04 điểm, burst → loop −8,56 điểm. Đổi pha cần nhớ "key này từng quay lại sau khoảng dài" — cắt lịch sử ngắn là cắt đúng bằng chứng đó.
- **1x sụp đổ**: burst → loop 68,18% → 30,98%. Giới hạn bằng capacity nghĩa là IRR chỉ đo được trong cửa sổ ≤128 key phân biệt; cơ chế thăng/giáng của LIRS mất đất diễn. Riêng loop thuần vẫn 78,62% ở mọi giới hạn — tập LIR ghim xoay vòng qua trạng thái mồ côi (78.656 lần mồ côi hóa ở 1x!) mà hit không đổi: ghim là tính chất của tập resident, không phải của stack.
- **Giá còn lại là thời gian**: trên trace scan, bản chặn 4x chạy 62,9 ms so với 50,8 ms không chặn (~+24%) — kiểm tra/cắt stack mỗi access và churn mồ côi. Metadata rẻ đi, CPU đắt lên một chút; ở hệ thật nơi metadata nằm trong RAM đắt còn CPU rẻ, đây là đánh đổi đáng giá.


## v0.19.0 — B-tree rank/select bằng Fenwick trong node: sửa điểm yếu đo được ở v0.16.0

v0.16.0 kết luận thật thà: rank/select của B-tree **thua treap** (105,2 vs 87,4 ms) dù chạm ít node hơn ~15 lần, vì mỗi tầng phải quét tuyến tính `count` của các con bằng vòng lặp Python — fanout mua số lần chạm node, không mua vòng lặp. Bản này sửa đúng chỗ đó: mỗi node trong giữ thêm một **cây Fenwick nhỏ trên các khe con**, trọng số khe j = `children[j].count + 1` (cộng khóa phân cách ngay sau cây con j; khe cuối không +1). Tổng tiền tố tới khe i = số khóa đứng trước cây con i, nên `rank` lấy tổng tiền tố trong O(log t) bước mỗi tầng và `select` tìm khe bằng binary lifting trên Fenwick, cũng O(log t).

Giá phải trả nằm phía ghi: chèn/xóa giờ cập nhật điểm Fenwick O(log t) ở **mỗi tầng** trên đường đi (trước chỉ tăng `count` O(1)), và tách/gộp node phải dựng lại Fenwick của node bị đụng O(t) (mượn khi xóa chỉ cần hai cập nhật điểm ở node cha). `validate()` kiểm thêm mọi tổng tiền tố Fenwick khớp trọng số khe, và test gọi nó sau từng thao tác ở t=2..256.

### Benchmark (tái lập: `python benchmarks/bench_btree_rank.py`)

n=200.000 (bulk-load), rank/select 20.000 truy vấn ngẫu nhiên; cột "quét" là thuật toán v0.16.0 cài lại nguyên văn chạy trên **cùng một cây**, checksum đối chiếu:

| Cấu trúc | Cao | rank ms | rank quét ms | select ms | select quét ms |
|---|---:|---:|---:|---:|---:|
| B-tree t=16 | 4 | 49,5 | 93,7 | 58,7 | 107,8 |
| B-tree t=64 | 3 | **36,7** | 105,5 | 43,0 | 188,1 |
| B-tree t=256 | 2 | 30,1 | 214,9 | **33,6** | 598,5 |
| B-tree t=1024 | 2 | 27,3 | 71,1 | 28,2 | 136,8 |
| treap (v0.11) | 46 | 63,1 | — | — | — |

Đọc số liệu cho đúng:

- **Rank nay thắng treap ở mọi t đo** (t=64: 36,7 vs 63,1 ms) — đảo ngược kết quả v0.16.0. Select thắng đậm nhất ở t=256: 598,5 → 33,6 ms (~18×), vì gốc có tới 391 khe con và bản quét phải trừ dần từng khe.
- **Chi phí quét phụ thuộc fanout thật, không phải t danh nghĩa**: t=1024 quét rẻ hơn t=256 (71,1 vs 214,9 ms) vì bulk-load chọn số con ít nhất vừa chiều cao — gốc t=1024 chỉ có 98 con, gốc t=256 có 391. Fenwick làm chi phí gần như phẳng theo fanout (27–30 ms ở cả hai).
- **Giá phía ghi đo thật**: cùng một workload chèn 50.000 khóa ngẫu nhiên + xóa 25.000 chạy trên code v0.18.0 và v0.19.0, bản Fenwick chậm hơn **+54% (t=16), +50% (t=64), +34% (t=256), +17% (t=1024)**. Đây là đánh đổi ghi lấy đọc kinh điển: chỉ đáng khi rank/select được hỏi thật; workload ghi-nặng không hỏi thứ hạng thì bản quét cũ tốt hơn. Ngoài đời, database thật thường không duy trì count cây con chính vì lý do này.
- Kèm sửa lỗi có từ v0.17.0: test Euler Tour Tree import `pytest` trong khi repo tuyên bố stdlib-only và lệnh test là `unittest discover` — chuyển sang `unittest.TestCase` thuần, cả 7 test nay chạy trong bộ test chung.


## v0.20.0 — Aggregate cây con cho Link-Cut Tree bằng virtual children

v0.15.0 trả lời aggregate trên **đường** u–v và có evert; v0.17.0 trả lời aggregate **cả thành phần**. Còn thiếu aggregate **cây con** — tổng/min/max của một đỉnh và mọi hậu duệ — bài toán của cây phân cấp thật (thư mục, tổ chức, scene graph) khi cây vẫn bị cắt/gắn lại. Preferred path chỉ chứa **một** con của mỗi đỉnh; các con còn lại là **virtual children** (con trong cây thật nhưng không nằm trên preferred path của cha) và phải được cộng riêng: mỗi đỉnh giữ aggregate `vir` của mọi cây con ảo (tổng/kích thước cộng dồn, min/max bằng hai heap xóa lười vì xóa một con ảo phải biết cực trị còn lại), mỗi node splay giữ song song `all` (path + vir rẽ ra từ path) và `path` (chỉ đỉnh trên path, cho truy vấn gốc→x). `access(x)` là nơi duy trì vir: đoạn path cũ rời preferred path thì cộng vào vir của cha, đoạn vừa nối từng là con ảo thì trừ ra. Sau `access(x)`, con ưu tiên của x đã vào vir[x] nên aggregate cây con = `val[x] + vir[x]`, đọc O(1).

**Giá phải trả: bỏ evert.** Đảo gốc dọc một path biến cha cũ thành con mới, và aggregate "phần cây phía cha cũ trừ phía mình" không nằm sẵn ở đâu — vir sai ngay. Nên `RootedLinkCutTree` là rừng **gốc cố định**: `link(child, parent)` chỉ nhận child đang là gốc của cây của nó, `cut(x)` cắt x khỏi cha; đổi lại LCA ổn định theo gốc và có thêm `path_to_root_aggregate`. Cần reroot + aggregate thành phần thì dùng Euler Tour Tree v0.17.0.

```python
from algo_playground import RootedLinkCutTree

tree = RootedLinkCutTree(4, [10, 3, 7, 1])
tree.link(1, 0); tree.link(2, 0); tree.link(3, 1)
tree.subtree_aggregate(0)        # total=21, min=1, max=10, size=4
tree.cut(1)                      # cả cây con 1 (gồm 3) tách ra
tree.subtree_aggregate(0).total  # 17
tree.link(1, 2)                  # gắn lại dưới 2
tree.lca(3, 2)                   # 2
```

### Benchmark (tái lập: `python benchmarks/bench_subtree_lct.py`)

Cây cân bằng n=20.000, 2.000 truy vấn cây con tại các node cùng độ sâu, đối đầu DFS tính lại từ đầu; checksum hai bên khớp mọi kịch bản:

| Độ sâu | Cây con ~ | LCT | DFS tính lại |
|---:|---:|---:|---:|
| 0 | 20.000 đỉnh | **3,3 ms** | 7.717,3 ms |
| 2 | 7.712 | **22,4 ms** | 1.898,9 ms |
| 4 | 1.023 | **47,3 ms** | 484,6 ms |
| 6 | 255 | **78,4 ms** | 118,8 ms |
| 8 | 63 | 120,8 ms | **33,5 ms** |
| 10 | 15 | 170,8 ms | **11,8 ms** |

Kịch bản khác: chuỗi n=50.000, 2.000 truy vấn cây con nửa đầu **120,7 vs DFS 12.858,5 ms (~107×)**, đường gốc→x 125,0 vs slice C 616,5 ms; rewire cây cân bằng n=20.000 (1.000 vòng cắt cây con ~n/4, hỏi gốc, gắn lại, hỏi gốc) **28,4 vs DFS 6.322,4 ms (~223×)**; star hub n=20.000 (2.000 vòng cắt/gắn lá + hỏi max hub) **27,4 vs `max()` slice C 1.442,1 ms (~53×)**. Nhưng cây **tĩnh** thì Euler tour + Fenwick (cây con = đoạn liên tục) trả lời cùng truy vấn tổng trong **4,0 ms vs LCT 134,4 ms** (nhanh hơn ~34×), và sửa lá + hỏi tổng gốc 6,0 vs 270,9 ms.

Đọc số liệu cho đúng:

- **Điểm giao nhau nằm ở cây con ~100–250 đỉnh** trên cây cân bằng: nhỏ hơn thì DFS quét thẳng rẻ hơn hằng số splay/access; lớn hơn thì LCT thắng và khoảng cách giãn theo kích thước cây con. Truy vấn node ngẫu nhiên < 1.000 (trộn nhiều độ sâu, cây con trung bình nhỏ) DFS vẫn thắng 82,7 vs 134,4 ms.
- **Chi phí truy vấn LCT tăng theo độ sâu** (3,3 ms ở gốc → 170,8 ms ở độ sâu 10 cho cùng 2.000 truy vấn): access phải leo path dài hơn và đổi preferred path nhiều hơn — mỗi lần đổi là một lần cộng/trừ con ảo kèm push heap min/max. Đây là giá thật của virtual children, không phải O(log n) miễn phí.
- **LCT chỉ đáng khi link/cut thật sự xảy ra.** Cây tĩnh: Fenwick/Euler thắng ~34–45×. Cây động nhưng cây con hỏi toàn nhỏ: DFS thắng. Đúng vùng của nó là rewire cây con lớn + hỏi aggregate liên tục — ở đó nó thắng hai bậc độ lớn.


## v0.21.0 — Suffix automaton + suffix array: index chuỗi con

v0.1.0 tìm **một** pattern trong text. Bản này dựng **index của mọi chuỗi con** một lần, rồi trả lời nhiều câu hỏi mà quét lại text không trả lời nổi: pattern xuất hiện mấy lần (kể cả chồng lấn), text có bao nhiêu chuỗi con phân biệt, chuỗi con lặp dài nhất, chuỗi con chung dài nhất với một text khác, chuỗi con thứ k theo thứ tự từ điển.

**Suffix automaton** (Blumer et al. 1985): DFA tối thiểu nhận đúng tập chuỗi con của text, dựng online O(n), tối đa `2n−1` state và `3n−4` transition. Mỗi state là một lớp tương đương endpos; suffix link nối tới hậu tố dài nhất thuộc lớp khác. Clone khi extend không thêm endpos nào (occ=0) — chi tiết dễ sai nhất, test đối chiếu brute-force bắt được. Sau khi dựng, lan truyền occ theo thứ tự độ dài giảm dần qua suffix link cho ra số lần xuất hiện của mọi chuỗi con.

**Suffix array** (Manber & Myers 1990): mọi hậu tố đã sắp xếp, dựng bằng prefix-doubling + counting sort O(n log n), kèm mảng LCP Kasai. Occurrence của một pattern là một đoạn liên tục tìm bằng binary search; số chuỗi con phân biệt = `n(n+1)/2 − Σlcp`.

```python
from algo_playground import SuffixAutomaton, SuffixArray

sam = SuffixAutomaton("banana")
sam.count_occurrences("ana")        # 2 (chồng lấn)
sam.distinct_substrings()           # 15
sam.longest_repeated_substring()    # (3, "ana")
sam.longest_common_substring("ananas")  # (5, "anana")
sam.kth_substring(1)                # "a"
SuffixArray("banana").find_occurrences("ana")  # [1, 3]
```

### Benchmark (tái lập: `python benchmarks/bench_suffix.py`)

Dựng index, n=50.000 (trung vị 3 lần, seed cố định; checksum distinct substrings hai bên khớp mọi kịch bản):

| Văn bản | SAM | states | transitions | SA | chuỗi con phân biệt |
|---|---:|---:|---:|---:|---:|
| Văn bản (từ Zipf) | **133,7 ms** | 69.072 | 95.400 | 420,7 ms | 1.249.713.135 |
| DNA ngẫu nhiên (4) | **152,8 ms** | 81.195 | 127.195 | 295,1 ms | 1.249.675.035 |
| Lặp chu kỳ + nhiễu 1% | **94,6 ms** | 63.256 | 103.728 | 629,9 ms | 1.246.655.203 |
| Fibonacci word | **60,2 ms** | 50.001 | 50.021 | 799,9 ms | 611.683.664 |
| `'a' * n` | **60,3 ms** | 50.001 | 50.000 | 686,6 ms | 50.000 |

Đếm occurrence 5.000 pattern (nửa cắt từ text, nửa ngẫu nhiên): văn bản |pattern|=8 — SAM **6,9 ms**, SA 42,4 ms, `pattern in text` (C, chỉ trả chứa/không) 151,3 ms; DNA |pattern|=20 — SAM **16,0 ms**, SA 40,3 ms, `in` 515,0 ms. Số chuỗi con phân biệt bằng liệt kê set: n=500 → 70,2 ms, n=1.000 → 445,5 ms, n=2.000 → **10.378,9 ms**, trong khi dựng SAM + công thức là 0,92 / 2,06 / **4,04 ms**. Chuỗi con chung dài nhất: hai text n=5.000, đoạn chung cấy 300 — SAM **1,5 ms** vs `difflib.SequenceMatcher` 173,3 ms; n=50.000 đoạn cấy 2.000 — SAM 18,9 ms. Chuỗi con lặp dài nhất đọc thẳng từ index: văn bản Zipf 27, DNA 15, lặp-nhiễu 290, Fibonacci word 28.655, `'a'*n` 49.999.

Đọc số liệu cho đúng:

- **SAM dựng nhanh hơn SA 2–13× ở mọi hình dạng text**, và khoảng cách lớn nhất đúng ở text lặp: số vòng doubling của SA tăng theo độ dài chuỗi lặp dài nhất (Fibonacci word: 799,9 ms), còn SAM sụp xuống đúng `n+1` state trên `'a'*n` và Fibonacci word — tính lặp là bạn của automaton, kẻ thù của suffix array dựng kiểu doubling. Text ngẫu nhiên thì SAM phình 1,4–1,6n state (DNA 81.195/50.000), vẫn dưới trần 2n−1.
- **Truy vấn SAM thắng cả vòng lặp C** khi hỏi nhiều pattern: đi theo transition O(|pattern|) không chạm lại text, trong khi `in` quét lại 50.000 ký tự mỗi pattern. Nhưng phải khấu hao chi phí dựng ~130–150 ms: điểm hòa vốn khoảng **1.500–5.000 pattern** tùy bảng chữ cái/độ dài pattern — hỏi một pattern duy nhất thì `in` của C vẫn là đáp án đúng.
- **SA thua SAM ở đếm occurrence (4–6×)** vì binary search ~16 bước, mỗi bước so sánh slice, so với một lượt đi transition. Bù lại SA trả lời được *vị trí* mọi occurrence (`find_occurrences`) và là nền cho FM-index/BWT — thứ SAM không cho trực tiếp.
- **Câu hỏi "bao nhiêu chuỗi con phân biệt" là nơi index thắng tuyệt đối**: đáp án ~1,25 tỷ ở n=50.000, liệt kê là bất khả thi (10,4 s ngay ở n=2.000), công thức trên state/LCP trả lời tức thì sau khi dựng.


## v0.22.0 — BWT + FM-index: index không giữ text

Suffix array v0.21 trả lời "pattern xuất hiện ở đâu" nhưng tốn một word máy cho mỗi vị trí cộng chính text. FM-index (Ferragina & Manzini 2000, trên nền Burrows-Wheeler transform 1994) trả lời cùng câu hỏi từ cấu trúc gần với kích thước text *đã nén*: thêm sentinel `$` nhỏ hơn mọi ký tự, BWT là cột cuối của các rotation đã sắp xếp (`BWT[i] = T[SA[i]-1]`); ngữ cảnh giống nhau cụm lại nên BWT của text lặp sụp thành rất ít run — nó vừa là index vừa là tiền xử lý nén (bzip2). `C[c]` đếm ký tự nhỏ hơn `c`, `Occ(c, i)` đếm `c` trong `BWT[:i]`, LF-mapping `LF(i) = C[BWT[i]] + Occ(BWT[i], i)` đưa hàng của hậu tố `T[j:]` sang hàng của `T[j-1:]`. Backward search đi pattern từ phải sang trái, thu hẹp khoảng hàng bằng hai cập nhật kiểu LF mỗi ký tự: đếm occurrence tốn O(|pattern|) truy vấn rank, không chạm text. `Occ` trả lời từ checkpoint mỗi `occ_step` hàng cộng quét ngắn (quét chạy bằng `bytes.count` ở C khi bảng chữ cái ≤ 255); suffix array chỉ lấy mẫu mỗi `sa_step` vị trí, `locate` đi LF tối đa `sa_step` bước tới hàng đã lấy mẫu. Index **không giữ text**: `reconstruct()` dựng lại toàn bộ từ BWT, `extract(start, length)` đi LF ngược từ sentinel nên tốn O(n-start) — rẻ ở cuối text, đắt ở đầu (ghi rõ thay vì giấu). Kèm `bwt_transform`/`bwt_inverse` cổ điển (`"banana"` → `"annb$aa"`).

```python
from algo_playground import FMIndex, bwt_transform, bwt_inverse
bwt_transform("banana")            # "annb$aa"
bwt_inverse("annb$aa")             # "banana"
idx = FMIndex("banana", occ_step=128, sa_step=32)
idx.count_occurrences("ana")       # 2
idx.find_occurrences("ana")        # [1, 3]
idx.reconstruct()                  # "banana" — từ BWT, không giữ text
idx.bwt_runs                       # số run của BWT (độ nén được)
```

### Benchmark (tái lập: `python benchmarks/bench_fm_index.py`)

Dựng + kích thước, n=50.000 (FM mặc định occ=128, sa=32; SAM ước lượng gồm dict transition):

| Văn bản | FM dựng | FM KiB | BWT runs | SA+LCP+text KiB | SAM KiB~ |
|---|---:|---:|---:|---:|---:|
| Văn bản (từ Zipf) | 380,6 ms | 166,7 | 20.991 | 830,2 | 14.883,9 |
| DNA ngẫu nhiên (4) | 282,0 ms | 129,2 | 37.346 | 830,2 | 17.370,7 |
| Lặp chu kỳ + nhiễu 1% | 610,5 ms | 168,3 | 1.384 | 830,2 | 14.315,9 |
| Fibonacci word | 788,6 ms | 125,9 | 12 | 830,2 | 10.720,3 |
| `'a' * n` | 697,6 ms | 124,3 | 2 | 830,2 | 10.720,3 |

Đếm occurrence 5.000 pattern (nửa cắt từ text, nửa ngẫu nhiên, checksum khớp mọi cách): văn bản |p|=8 — FM occ=32/128/512: 30,0/33,6/42,0 ms, SA 38,7, SAM **6,4**, `in` C 176,8; DNA |p|=20 — FM 78,0/90,1/146,0, SA 37,9, SAM **13,1**, `in` 514,8; lặp+nhiễu |p|=20 — FM 55,4/60,3/75,2, SA 36,7, SAM **5,7**, `in` 62,7 (pattern lặp tìm thấy sớm nên quét C gần hòa FM). Locate 200 pattern |p|=12 trên văn bản Zipf, quét `sa_step`: 4 → 3,7 ms / index 670,7 KiB; 32 → 6,0 ms / 166,7 KiB; 128 → 15,6 ms / 112,7 KiB; 512 → 49,1 ms / 99,2 KiB; SA đầy đủ 1,6 ms. Extract 100 ký tự: start=0 → 32,85 ms, start=25.000 → 16,71 ms, start=49.900 → 0,06 ms; reconstruct toàn bộ 32,9 ms.

Đọc số liệu cho đúng:

- **FM-index nhỏ hơn SA+LCP+text 5–6,6×** (124–168 vs 830 KiB) và nhỏ hơn SAM kiểu Python hai bậc độ lớn (~11–17 MB dict) — đây là lý do FM-index là nền của các aligner đọc DNA (Bowtie/BWA): genome 3 tỷ base không thể giữ suffix array đầy đủ, nhưng BWT + mẫu thưa thì được.
- **Số run của BWT là thước đo độ lặp thật**: Fibonacci word 12 run, lặp chu kỳ + nhiễu 1% còn 1.384/50.000, trong khi DNA ngẫu nhiên 37.346 run — gần như không nén được. r-index (Gagie–Navarro–Prezza) khai thác đúng điều này: index tỉ lệ với số run chứ không phải n, nên text càng lặp index càng nhỏ; bản FM ở đây chưa làm bước đó, `bwt_runs` là số liệu cho thấy nó đáng làm.
- **Giá phải trả là tốc độ truy vấn**: đếm occurrence FM thua SAM 5–10× (hai truy vấn rank mỗi ký tự, vòng lặp Python) và thua SA ở pattern dài; `occ_step` 32→512 tiết kiệm checkpoint nhưng đếm chậm thêm 40–87%. Locate trả tối đa `sa_step` bước LF mỗi occurrence — `sa_step=512` index chỉ còn 99 KiB nhưng locate chậm 13× so `sa_step=4`.
- **Không giữ text thì extract có giá theo vị trí**: O(n-start) bước LF, đo được tuyến tính đúng như lý thuyết (32,85 → 16,71 → 0,06 ms). FM-index thật lấy mẫu thêm chính text để chặn chi phí này; ở đây để nguyên cho thấy đánh đổi.

## v0.23.0 — r-index: kích thước theo số run của BWT, không theo n

FM-index v0.22 vẫn giữ toàn bộ BWT cộng checkpoint và SA lấy mẫu nên kích thước là Θ(n) bất kể text lặp đến đâu — trong khi benchmark của chính nó cho thấy BWT của Fibonacci word sụp còn 12 run, text chu kỳ + nhiễu 1% còn 1.384 run ở n=50.000, so với 37.346 run của DNA ngẫu nhiên. r-index (Gagie, Navarro & Prezza, SODA 2018 / JACM 2020) biến quan sát đó thành chính cấu trúc: mọi thứ lưu trữ đều tỉ lệ với r (số run của BWT(T$)), không tham số chỉnh. Ba mảnh, mỗi mảnh O(r): **BWT nén theo run** kèm danh sách run theo từng ký tự để `Occ(c, i)` là một lần bisect O(log r) thay vì checkpoint + quét; **toehold backward search** — chỉ lấy mẫu SA tại hàng đầu/cuối mỗi run (2r giá trị) và duy trì SA[lo], SA[hi] cùng khoảng hàng: mở rộng pattern bằng ký tự c, nếu BWT[lo]==c thì toehold mới là SA[lo]−1, ngược lại c đầu tiên sau lo mở đầu một run nên SA của nó đã được lấy mẫu — biết ngay một vị trí occurrence khi có khoảng, không đi LF, không đánh đổi `sa_step`; **liệt kê bằng hàm phi** — occurrence còn lại là SA[lo+1], SA[lo+2], … và hàm successor ψ(p)=SA[ISA[p]+1] thỏa ψ(p)=ψ(p−1)+1 mỗi khi hàng ISA[p] không phải biên run, nên ψ(p) suy ra từ predecessor của p trong r khóa mẫu {SA[j] : j kết thúc một run}: một bisect cho mỗi occurrence, locate tốn O(|pattern| log r + occ log r) bất kể occurrence cách nhau xa cỡ nào trong text. Text không được giữ, BWT đầy đủ cũng không: `reconstruct()` mở run rồi đi LF, O(n log r). Lưu trữ đóng gói `array('I')` (~36 byte/run) thay vì list int Python (~75 byte/run đo thật).

```python
from algo_playground import RIndex
idx = RIndex("banana")
idx.count_occurrences("ana")       # 2
idx.find_occurrences("ana")        # [1, 3] — toehold + một bước phi
idx.bwt_runs                       # r: kích thước index tỉ lệ với số này
idx.index_size_bytes()             # ~36 byte/run, không theo n
```

### Benchmark (tái lập: `python benchmarks/bench_r_index.py`)

Cùng 5 hình dạng text với bench FM-index, n=50.000, FM mặc định occ=128/sa=32, checksum khớp mọi cách:

| Văn bản | r dựng | r KiB | runs | FM KiB | FM/r | byte/run |
|---|---:|---:|---:|---:|---:|---:|
| Văn bản (từ Zipf) | 432,0 ms | 745,3 | 20.991 | 166,7 | 0,2× | 36 |
| DNA ngẫu nhiên (4) | 331,7 ms | 1.314,7 | 37.346 | 129,2 | 0,1× | 36 |
| Lặp chu kỳ + nhiễu 1% | 571,1 ms | 56,2 | 1.384 | 168,3 | 3,0× | 42 |
| Fibonacci word | 813,2 ms | 1,7 | 12 | 125,9 | 75,3× | 143 |
| `'a' * n` | 726,9 ms | 1,1 | 2 | 124,3 | 115,3× | 552 |

Đếm 5.000 pattern: văn bản r 109,5 vs FM 35,0 ms; DNA r 303,6 vs 95,2; lặp+nhiễu r 169,6 vs 61,6. Locate pattern ngắn nhiều occurrence: văn bản |p|=6, 7.977 occurrence — r 13,3 vs FM 89,9 ms; lặp+nhiễu |p|=8, 186.004 occurrence — r 170,0 vs 1.845,0; Fibonacci |p|=10, 992.382 occurrence — r 515,3 vs 9.494,0. Cực đoan `'aaa'` trong `'a'*50.000` (49.998 occurrence): r 14,6 ms từ index 1.104 byte, FM 442,8 ms từ 124,3 KiB.

Đọc số liệu cho đúng:

- **r-index chỉ thắng kích thước khi text thật sự lặp**: Fibonacci nhỏ hơn FM 75×, lặp+nhiễu 3×, nhưng văn bản Zipf (r/n ≈ 42%) to hơn FM 4,5× và DNA ngẫu nhiên (r/n ≈ 75%) to hơn 10×. Điểm hòa vốn trong Python nằm quanh r/n ≈ 7% (36 byte/run so với ~2,6 byte/hàng của FM) — hằng số cài đặt quyết định ngưỡng, không phải lý thuyết O(r). Đây là lý do r-index sống trong thế giới pangenome/collection lặp, không thay FM-index cho text thường.
- **Locate là nơi phi thắng tuyệt đối**: mỗi occurrence thêm đúng một bisect, trong khi FM trả trung bình ~sa_step/2 bước LF kèm rank — nhanh hơn 7× (văn bản) tới 30× (`'a'*n`), và khoảng cách càng lớn khi occurrence càng nhiều. FM muốn locate nhanh phải lấy mẫu dày (sa_step nhỏ) và trả bằng kích thước; r-index không có núm đó để vặn.
- **Đếm thì thua FM ~3×**: rank bằng bisect Python trên danh sách run không đua được `bytes.count` chạy ở C của FM. Đổi lại không checkpoint, không tham số — kích thước và tốc độ đều là hàm của r, đọc được ngay từ `bwt_runs`.

## v0.24.0 — Fibonacci heap: lời hứa sách giáo khoa gặp CPython

Fibonacci heap (Fredman & Tarjan 1987) là cấu trúc làm Dijkstra/Prim đạt O(E + V log V) trên giấy: `push`/`meld`/`decrease_key` đều O(1) khấu hao, chỉ `pop_min` là O(log n). Mẹo: chèn không dọn dẹp (ném node vào root list, consolidate để dành tới `pop_min`), giảm khóa thì **cắt** node lên gốc thay vì sift-up, và một node chỉ được mất một con trước khi chính nó bị cắt (bit `marked`, cắt dây chuyền) — luật đó giữ cây con của node bậc d có ít nhất F_{d+2} node nên bậc tối đa O(log_phi n). `validate()` kiểm cả hai bất biến đó. Đây là món nợ ghi trong lộ trình từ v0.5.0 ("Fibonacci heap thực tế để sau").

```python
from algo_playground import FibonacciHeap

h = FibonacciHeap()
node = h.push(10, "a")
h.push(3, "b")
h.decrease_key(node, 1)   # cắt lên gốc nếu cần, O(1) khấu hao
h.pop_min()               # (1, "a") — consolidate trả nợ tại đây
h.stats                   # cuts / cascading_cuts / links đếm được
```

### Benchmark (tái lập: `python benchmarks/bench_fibonacci_heap.py`)

Đối thủ: `heapq` (heap nhị phân chạy ở C, decrease-key mô phỏng bằng lazy deletion — mỗi lần giảm khóa là một push mới) và indexed binary heap Python thuần (decrease-key thật bằng sift-up, nằm trong file benchmark). Trung vị 3–5 lần, seed cố định.

| Kịch bản | Fibonacci | heapq (C) | indexed binary (Python) |
|---|---:|---:|---:|
| push + pop hết 100.000 khóa ngẫu nhiên | 1.941 ms | **167 ms** | 1.125 ms |
| n=20.000, mỗi node decrease 1 lần rồi pop hết | 324 ms | **39 ms** | 161 ms |
| decrease 5 lần/node | 365 ms | **206 ms** | 237 ms |
| decrease 20 lần/node | 434 ms | 781 ms | **390 ms** |
| decrease 100 lần/node (2 triệu decrease) | **873 ms** | 3.199 ms | 1.063 ms |
| decrease 20 lần/node *sau* consolidate (cắt thật: 18.108 cuts, 2.099 cascading) | 469 ms | 880 ms | **406 ms** |
| Dijkstra thưa n=20.000, bậc ~4 (25.850 decrease thật) | 379 ms | **58 ms** | 209 ms |
| Dijkstra dày n=2.000, bậc ~100 (chỉ 7.462/200.000 cạnh thư giãn thành công) | 52 ms | **29 ms** | 38 ms |
| meld 100 heap × 1.000 rồi pop hết | 2.000 ms | **62 ms** (extend+heapify) | — |

Đọc số liệu cho đúng:

- **Trong CPython, Fibonacci heap thua gần như mọi nơi**: push/pop chậm hơn `heapq` ~12×, thậm chí chậm hơn heap nhị phân Python thuần ~1,7×. Danh sách vòng hai chiều + object node + consolidate bằng dict bậc đều là việc Python-level, trong khi `heapq` sift trong C trên list phẳng. Dijkstra — ứng dụng kinh điển nhất — thua cả đồ thị thưa (6,6×) lẫn dày (1,8×), vì số decrease-key *thành công* thực tế rất ít so với số cạnh: đồ thị dày 200.000 cạnh chỉ 7.462 lần thư giãn cải thiện được khoảng cách, không đủ khấu hao chi phí consolidate.
- **Nó chỉ thắng khi decrease-key ngập lụt**: giao nhau với `heapq` lazy nằm giữa 5 và 20 lần decrease/node, và ở 100 lần/node thắng cả indexed binary (873 vs 1.063 ms). Nhưng nhìn vào stats mới thấy phần lớn chiến thắng đó là "gian lận hợp lệ": khi chưa pop lần nào, mọi node đều là gốc nên decrease-key chỉ là ghi lại khóa (`cuts=0` ở mọi R) — O(1) thật nhưng vì chưa có cây nào để cắt. Ép consolidate trước rồi mới decrease (18.108 lần cắt thật) thì ở R=20 nó vẫn thắng `heapq` nhưng thua indexed binary.
- **Meld O(1) đúng như hứa nhưng không cứu được tổng thể**: nối hai root list là vài phép gán con trỏ, nhưng pop hết sau đó vẫn phải consolidate 100.000 node qua đường Python — 2.000 ms so với 62 ms của extend+heapify. Bài học chung với các bản trước (bisect list thắng ordered map, sqrt thắng segment tree): trong CPython, hằng số và "việc chạy ở C" thường quyết định trước tiệm cận; Fibonacci heap là cấu trúc để *hiểu* khấu hao và luật marked, không phải để dùng thay `heapq`.



## v0.25.0 — Pairing heap: bỏ hết máy móc, còn lại một phép link

Pairing heap (Fredman, Sedgewick, Sleator & Tarjan 1986) là đối thủ thực dụng của Fibonacci heap v0.24.0: một cây heap duy nhất, một phép toán duy nhất — **link** hai cây (gốc nhỏ hơn thắng, gốc kia thành con đầu tiên). `push`/`meld` là một link O(1) thật; `pop_min` bỏ gốc rồi ghép các con của nó bằng pairing pass (biến thể **two-pass**: ghép cặp kề trái→phải rồi gấp phải→trái; **multipass**: lặp ghép cặp tới khi còn một cây); `decrease_key` cắt cây con rồi link lại với gốc — không bậc, không bit marked, không cắt dây chuyền. Cái giá nằm ở lý thuyết: decrease-key khấu hao của pairing heap là bài toán mở (cận trên tốt nhất O(2^{2√(log log n)}), cận dưới Ω(log log n) cho chính cấu trúc này) trong khi Fibonacci heap đạt O(1). Benchmark đo xem trong CPython hằng số nhỏ hơn có thắng lý thuyết yếu hơn không.

```python
from algo_playground import PairingHeap

h = PairingHeap()            # hoặc PairingHeap("multipass")
node = h.push(10, "a")
h.push(3, "b")
h.decrease_key(node, 1)      # cắt + link lại nếu vi phạm thứ tự với cha
h.pop_min()                  # (1, "a") — pairing pass ghép các con của gốc
h.stats                      # links / pop_links / cuts / max_children
```

### Benchmark (tái lập: `python benchmarks/bench_pairing_heap.py`)

Đối thủ: Fibonacci heap v0.24.0, `heapq` (C, lazy deletion), indexed binary heap Python thuần. Trung vị 3 lần, seed cố định, cùng lịch decrease dùng chung.

| Kịch bản | pairing two-pass | pairing multipass | Fibonacci | heapq (C) | indexed binary |
|---|---:|---:|---:|---:|---:|
| push + pop hết 100.000 khóa ngẫu nhiên | 1.038 ms | 1.331 ms | 1.916 ms | **148 ms** | 1.055 ms |
| push + pop 100.000 khóa tăng dần (pairing thành sao 99.999 con) | 340 ms | **288 ms** | 567 ms | **79 ms** | 825 ms |
| push + pop 100.000 khóa giảm dần (pairing thành chuỗi) | 212 ms | **172 ms** | 573 ms | **110 ms** | 1.245 ms |
| n=20.000, decrease 5 lần/node rồi pop hết | **186 ms** | 228 ms | 338 ms | 205 ms | 220 ms |
| decrease 20 lần/node | **267 ms** | 313 ms | 419 ms | 784 ms | 381 ms |
| decrease 100 lần/node (2 triệu decrease) | **650 ms** | 720 ms | 845 ms | 3.349 ms | 1.097 ms |
| decrease 20 lần/node *sau* pop đầu (cắt thật) | **296 ms** | 339 ms | 456 ms | 779 ms | 407 ms |
| Dijkstra thưa n=20.000, bậc ~4 (~25,8k decrease thật) | 213 ms | 246 ms | 370 ms | **52 ms** | — |
| Dijkstra dày n=2.000, bậc ~100 (~7,5k decrease thật) | 34 ms | 34 ms | 43 ms | **22 ms** | — |
| meld 100 heap × 1.000 rồi pop hết | 1.046 ms | 1.341 ms | 1.979 ms | **58 ms** (extend+heapify) | — |
| delete ngẫu nhiên 25.000/50.000 node rồi pop hết | **272 ms** | 323 ms | 593 ms | — | — |

Đọc số liệu cho đúng:

- **Pairing thắng Fibonacci ở mọi kịch bản đo được, 1,3–2,7×** — kể cả decrease-key ngập lụt, nơi lý thuyết của nó yếu nhất. Cơ chế nhìn thấy trong stats: pairing làm *nhiều* link hơn Fibonacci (push/pop ngẫu nhiên 2,05 triệu vs 1,41 triệu link) nhưng mỗi link chỉ là vài phép gán con trỏ, trong khi Fibonacci trả thêm danh sách vòng hai chiều, dict bậc khi consolidate và bit marked. Và phần lớn decrease-key không hề cắt: R=100 có 2 triệu decrease nhưng chỉ 46.051 lần cắt (2,3%) vì cha thường đã nhỏ hơn khóa mới — decrease-key thực tế chủ yếu là một phép so sánh với cha, đúng chỗ pairing rẻ nhất. Fibonacci ở cùng kịch bản có cuts=0 (mọi node là gốc chưa consolidate) mà vẫn chậm hơn: chi phí nằm ở consolidate lúc pop, không nằm ở decrease.
- **Two-pass thắng multipass trừ dữ liệu đã sắp xếp**: ngẫu nhiên/decreasing-flood/delete two-pass nhanh hơn 10–28%; tăng dần/giảm dần multipass thắng ~15–19% (ít link hơn hẳn ở ca sao: 322k vs 432k). Mặc định two-pass là lựa chọn đúng cho dữ liệu không biết trước.
- **Nhưng `heapq` vẫn thắng việc thường**: push/pop ngẫu nhiên nhanh hơn pairing ~7×, Dijkstra thưa ~4×, dày ~1,5×. Pairing chỉ vượt `heapq` khi decrease-key đủ dày (từ ~5 lần/node, sớm hơn Fibonacci) và vượt indexed binary từ ~20 lần/node — hoặc khi cần delete/meld thật, thứ `heapq` không có. Hình dạng cây cũng đọc được từ stats: khóa ngẫu nhiên gốc có tới 95.732 con (gần như sao — node nhỏ nhất chèn sớm giữ gần hết), nên pop đầu tiên ghép ~96k cây con; đó là lý do push/pop ngẫu nhiên là ca pairing tệ nhất tương đối.

## v0.26.0 — Echo đa agent: thêm agent, thêm sai (nếu cộng dồn ngây thơ)

Mô phỏng cơ chế của "More Agents, More Echo" (arXiv:2612.24280, 2026-12-15): nhiều agent cùng đọc một bằng chứng chung rồi báo cáo lại, bộ tổng hợp cộng mọi lần nhắc sẽ tính bằng chứng đó nhiều lần — hệ đông hơn mà *tệ đi*. Thuốc trong paper là fingerprint 8 byte khử trùng fact trước khi cộng (tác giả báo cáo 30,0% → 93,8% trên một cấu hình Gemma; số liệu của họ, chưa tái lập ở đây — module này mô phỏng cơ chế, không phải kết quả LLM). Mỗi `Fact` có hướng ±1 và trọng số log-odds; `aggregate` hỗ trợ `naive` (cộng mọi lần nhắc), `dedup` (mỗi fingerprint 64-bit tính một lần), `origin` (khử trùng theo nguồn gốc), `sqrt`/`cap` (giảm chấn số lần lặp).

```python
from algo_playground import Fact, aggregate, simulate_hidden_profile

shared = Fact("tin-chung", -1, 0.9)          # bằng chứng chung gây hiểu lầm
reports = [[shared, Fact(f"rieng-{a}", 1, 0.5)] for a in range(5)]
aggregate(reports, "naive").label   # -1: echo thắng 5 lần nhắc
aggregate(reports, "dedup").label   # +1: fact chung chỉ tính một lần
simulate_hidden_profile(17)         # accuracy/Brier theo từng method
```

### Benchmark (tái lập: `python benchmarks/bench_multi_agent_echo.py`)

Hidden-profile: 1 fact chung sai (trọng số 0,9) mọi agent đều thấy + mỗi agent 3 fact riêng (trọng số 0,5, đúng hướng 70%). 4.000 lượt mỗi mốc, seed cố định.

| Số agent | naive | sqrt | cap=2 | dedup (fingerprint) |
|---:|---:|---:|---:|---:|
| 1 | 34,77% | 34,77% | 34,77% | 34,77% |
| 3 | 20,12% | 46,48% | 46,48% | 72,60% |
| 5 | 12,55% | 72,00% | 72,00% | 86,72% |
| 9 | 14,77% | 84,12% | 91,95% | 96,35% |
| 17 | 7,10% | 96,65% | 99,25% | **99,65%** |
| 25 | 1,85% | 99,25% | 99,90% | **99,90%** |

Đọc số liệu cho đúng:

- **Naive là method duy nhất tệ đi khi thêm agent** (34,8% → 1,9%): mỗi agent mới mang theo một bản sao nữa của fact chung sai, trong khi fact riêng đúng chỉ thắng theo kỳ vọng. Đây là echo thuần túy — không agent nào "ngu đi", chỉ bộ tổng hợp đếm trùng.
- **Giảm chấn chỉ trì hoãn, không chữa**: `sqrt`/`cap` cuối cùng cũng về ~99% vì fact riêng tích lũy tuyến tính còn echo bị nén dưới tuyến tính, nhưng ở mọi mốc chúng đều thua dedup rõ (9 agent: 84–92% vs 96%). Khử trùng hẳn mới là phép toán đúng khi lần nhắc lại không mang thông tin mới.
- **Echo đúng cũng hại**: fact chung đúng 80% thì naive accuracy đứng yên ~82% bất kể số agent và Brier *xấu đi* theo số agent (0,120 → 0,175 ở 17 agent) — echo mua sự quá tự tin, không mua độ đúng. Dedup cùng ca đạt 99,9% accuracy, Brier 0,001.
- **Fingerprint gần như miễn phí, paraphrase mới là lỗ hổng**: 16 bit đã chỉ mất 0,68% fact phân biệt ở 1.000 fact do va chạm, 32/64 bit không mất fact nào đo được — nên 8 byte của paper là thừa thãi an toàn. Nhưng cùng một nguồn diễn đạt lại bằng id khác thì fingerprint coi là hai fact độc lập (test chứng minh dedup chọn sai, `origin` chọn đúng): khử trùng theo *danh tính bề mặt* không bắt được echo đã qua paraphrase, cần danh tính nguồn gốc.

## v0.27.0 — Lượng tử hóa ngân sách digit CSD (mô phỏng arXiv:2612.20748)

Trên chip hardwired, một trọng số không tốn "8 bit" mà tốn **số phép dịch-cộng** bằng số digit khác 0 trong biểu diễn *canonical signed digit* (CSD: digit ∈ {-1,0,+1}, không hai digit khác 0 kề nhau; 127 = 128−1 chỉ 2 digit). Paper "Digit-Budget Quantization" (2026-12-13) đưa số digit vào vòng lặp GPTQ với núm λ đánh đổi chính xác lấy silicon, báo cáo giảm 26–27% digit int8 với perplexity tăng rất ít (số liệu tác giả công bố). Ở đây cài bản thu nhỏ độc lập từng trọng số: chọn mức nguyên q tối thiểu hóa `(w − q·scale)² + λ·digits(q)·scale²`, scale đối xứng theo từng hàng; thêm biến thể trọng số độ nhạy cột (xấp xỉ đường chéo Hessian). **Chưa** có bù sai số GPTQ như paper.

```python
from algo_playground import quantize_digit_budget, metrics, csd_weight

csd_weight(127)                       # 2  (128 - 1)
res = quantize_digit_budget(weights, lam=3.0)
metrics(weights, res).digits_per_weight
```

### Benchmark (tái lập: `python benchmarks/bench_csd_quant.py`)

Ma trận 128×128 Gaussian + 1% outlier ×6, scale theo từng hàng. relMSE = MSE/mean(w²).

| Phương pháp | relMSE | digit/w | phép cộng/w | zero |
|---|---:|---:|---:|---:|
| int8 (round gần nhất) | 0,017% | 2,209 | 1,227 | 1,8% |
| digit-budget λ=0,5 | 0,025% | 2,046 | 1,072 | 2,6% |
| digit-budget λ=1 | 0,050% | 1,878 | 0,911 | 3,4% |
| digit-budget λ=3 | 0,140% | **1,631 (−26,1%)** | 0,691 | 6,0% |
| digit-budget λ=5 | 0,229% | 1,511 (−31,6%) | 0,587 | 7,6% |
| digit-budget λ=15 | 0,724% | 1,241 (−43,8%) | 0,370 | 12,9% |
| int4 | 5,445% | 0,833 | 0,128 | 29,5% |
| power-of-two | 2,872% | 0,966 | 0,000 | 3,4% |
| ternary {-1,0,1} | 34,462% | 0,561 | 0,000 | 43,9% |

Đọc số liệu cho đúng:

- **CSD tự nó đã là một khoản giảm giá**: int8 thường trung bình 2,209 digit CSD/trọng số so với 2,591 bit 1 nhị phân — silicon shift-add rẻ hơn bộ nhân ngay cả khi không tối ưu gì. λ=3 cắt thêm **26,1% digit** (đúng khoảng 26–27% paper báo cáo) và 43,7% phép cộng, đổi lại relMSE 0,017% → 0,140%: tăng 8 lần theo tỉ lệ nhưng vẫn là sai số tuyệt đối rất nhỏ — đây là chỗ núm λ đáng tiền.
- **Đường cong Pareto dốc ở cuối**: λ=15 giảm 43,8% digit ở relMSE 0,724%, vẫn chính xác hơn power-of-two (2,872%, 0 phép cộng) gấp 4 lần và hơn int4 (5,445%) gấp 7,5 lần — ngân sách digit mua được điểm giữa mà lưới bit cố định không có. Ternary (34,5%) cho thấy cực đoan 1 mức độ lớn là quá tay cho phân phối này.
- **Biết độ nhạy cột thắng tuyệt đối (dominate)**: với độ nhạy log-normal 0,1×–10×, ở λ=0,5 bản biết độ nhạy có *cả* ít digit hơn (1,967 vs 2,046) *lẫn* sai số có trọng số thấp hơn (0,023% vs 0,027%) — phạt đều mọi cột là lãng phí ngân sách digit vào cột không ai quan tâm. Đây là phiên bản đường chéo của lý do paper đặt phạt digit trong GPTQ thay vì round độc lập.
- **Scale theo hàng là bắt buộc**: bản đầu dùng một scale cho cả ma trận, 1% outlier ×6 làm lưới mức thô đi ~6 lần, int4 thành 79% zero — per-channel không phải chi tiết trang trí.


## v0.28.0 — Giải mã suy đoán: kiểm chứng chính xác vs nới lỏng FLy

Speculative decoding: mô hình draft rẻ đề xuất một khối gamma token, mô hình target đắt kiểm chứng cả khối trong **một** lượt forward song song. Hai chế độ kiểm chứng đối đầu nhau ở đây:

- **Lấy mẫu chính xác** (Leviathan et al. 2023; Chen et al. 2023): token draft x được nhận với xác suất `min(1, p(x)/q(x))`; bị từ chối thì lấy mẫu lại từ phân phối dư `norm(max(0, p-q))`; cả khối được nhận thì thêm một token thưởng từ p. Phân phối đầu ra bằng **đúng** p với mọi q — test kiểm chứng bằng liệt kê giải tích trên 300 cặp phân phối, không phải Monte Carlo.
- **Greedy nới lỏng kiểu FLy** (AMD ROCm, 2026-12-15, https://rocm.blogs.amd.com/artificial-intelligence/FLy_on_LLM/README.html — hãng báo throughput tăng tối đa 18% trên MoE frontier, số liệu hãng công bố, chưa tái lập ở đây): token lệch argmax của target ở vùng entropy cao được *tạm* chấp nhận, chỉ rollback khi lệch thứ hai xuất hiện trong cửa sổ W. Nhanh hơn, nhưng đầu ra không còn bằng target — benchmark đo cái giá đó. (Liên quan: SoloSpec, arXiv:2612.23239 — draft bằng chính target tắt/mở LoRA, chưa mô phỏng.)

```python
from algo_playground import acceptance_rate, expected_tokens_per_round
from algo_playground import make_noisy_context_model, simulate_greedy_fn

alpha = acceptance_rate(p, q)                 # = 1 - TV(p, q)
expected_tokens_per_round(alpha, gamma=8)     # (1-alpha^9)/(1-alpha)
target_fn, draft_fn = make_noisy_context_model(32, 0.8, 0.7, 0.7, seed=0)
simulate_greedy_fn(target_fn, draft_fn, 0, 600, gamma=8,
                   fly_window=4, fly_entropy_threshold=0.5)
```

### Benchmark (tái lập: `python benchmarks/bench_speculative.py`)

Lấy mẫu i.i.d. vocab 64, draft = target nhiễu logit sigma, chi phí draft giả định 0,1 forward target/token. Token/vòng đo (lý thuyết) và tăng tốc so với tự hồi quy:

| sigma | alpha | gamma=1 | gamma=4 | gamma=8 | gamma=16 |
|---:|---:|---|---|---|---|
| 0,00 | 1,000 | 2,00 (2,00) 1,82× | 5,00 (5,00) 3,57× | 9,00 (9,00) 5,00× | 17,00 (17,00) **6,54×** |
| 0,25 | 0,893 | 1,89 (1,89) 1,72× | 4,07 (4,04) 2,91× | 5,99 (5,98) **3,33×** | 8,02 (8,00) 3,08× |
| 0,50 | 0,790 | 1,79 (1,79) 1,63× | 3,32 (3,30) **2,37×** | 4,20 (4,19) 2,34× | 4,70 (4,67) 1,81× |
| 1,00 | 0,583 | 1,58 (1,58) 1,43× | 2,26 (2,24) **1,61×** | 2,42 (2,38) 1,34× | 2,41 (2,40) 0,93× |
| 1,50 | 0,401 | 1,39 (1,40) **1,26×** | 1,63 (1,65) 1,17× | 1,67 (1,67) 0,93× | 1,66 (1,67) 0,64× |
| 2,00 | 0,261 | 1,26 (1,26) **1,15×** | 1,35 (1,35) 0,97× | 1,36 (1,35) 0,76× | 1,35 (1,35) 0,52× |

Greedy trên mô hình ngữ cảnh nhiễu (phân phối target phụ thuộc token trước + vị trí, vocab 32, gamma=8, 600 token, trung bình 8 mô hình). `off` = % token lệch argmax target; regret = `log p(argmax) - log p(token phát ra)` trung bình (nats). Hai lát cắt tiêu biểu (bảng đầy đủ khi chạy benchmark):

| Cấu hình | T=0,5 sigma=0,7 tok/vòng | off | regret | T=0,8 sigma=1,2 tok/vòng | off | regret |
|---|---:|---:|---:|---:|---:|---:|
| Chính xác | 3,21 (1,78×) | 0,00% | 0,0000 | 1,63 (0,91×) | 0,00% | 0,0000 |
| FLy W=1, ngưỡng 0,5 | 6,03 (3,35×) | 14,65% | 0,0873 | 3,08 (1,71×) | 18,96% | 0,2059 |
| FLy W=2, ngưỡng 0,5 | 5,24 (2,91×) | 10,12% | 0,0643 | 2,23 (1,24×) | 8,23% | 0,0863 |
| FLy W=4, ngưỡng 0,5 | 4,29 (2,38×) | 6,56% | 0,0404 | 1,75 (0,97×) | 1,60% | 0,0175 |
| FLy W=8, ngưỡng 0,5 | 3,89 (2,16×) | 4,02% | 0,0245 | 1,66 (0,92×) | 0,33% | 0,0038 |
| FLy W=4, ngưỡng 0,7 | 3,29 (1,83×) | 1,35% | 0,0082 | 1,72 (0,96×) | 1,27% | 0,0127 |

Đọc số liệu cho đúng:

- **Alpha quyết định tất cả, và lý thuyết khớp đo**: token/vòng đo lệch công thức `(1-alpha^(gamma+1))/(1-alpha)` tối đa ~0,04 ở mọi ô. Draft tệ (sigma=1,5, TV(p,q)=0,566) vẫn cho đầu ra là p: TV(tần suất đầu ra, p)=0,0125 sau 20.000 vòng — kiểm chứng chính xác mua *tốc độ bằng chất lượng draft*, không mua bằng độ trung thực.
- **Gamma tối ưu co lại khi draft tệ đi, và đoán dài với draft tệ thì chậm hơn cả tự hồi quy**: alpha=0,893 gamma tốt nhất là 8; alpha=0,583 là 4; alpha≤0,40 là 1. Ở alpha≤0,58, gamma=16 cho tăng tốc <1× dù token/vòng vẫn >2 — token draft bị từ chối vẫn tốn compute. Đây là lý do hệ thật chỉnh gamma theo tỉ lệ chấp nhận đo được thay vì cố định.
- **FLy mua tốc độ bằng lệch argmax, cửa sổ W là núm giá**: T=0,5, W=4 cho +34% token/vòng so chính xác (3,21→4,29) ở 6,56% token lệch, regret 0,040 nats; W=1 cho +88% nhưng lệch 14,65%. Rollback hoạt động thật: lệch vĩnh viễn/chuỗi giảm 88,1 (W=1) → 24,2 (W=8) ở cùng lát cắt. Ngay cả W=8 (=gamma) vẫn lệch 4,02% vì lệch tạm ở cuối khối không còn vị trí nào để lộ lệch thứ hai — trong mô phỏng này cửa sổ không kéo qua biên vòng (đơn giản hóa đã ghi rõ; hệ thật có thể mang trạng thái qua vòng).
- **Cổng entropy chỉ phân biệt được ở nhiệt độ trung gian**: T=0,5 ngưỡng 0,7 lọc gần hết (W=4 chỉ còn 3,29 tok/vòng, lệch 1,35% — gần như chính xác, mất gần hết lợi ích); T=1,2 ngưỡng 0,5 và 0,7 cho kết quả *giống hệt nhau* vì entropy chuẩn hóa gần như luôn trên 0,7. Ngưỡng entropy cố định không tự thích ứng theo chế độ phân phối.
- **Greedy chính xác cũng có thể thua tự hồi quy**: draft tệ (T=0,8, sigma=1,2) kiểm chứng chính xác chỉ 0,91× — FLy W=2 cứu lên 1,24× nhưng phải trả 8,23% token lệch. Không có cấu hình nào vừa nhanh vừa trung thực tuyệt đối khi draft tệ; chọn điểm trên đường Pareto là quyết định sản phẩm, không phải thuật toán.

Giới hạn mô phỏng: phân phối tổng hợp (draft = target nhiễu logit, không có draft model học thật), chi phí draft tuyến tính theo token, cửa sổ FLy không qua biên vòng, chưa mô phỏng cây draft (tree attention) hay draft tự thân kiểu SoloSpec.


## v0.29.0 — Độ dài chunk hành động thích ứng (mô phỏng WM-Horizon)

Policy robot thường sinh một **chunk** gồm H hành động rồi thực thi open-loop cả chunk mới quan sát lại: chunk dài tiết kiệm số lần gọi policy (đắt) nhưng mù trước nhiễu/gió xuất hiện giữa chừng, chunk ngắn phản ứng nhanh nhưng gọi policy liên tục. WM-Horizon (arXiv:2612.24268v1, 2026-12-15, https://arxiv.org/abs/2612.24268v1) để robot tự dừng chunk sớm bằng tín hiệu nội bộ (log-ratio attention token đã quan sát vs tưởng tượng), không huấn luyện thêm; tác giả báo cáo RoboTwin 80,53% → 89,22% và giảm 29,5% số lần gọi policy so Fixed-16 (số liệu tác giả công bố, chưa tái lập ở đây).

Mô phỏng rút cơ chế về dạng đo được: agent 2D đi 3,0 đơn vị tới đích (bước 0,1, tối đa 60 bước), kế hoạch là đường thẳng chốt lúc gọi policy, nhiễu gồm Gaussian + cơn gió kéo dài 6 bước + trượt. Tín hiệu lệch = khoảng cách vị trí thật vs vị trí tưởng tượng trong kế hoạch, cộng nhiễu đo và hệ số hiệu chuẩn. Toàn bộ dòng nhiễu sinh trước (**common random numbers**) nên mọi policy đối đầu trên cùng một môi trường. Đối chứng: chunk cố định 1/2/4/8/16 và oracle dùng độ lệch thật không nhiễu.

```python
from algo_playground import EpisodeConfig, HorizonPolicy, simulate_horizon

storm = EpisodeConfig(noise_sigma=0.02, gust_prob=0.08,
                      gust_magnitude=0.09, slip_prob=0.05)
simulate_horizon(storm, HorizonPolicy("adaptive", threshold=0.15,
                                      signal_noise=0.02), episodes=400)
simulate_horizon(storm, HorizonPolicy("fixed", chunk=16), episodes=400)
```

### Benchmark (tái lập: `python benchmarks/bench_action_horizon.py`)

400 episode/ô, cùng tập môi trường (seed=1). Thích ứng dùng nhiễu đo sigma=0,02, trần chunk 16.

| Môi trường | fixed-1 | fixed-4 | fixed-8 | fixed-16 | adaptive t=0,10 | adaptive t=0,15 | oracle t=0,10 |
|---|---|---|---|---|---|---|---|
| calm | 100% · 29,75 gọi | 100% · 7,99 | 100% · 4,00 | 100% · 2,06 | 100% · 2,24 | 100% · 2,06 | 100% · 2,10 |
| gusty | 100% · 30,58 | 100% · 8,24 | 100% · 4,49 | 97,2% · 2,71 | 100% · 4,59 | 100% · 3,67 | 100% · 4,44 |
| storm | 100% · 33,15 | 99,2% · 9,02 | 95,8% · 5,23 | 77,2% · 3,33 | 99,8% · 9,50 | 99,8% · 6,96 | 99,8% · 9,17 |

Quét ngưỡng (storm): t=0,02 → 100% ở 25,07 lần gọi; t=0,15 → 99,8% ở 6,96; t=0,30 → 89,5% ở 4,69; t=0,50 → 87,0% ở 3,79. Chất lượng tín hiệu (storm, t=0,10): nhiễu đo sigma 0 → 0,4 làm lần gọi 9,17 → 16,80 nhưng thành công giữ 99,8%; hệ số hiệu chuẩn scale 1,0 → 0,15 làm thành công 99,8% → 84,8% (lần gọi 9,50 → 3,61).

Đọc số liệu cho đúng:

- **Thích ứng thắng Pareto đúng chỗ chunk cố định phải chọn phe**: storm, adaptive t=0,15 đạt 99,8% với 6,96 lần gọi — thành công hơn fixed-4 (99,2%) mà gọi ít hơn (9,02), và xa fixed-16 sụp 77,2%. Gusty, t=0,15 giữ 100% ở 3,67 lần gọi, ít hơn fixed-8 (4,49) cùng 100%. Cơ chế không phải "chunk ngắn hơn" mà "chunk ngắn đúng lúc có gió, dài lúc yên".
- **Môi trường yên thì thích ứng thoái hóa thành chunk dài, gần như miễn phí**: calm, t=0,15 trùng fixed-16 (2,06 lần gọi, 100%); t=0,10 chỉ tốn thêm 0,18 lần gọi vì báo động giả. Ngưỡng chọn cho storm không phạt môi trường calm — đây là tính chất làm cơ chế đáng triển khai.
- **Hai hướng hỏng của tín hiệu không đối xứng**: nhiễu đo đối xứng chủ yếu gây báo động giả (độ lệch thật thường dưới ngưỡng nên nhiễu đẩy qua ngưỡng nhiều hơn kéo xuống) — tốn lần gọi, không mất thành công, tức fail-safe. Tín hiệu *báo thiếu* (scale < 1, hiệu chuẩn lệch) mới nguy hiểm: scale=0,3 còn 94,2%, scale=0,15 còn 84,8% mà số lần gọi trông "tiết kiệm" hơn — hỏng lặng lẽ. Kiểm chứng tín hiệu dừng chunk phải đo hiệu chuẩn, không chỉ độ nhiễu.
- **Ngưỡng có vùng phẳng rộng rồi vách**: storm, t từ 0,05–0,15 thành công 99,8–100% trong khi lần gọi giảm 16,90 → 6,96; qua t=0,20 bắt đầu trả giá (98,5%), t=0,30 sụp 89,5%. Chọn ngưỡng ở cuối vùng phẳng (0,15) là điểm ngọt; oracle t=0,10 (9,17 gọi) cho thấy tín hiệu nhiễu 0,02 chỉ tốn thêm 0,33 lần gọi so tín hiệu hoàn hảo cùng ngưỡng.

Giới hạn mô phỏng: kế hoạch đường thẳng tới đích điểm (không vật cản, không động học robot thật), tín hiệu lệch là proxy hình học chứ không phải attention thật, chi phí quan sát tín hiệu giả định bằng 0, một đích cố định. Kết luận chuyển giao được là hình dạng trade-off và bất đối xứng hỏng tín hiệu, không phải con số tuyệt đối.


## v0.30.0 — Bộ nhớ ngữ cảnh phân tầng (mô phỏng SpillKV)

Ngữ cảnh dài làm KV cache trên GPU phình tuyến tính theo độ dài dòng. SpillKV (arXiv:2612.24831v1, nộp 2026-12-15, https://arxiv.org/abs/2612.24831v1) chia bộ nhớ thành 4 tầng — L0 token gần nhất, L1 tóm tắt hồi quy cố định, L2 đoạn nguyên văn chọn lọc, L3 toàn văn ở host — và huấn luyện mô hình *nhận biết* thông tin còn/mờ/đã tràn để đọc lại đoạn L3 khi cần; tác giả báo cáo recall 4M token 8/9 boundary-exact và LongMemEval 20,5 → 45,3 với KV ≤ 768 (số liệu tác giả công bố, chưa tái lập ở đây).

Mô phỏng rút cơ chế về dạng đo được: dòng fact (khóa → giá trị, bị ghi đè) theo epoch chủ đề dịch chuyển, kèm khóa hiếm xuất hiện một lần và *cập nhật lặng lẽ* (khóa cũ nhận giá trị mới với salience rất thấp). Fact rời L0 tranh slot tóm tắt L1 theo salience — cập nhật lặng lẽ thua slot cũ nên tóm tắt trả lời **stale** — và tranh chỗ segment nguyên văn L2 theo chính sách (salience/recency/random/FIFO). L3 giữ toàn văn; hệ thống chỉ fetch khi nhận biết đáp án trên GPU thiếu/cũ, với xác suất `awareness` (và `false_fetch` cho fetch thừa). Truy vấn cuối dòng chia 4 loại: recent, old_salient, old_ordinary, rare.

```python
from algo_playground import TieredMemory, generate_stream, latest_truth, run_queries

segments = generate_stream(1000, seed=1)
memory = TieredMemory(awareness=0.9)   # L0=4, L1=128 slot, L2=16 segment
for segment in segments:
    memory.ingest(segment)
memory.gpu_tokens        # 3584, không tăng theo độ dài dòng
memory.query(key)        # QueryResult(value, source, fetched, tokens_reloaded)
```

### Benchmark (tái lập: `python benchmarks/bench_spill_kv.py`)

Dòng 1.000 segment × 8 fact (2.742 khóa), cùng một dòng cho mọi cấu hình. Trần GPU mặc định 3.584 token so ngữ cảnh đầy đủ 128.000 token.

Ngân sách GPU bằng nhau (3.584 token), không fetch L3 — exact / stale:

| Cấu hình | recent | old_salient | old_ordinary | rare |
|---|---|---|---|---|
| sliding thuần (L0=28) | 100% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| summary thuần (L1=384 slot) | 100% / 0% | **63,5% / 36,5%** | 0% / 0% | 0% / 0% |
| spill L0+L1+L2 | 100% / 0% | 22,8% / 16,4% | 0% / 7,4% | 1,2% / 0% |

Quét awareness (cấu hình spill): exact old_salient/old_ordinary/rare đi 22,8/0/1,2% (awareness 0) → 63,0/48,3/49,8% (0,5) → 91,0/89,3/90,2% (0,9) → 100% (1,0), với fetch/truy vấn 0,77/1,00/0,99 ở awareness 1. Kích thước L1 (không L2, old_salient): 32 slot exact 6,9%/stale 1,6%/miss 91,5%; 128 slot 22,8/9,5/67,7; 384 slot 63,5/36,5/0; 1.024 slot y hệt 384. Chính sách L2: recency cùng exact với salience nhưng stale old_salient 9,5% vs 16,4%; random exact nhỉnh hơn (24,3% old_salient, 2,0% rare). Độ dài dòng 250 → 4.000 segment: GPU giữ 3.584 token (đầy đủ 32.000 → 512.000), exact old_salient ở awareness 0,9 đi 98,0% → 90,0% còn fetch/truy vấn 0,16 → 0,85.

Đọc số liệu cho đúng:

- **Awareness là đòn bẩy chính, tầng bộ nhớ chỉ là cache**: exact ≈ exact-trên-GPU + awareness × phần còn lại. Không nhận biết thì mọi cấu hình đều mù với fact cũ thường/hiếm (0–1,2%); awareness 0,9 kéo mọi loại truy vấn lên ~90% ở cùng trần GPU. Đây đúng là luận điểm của SpillKV — học *biết mình không biết* quan trọng hơn nén thêm.
- **Tóm tắt lớn hơn biến miss thành stale, không chỉ thành exact**: L1 128 → 384 slot, miss old_salient 67,7% → 0% nhưng exact chỉ 22,8% → 63,5% còn stale 9,5% → 36,5%; slot thêm nữa (1.024) không đổi gì vì phần còn lại toàn khóa đã bị cập nhật lặng lẽ — tóm tắt nhớ bản cũ *tự tin hơn*. Không có cơ chế nhận biết/fetch, tăng dung lượng tóm tắt có thể làm hệ thống sai chắc chắn hơn thay vì đúng hơn.
- **Ở ngân sách bằng nhau, slot tóm tắt thắng segment nguyên văn cho recall fact**: summary thuần 63,5% exact old_salient vs spill 22,8%, vì slot tốn 8 token/fact còn segment 128 token/8 fact và phần lớn fact trong segment giữ lại không được hỏi. L2 nguyên văn chỉ thắng ở rare (1,2% vs 0%) và trả giá stale ở old_ordinary (7,4% — segment cũ giữ bản đã bị ghi đè). Giá trị thật của L2 nằm ở giữ nguyên văn ngữ cảnh (trích dẫn, định dạng), thứ mô hình fact-recall này không đo — ghi rõ thay vì kết luận L2 vô ích.
- **GPU O(1) không miễn phí, hóa đơn chuyển sang fetch**: dòng dài gấp 16, GPU không đổi nhưng fetch/truy vấn old_salient tăng 0,16 → 0,85 vì độ phủ tóm tắt loãng dần theo số epoch. Fetch thừa (false_fetch 0,2) không đổi exact nhưng tốn 0,17 fetch/truy vấn ngay cả với truy vấn recent — awareness cần hiệu chuẩn cả hai phía: bỏ sót tốn recall, báo động giả tốn băng thông.

Giới hạn mô phỏng: salience biết trước khi nén (ngoài đời là tín hiệu học được và có thể sai), L3 có index khóa → segment mới nhất nên một fetch là đủ (ngoài đời phải tìm đoạn), awareness là xác suất độc lập mỗi truy vấn chứ không phải trạng thái học được, và đáp án chỉ là giá trị fact chứ không phải sinh văn bản. Kết luận chuyển giao được là hình dạng trade-off: awareness > dung lượng, và stale là chế độ hỏng riêng phải đo tách khỏi miss.


## v0.31.0 — Bộ nhớ liên kết kích thước cố định: xóa chọn lọc (mô phỏng Delta-Softmax)

Nối tiếp v0.30.0 (bộ nhớ phân tầng): nếu trạng thái attention *không được* phình theo độ dài dòng thì ghi đè và fact bền vững sống chung thế nào? Delta-Softmax Attention (arXiv:2612.20844v2, nộp 2026-12-13, v2 2026-12-15, https://arxiv.org/abs/2612.20844v2) dùng kernel cosine có ngưỡng giữ fact bền vững + xóa chọn lọc theo khóa/trang bị ghi đè, bộ nhớ không đổi; tác giả báo cáo thích ứng Qwen3.5-9B bằng 0,38% tham số, LongBench v2 54,87 vs 53,28% bộ nhớ đầy trong pool 2.048 MB, trạng thái 262K token giảm 12,0× (số liệu tác giả công bố, chưa tái lập ở đây).

Mô phỏng rút về bộ nhớ liên kết đo chính xác được: dòng ghi khóa → giá trị ±1, khóa là vector đơn vị trong R^64, ~25% khóa có "anh em" twin cosine ~0,94 mang giá trị trái dấu, ~35% khóa sớm bị ghi đè trái dấu giữa dòng. Bốn luật cập nhật cùng trạng thái đúng **64 số thực**: `additive` (S += k·v, linear attention thuần), `decay` (S = γS + k·v), `delta` (S += βk(v − k·S): đọc dự đoán hiện tại của chính khóa rồi chỉ ghi sai lệch — xóa chọn lọc đóng góp cũ), `delta_sharp` (delta trên khóa làm sắc φ(k) = sign(k)|k|^p chuẩn hóa, kernel cosine có ngưỡng mềm). Đối chứng rời rạc `SlotMemory` giữ khóa tường minh, ghi đè khi cosine ≥ τ (tốn slots×65 số thực, không cùng ngân sách — chỉ để thấy trần của xóa chọn lọc rời rạc).

```python
from algo_playground import MatrixMemory, generate_fact_stream, evaluate_delta_memory

stream = generate_fact_stream(n_keys=64, dim=64, seed=1)
memory = MatrixMemory(64, rule="delta_sharp", beta=0.5, power=5.0)
report = evaluate_delta_memory(memory, stream)
report.overall, report.accuracy  # theo loại: persistent/overwritten/twin/recent
memory.state_floats              # 64, không tăng theo độ dài dòng
```

### Benchmark (tái lập: `python benchmarks/bench_delta_memory.py`)

Trung bình 10 seed, 64 khóa, dim 64. Độ chính xác dấu đáp án theo loại truy vấn:

| Cấu hình | tổng | persistent | overwritten | twin | recent |
|---|---:|---:|---:|---:|---:|
| additive | 74,8% | **92,6%** | 55,7% | 67,4% | 81,1% |
| decay γ=0,99 | 76,4% | 86,4% | 70,2% | 67,8% | 86,7% |
| delta β=1,0 | 73,6% | 70,5% | **87,1%** | 62,3% | 95,6% |
| delta β=0,5 | 76,6% | 82,2% | 80,9% | 65,0% | 93,3% |
| delta_sharp β=0,5 p=5 | **78,8%** | 80,8% | 83,1% | **68,9%** | **95,6%** |
| slot 32 τ=0,99 (2.080 số thực) | 50,0% | 9,3% | 100% | 41,7% | 100% |
| slot 64 τ=0,99 (4.160 số thực) | 100% | 100% | 100% | 100% | 100% |

Quét β (delta thuần): β 0,2 → 1,2 kéo overwritten 71,4% → 87,1% nhưng persistent 89,8% → 70,5%, tổng đỉnh ở β≈0,3 (77,8%). Quét p (β=0,5): p 1 → 8 tổng 76,6% → 79,1%, twin 65,0% → 70,3%. Tải n khóa/dim 64: n=32 delta_sharp 85,9% > additive 81,9%; n=256 (4× dim) additive 66,6% nhỉnh hơn delta_sharp 65,8% — lợi thế xóa chọn lọc teo khi trạng thái quá tải. Filler dùng-một-lần (5 seed): 0 → 1.000 lần ghi đệm kéo additive 76,6% → 55,0%, delta β=0,5 77,2% → **47,8%** (dưới cả ngẫu nhiên ở vài loại), delta_sharp 78,8% → 49,1%. Twin: slot τ=0,9 với twin cosine ~0,94 gộp nhầm anh em (twin 68,0% dù đủ 64 slot), τ=0,99 tách đúng 100%.

Đọc số liệu cho đúng:

- **Cộng dồn không biết ghi đè, delta không biết giữ**: additive overwritten 55,7% ≈ ngẫu nhiên (bản cũ + bản mới triệt tiêu, test dựng tay cho đáp án đúng 0 trên khóa trực giao) nhưng persistent 92,6% tốt nhất — không gì xóa nó. Delta β=1 đảo ngược hồ sơ: overwritten 87,1%, persistent 70,5%, vì mỗi lần ghi sau cũng xóa thành phần tương quan của fact cũ. Đây là trade-off trung tâm mà kernel ngưỡng + xóa theo trang của Delta-Softmax cố phá.
- **β là núm vặn trade-off, không phải hằng số đúng**: β nhỏ ≈ cộng dồn có sửa nhẹ (giữ bền, ghi đè chậm), β=1 xóa sạch trong một bước trên khóa trực giao nhưng phá fact lân cận nhanh nhất, β>1 tệ mọi mặt. Làm sắc kernel (p=5–8) là cải tiến gần như miễn phí ở tải vừa: cosine khóa độc lập bị đẩy về 0 nên ghi đè ít rò sang fact khác, twin cũng tách tốt hơn.
- **Xóa chọn lọc sợ lũ ghi (write flood) hơn cộng dồn**: filler là khóa mới dùng một lần — với additive nó chỉ là nhiễu quanh tín hiệu bền, với delta mỗi filler là một bước xóa chọn lọc đầy đủ lên thành phần tương quan. Trạng thái cố định + dòng dài vô hạn thì *admission* (ghi cái gì vào) quan trọng ngang luật cập nhật (ghi thế nào) — cùng bài học W-TinyLFU ở v0.3.0, nay ở phía attention state.
- **Slot tường minh là trần đắt**: đủ slot + τ đúng thì 100% mọi loại, nhưng tốn 65× số thực của trạng thái ma trận và τ sai phía dưới cosine twin là gộp nhầm anh em trái dấu thành một fact. Ma trận 64 số thực giữ 64 khóa ở 78,8% — nén có mất mát nhưng rẻ hơn hai bậc.

Giới hạn mô phỏng: giá trị vô hướng ±1 (attention thật có value vector nhiều chiều, dung lượng trạng thái d×d chứ không phải d), khóa ngẫu nhiên không học được, ghi đè chỉ một lần giữa dòng, và φ làm sắc chỉ là proxy của kernel cosine có ngưỡng chứ không phải cài đặt của paper. Kết luận chuyển giao được là hình dạng trade-off: xóa chọn lọc mua overwritten bằng persistent, β/p chỉnh điểm cân bằng, và không có cổng admission thì lũ ghi phá delta trước.


## v0.32.0 — Sparse attention có chứng nhận bound (mô phỏng Canopy)

Sparse attention heuristic (chấm chunk bằng tâm pooled, lấy chunk tốt nhất) nhanh nhưng không ai biết nó bỏ sót bao nhiêu khối lượng. Canopy (arXiv:2612.21620v1, 2026-12-14, https://arxiv.org/abs/2612.21620v1) tổ chức key thành cây chunk thô→mịn, mỗi nút giữ sketch ball (tâm + bán kính) và hộp min/max từng kênh để chặn trên/dưới điểm attention của mọi key trong nút, chỉ mở chunk bound còn lỏng; tác giả báo cáo trần 12,5% token trên RULER-48K hơn DHSA 1,3 điểm nhưng speedup thấp hơn (1,48 vs 1,74×), và chế độ certified cách dense 0,3 điểm nhưng cần tới 94% cặp query–key (số liệu tác giả công bố, chưa tái lập ở đây).

Mô phỏng: key theo cụm (n=4.096, dim 32, 64 cụm, độ tản sigma, key cùng cụm nằm liền nhau như chunk theo vị trí), query hỗn hợp 2 chủ đề, scale=10, lá 16 key. Hai chế độ: `attend_budget` mở nút theo bound trên của điểm từng key (branch-and-bound top-k) tới khi đủ ngân sách; `attend_certified` mở theo bound tổng khối lượng tới khi bound *chứng minh* khối lượng softmax bị bỏ ≤ epsilon (D/Z ≤ U/(Z_sel+L) với U/L là bound trên/dưới của phần chưa mở). Bound ball không đơn điệu theo cây (tâm con lệch vuông góc q có thể lỏng hơn cha) nên bound con được kẹp vào bound cha khi duyệt — chi tiết test kiểm riêng. Đối chứng: flat chunk chấm tâm, oracle top-k, cửa sổ cục bộ, chọn ngẫu nhiên.

```python
from algo_playground import CanopyIndex, generate_clustered, generate_query

data = generate_clustered(n=4096, dim=32, n_clusters=64, sigma=0.3, seed=1)
index = CanopyIndex(data.keys, leaf_size=16)
query = generate_query(data.centers, seed=100, n_topics=2)
index.attend_budget(query, data.values, budget=512, scale=10.0)     # chọn theo bound
index.attend_certified(query, data.values, epsilon=0.03, scale=10.0)  # bỏ ≤3%, có chứng nhận
```

### Benchmark (tái lập: `python benchmarks/bench_canopy.py`)

Trung bình 12 query. Khối lượng softmax giữ được / sai số đầu ra tương đối:

| budget | canopy | flat (tâm) | oracle | local | random | nút bound canopy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0,513/0,779 | 0,514/1,011 | 0,541/0,684 | 0,002/1,966 | 0,017/0,657 | 85 |
| 128 | 0,664/0,543 | 0,667/0,559 | 0,682/0,476 | 0,006/1,960 | 0,032/0,397 | 122 |
| 256 | 0,767/0,325 | 0,768/0,330 | 0,782/0,296 | 0,037/1,792 | 0,059/0,259 | 149 |
| 512 | 0,852/0,190 | 0,853/0,190 | 0,865/0,166 | 0,112/1,403 | 0,139/0,276 | 186 |
| 1.024 | 0,925/0,084 | 0,926/0,086 | 0,935/0,073 | 0,166/1,279 | 0,272/0,180 | 241 |

Chứng nhận epsilon (cùng cấu hình): eps 0,1 → chọn 72,7% key, bỏ thật 0,38%; eps 0,03 → chọn **85,1%**, bỏ thật 0,12%; eps 0,01 → 91,8%, bỏ thật 0,04%; eps 0,003 → 96,1%. Độ lỏng bound ~26× đều mọi eps. Quét sigma (budget 512, eps 0,03): sigma 0,1 → canopy/flat/oracle 0,873/0,873/0,874, certified chọn 56,6%, gap bound ở lá 0,88; sigma 0,6 → 0,781/0,789/0,837, certified 97,8%, gap 4,61; sigma 1,0 → 0,648/0,662/0,792, certified 99,9%, gap 6,17. Quét dim: dim 8 certified chọn 51,7%, dim 32 → 85,1%, dim 128 → 97,4% (khối lượng giữ cũng tụt cho mọi phương pháp kể cả oracle 0,937 → 0,650 vì tâm cụm trực giao hơn làm khối lượng tản — yếu tố gây nhiễu ghi rõ). Xáo trộn thứ tự key: canopy và flat cùng sụp xuống 0,191 (ngang ngẫu nhiên, oracle vẫn 0,865), certified chọn 100,0%. Needle dựng tay (1 key khớp hoàn hảo trong chunk 15 key đối nghịch, budget 16): canopy tìm thấy, khối lượng 0,217; flat bỏ chunk đó, 0,052.

Đọc số liệu cho đúng:

- **Chunk thuần chủ đề thì chấm tâm đã gần tối ưu, bound không mua thêm gì cho việc chọn**: canopy và flat chênh nhau ≤0,003 khối lượng ở mọi budget, cả hai sát oracle. Bound chỉ thắng ở ca flat mù: needle trong chunk tâm bị kéo lệch — bound trên vẫn chứa needle nên chunk được mở. Giá của bound là 85–241 lần đánh giá sketch (mỗi lần O(dim)) ngoài số cặp key tính đúng.
- **Chứng nhận đắt đúng như paper tự báo**: chứng minh bỏ ≤3% phải xét 85,1% key trong khi bỏ thật chỉ 0,12% — bound lỏng ~26× vì bound trên của chunk không liên quan vẫn phình theo bán kính cụm (exp của gap 2,57 ở lá). Muốn certified rẻ phải bound chặt hơn (sketch giàu hơn), không phải thuật toán duyệt khéo hơn.
- **Độ tản cụm và chiều giết bound trước khi giết heuristic**: sigma 0,1 → 1,0, certified 56,6% → 99,9% còn canopy budget chỉ tụt 0,873 → 0,648 và còn thua flat nhẹ ở sigma lớn (bound lỏng dẫn việc mở nút đi lạc). Dim 8 → 128 certified 51,7% → 97,4%: hộp từng kênh lỏng dần theo chiều, ball giữ được nhưng bán kính cụm trong không gian cao chiều vẫn lớn so khoảng cách tâm.
- **Tính cục bộ của thứ tự key là giả định thật**: xáo trộn key thì cả hai heuristic sụp im lặng xuống mức ngẫu nhiên, còn certified thoái hóa thành dense — đắt nhưng trung thực. Đây là khác biệt cốt lõi bound mua được: nó biết khi nào nó không biết.
- **Khối lượng giữ được ≠ sai số đầu ra**: ở budget 64, chọn ngẫu nhiên giữ 0,017 khối lượng nhưng sai số đầu ra 0,657 thắng canopy 0,779, vì đầu ra dense là trung bình tản (chuẩn nhỏ) còn chọn top-key cô đặc vào value của chủ đề và vọt quá; từ budget 512 canopy thắng rõ. Đo sparse attention chỉ bằng retained mass là chưa đủ.

Giới hạn mô phỏng: key/value tổng hợp theo cụm, thứ tự key cho trước, không huấn luyện, không kernel GPU, sketch chỉ ball+hộp như mô tả công khai của Canopy chứ không phải cài đặt của paper. Kết luận chuyển giao được: bound mua chứng nhận và độ bền needle, không mua chất lượng chọn khi chunk đã thuần; và giá chứng nhận do độ lỏng sketch quyết định.

## v0.33.0 — Bộ nhớ nguyên tắc tự chưng cất: log thô vs nguyên tắc trừu tượng (mô phỏng DiME)

Agent khoa học tích lũy kinh nghiệm, nhưng giữ nguyên văn mọi episode thì bộ nhớ phình và truy xuất đắt, còn chưng cất thành nguyên tắc phương pháp thì nguyên tắc sai sẽ lan khắp nơi. DiME (arXiv:2612.24873v1, 2026-12-15, https://arxiv.org/abs/2612.24873v1) là bộ nhớ ngoài tự chưng cất nguyên tắc từ kinh nghiệm của chính agent, không nhãn đúng, không huấn luyện lại; tác giả báo cáo BioMysteryBench Claude Opus 5.5 đạt 85,6%, DeepSeek V4.1 Flash tăng 67,8 → 76,7%, bộ nhớ chuyển được giữa các agent (số liệu tác giả công bố, chưa tái lập ở đây).

Mô phỏng rút cơ chế về bài toán chọn phương pháp: 4 chế độ ẩn, mỗi chế độ một phương pháp tốt nhất (thành công 0,9, còn lại 0,4), gợi ý quan sát được đúng 85%, bề mặt gồm dấu vết họ nhiệm vụ + tín hiệu gợi ý. Pha 1: 1.600 episode từ 40 họ đã thấy; pha 2: 800 episode từ 40 họ **hoàn toàn mới** cùng chế độ (đo chuyển giao). Đối chứng: bandit toàn cục không ngữ cảnh, log thô kNN k=25 trên bề mặt, bảng nguyên tắc chưng cất (gợi ý, phương pháp) có/không decay, có/không cổng nhận nguyên tắc (hỗ trợ ≥ 20 và margin ≥ 0,15), oracle. Mọi chính sách cùng dòng nhiệm vụ và cùng số ngẫu nhiên theo episode (common random numbers), epsilon 0,05, trung bình 4 seed.

```python
from algo_playground import DistilledMemory, RawLogMemory, generate_stream, run_stream

tasks = generate_stream(seed=1)                    # 1.600 họ cũ + 800 họ mới
run_stream(DistilledMemory(decay=0.995), tasks, seed=1).success_by_phase  # {1: ..., 2: ...}
run_stream(RawLogMemory(), tasks, seed=1).distance_evals                  # ~2,7 triệu
```

### Benchmark (tái lập: `python benchmarks/bench_dime_memory.py`)

Thành công pha 1 (họ đã thấy) / pha 2 (họ mới):

| chính sách | pha 1 | pha 2 | bộ nhớ | nguyên tắc nhận/sai | lần tính khoảng cách |
|---|---:|---:|---:|---:|---:|
| toàn cục (không ngữ cảnh) | 0,580 | 0,585 | 4 | — | 0 |
| log thô kNN k=25 | 0,783 | 0,808 | 2.400 | — | 2.735.666 |
| chưng cất | 0,760 | 0,810 | 20 | 3,25/0,00 | 0 |
| chưng cất decay 0,995 | **0,795** | **0,811** | 20 | 2,50/0,00 | 0 |
| chưng cất có cổng | 0,745 | 0,804 | 20 | 3,75/0,00 | 0 |
| cổng + fallback toàn cục | 0,632 | 0,642 | 20 | 1,50/0,00 | 0 |
| oracle | 0,899 | 0,900 | 0 | — | 0 |

Đầu độc hệ thống (phản hồi luôn khen một phương pháp sai cố định), pha 2: poison 0,10 → log thô 0,797 / chưng cất 0,810; 0,20 → 0,752/0,782; 0,30 → 0,647/0,671 (0,50 nguyên tắc sai đã nhận); 0,45 → 0,497/**0,458** (2,25/4 nguyên tắc sai). Trôi nguyên tắc ở episode 1.200 (ánh xạ chế độ→phương pháp quay vòng), pha 2: toàn cục 0,532, log thô 0,517, chưng cất không decay 0,535, decay 0,999 → 0,613, decay 0,995 → **0,783**, có cổng + decay 0,995 → 0,568 (chỉ nhận 0,50 nguyên tắc). Quét gợi ý pha 2 (log thô/chưng cất): cue 0,50 → 0,623/0,636; 0,70 → 0,718/0,735; 0,85 → 0,808/0,810; 1,00 → 0,888/0,885. Quét bề mặt át gợi ý: surface_scale 0 → 0,752/0,810; 0,5 → 0,807/0,810; 2 → 0,727/0,810; 4 → **0,651**/0,810. Epsilon (chưng cất): 0 → 0,710/0,726; 0,05 → 0,760/0,810; 0,15 → 0,757/0,774.

Đọc số liệu cho đúng:

- **Chuyển giao không cần log thô, nhưng log thô không thua khi bề mặt còn "nói" được chế độ**: pha 2 chưng cất 0,810 ngang log thô 0,808, nhưng log thô trả 2.400 mục lưu + 2,74 triệu lần tính khoảng cách cho cùng chất lượng, còn bảng nguyên tắc bị chặn ở 20 mục. Lợi thế thật của chưng cất lộ khi bề mặt họ nhiệm vụ át tín hiệu gợi ý (surface_scale 4: log thô sụp 0,651, chưng cất bất biến 0,810) — trừu tượng hóa đúng trục thì miễn nhiễm với nhiễu bề mặt, truy xuất theo tương tự bề mặt thì không.
- **Đầu độc hệ thống: gộp bằng chứng chống được tới một ngưỡng, qua ngưỡng thì nguyên tắc sai lan xa hơn log thô**: tới poison 0,30 chưng cất vẫn nhỉnh log thô, nhưng ở 0,45 nó tự tin nhận 2,25/4 nguyên tắc sai và tụt *dưới* log thô (0,458 vs 0,497). Chuyển giao là bán kính nổ: nguyên tắc sai áp cho mọi họ nhiệm vụ mới, còn log độc chỉ đầu độc láng giềng gần.
- **Không decay thì nguyên tắc là hóa thạch**: trôi ánh xạ giữa dòng, chưng cất không decay pha 2 chỉ 0,535 ngang bandit toàn cục 0,532, log thô còn tệ hơn (0,517, log cũ áp đảo láng giềng). Decay 0,995 khôi phục 0,783 và ngay cả khi không trôi nó cũng thắng pha 1 (0,795 vs 0,760) vì đếm hiệu dụng nhỏ bớt dính nhiễu đầu dòng.
- **Cổng nhận nguyên tắc xung đột với cả decay lẫn fallback**: decay làm hỗ trợ co dưới ngưỡng 20 nên cổng + decay chỉ nhận 0,50 nguyên tắc, kẹt ở 0,568; cổng với fallback bandit toàn cục tự bỏ đói bằng chứng (chỉ thử phương pháp phổ biến, nguyên tắc cho gợi ý khác không bao giờ đủ hỗ trợ: 0,642 vs 0,804 khi fallback khám phá phương pháp ít thử nhất). Cổng an toàn phải đi kèm khám phá có chủ đích và ngưỡng hỗ trợ tính theo cỡ mẫu hiệu dụng.
- **Không khám phá là khóa chặt nhiễu đầu dòng**: epsilon 0 → pha 2 0,726, epsilon 0,05 → 0,810, epsilon 0,15 trả giá khám phá thừa 0,774. Bộ nhớ nguyên tắc vẫn cần ngân sách thử sai thường trực, kể cả khi nguyên tắc đã nhận.

Giới hạn mô phỏng: chế độ/phương pháp rời rạc nhỏ, gợi ý cho sẵn thay vì agent tự suy ra trục trừu tượng, nguyên tắc là bảng đếm chứ không phải văn bản tự chưng cất như DiME, đầu độc dạng khen cố định một phương pháp. Kết luận chuyển giao được: chưng cất mua chuyển giao rẻ và miễn nhiễm bề mặt, nhưng phải trả bằng decay chống trôi, khám phá thường trực, và cơ chế nghi ngờ nguyên tắc khi phản hồi có thể bị đầu độc hệ thống.

## v0.34.0 — Exactly-once side effect: checkpoint, sổ intent và giới hạn không thể vượt (mô phỏng không gian thiết kế của runtime bền vững kiểu Future AGI Omega)

Workflow là DAG các task, mỗi task gây **một side effect** ở hệ ngoài (trừ tiền, gửi mail, ghi một dòng) gọi là *sink*. Executor có thể crash bất cứ lúc nào rồi khởi động lại. Câu hỏi: mỗi effect có quan sát được **đúng một lần** không? Ba chiến lược: `naive` không trạng thái bền, crash là chạy lại từ đầu; `checkpoint` ghi "done" bền sau mỗi task (có thể flush theo lô `checkpoint_every`); `ledger` ghi *intent* kèm khóa idempotency **trước** effect và "done" sau effect. Crash được tiêm vào ba cửa sổ: `before_effect`, `after_effect` (effect đã áp dụng nhưng "done" chưa ghi — cửa sổ nguy hiểm), `after_commit`. Nguồn cảm hứng: runtime agent bền vững có khôi phục crash + sổ ngân sách chung (Future AGI Omega, 2026-12-14, https://github.com/future-agi/omega — số liệu tiêm crash do hãng công bố, không tái lập ở đây; mô phỏng này tách riêng câu hỏi hệ phân tán cốt lõi).

```python
from algo_playground import generate_layered_dag, run_workflow

tasks = generate_layered_dag(50, width=5, seed=11)
m = run_workflow(tasks, "ledger", sink_idempotent=True,
                 crash_prob=0.05, seed=0)
m.duplicates, m.lost, m.attempts   # 0, 0, 51: exactly-once quan sát được
```

### Benchmark (tái lập: `python benchmarks/bench_exactly_once.py`)

Một crash duy nhất tại t10, chuỗi 20 task (trùng / mất / attempts):

| Chiến lược | before_effect | after_effect | after_commit |
|---|---|---|---|
| naive | 10 / 0 / 31 | 11 / 0 / 31 | 11 / 0 / 31 |
| checkpoint | 0 / 0 / 21 | **1** / 0 / 21 | 0 / 0 / 20 |
| ledger + sink thường, redo | 0 / 0 / 21 | **1** / 0 / 21 | 0 / 0 / 20 |
| ledger + sink thường, skip | 0 / **1** / 20 | 0 / 0 / 20 | 0 / 0 / 20 |
| ledger + sink idempotent | 0 / 0 / 21 | 0 / 0 / 21 | 0 / 0 / 20 |

Crash ngẫu nhiên, DAG 50 task, trung bình 30 seed (trùng / mất / attempts / ghi bền):

| crash_prob | naive | checkpoint | ledger redo | ledger skip | ledger idempotent |
|---|---|---|---|---|---|
| 0,01 | 11,37 / 0 / 61,5 / 0 | 0,17 / 0 / 50,3 / 50 | 0,17 / 0 / 50,3 / 100 | 0 / 0,10 / 50,0 / 100 | 0 / 0 / 50,3 / 100 |
| 0,05 | 238,10 / 0 / 292,7 / 0 | 0,93 / 0 / 51,8 / 50 | 0,93 / 0 / 51,8 / 100 | 0 / 0,83 / 50,0 / 100 | 0 / 0 / 51,8 / 100 |
| 0,10 | 1.456,10 / 0 / 1.557,2 / 0 | 1,83 / 0 / 54,0 / 50 | 1,83 / 0 / 54,0 / 100 | 0 / 2,03 / 50,0 / 100 | 0 / 0 / 54,0 / 100 |

Đọc số liệu cho đúng:

- **Sổ intent một mình không mua được gì**: ledger+redo trùng *giống hệt* checkpoint ở mọi mức crash, nhưng tốn gấp đôi ghi bền (100 vs 50). Intent biến "không biết effect đã xảy ra chưa" thành "biết là mình không biết" — giá trị của nó là mở ra lựa chọn *skip*: đổi trùng lấy mất (crash 10%: mất 2,03/50 task, trùng 0, attempts đúng 50 vì không làm lại). Không chính sách khôi phục nào thắng cả hai cửa sổ khi sink không idempotent — test liệt kê từng ô để chứng minh, đây là giới hạn lý thuyết chứ không phải thiếu sót cài đặt.
- **Exactly-once chỉ xuất hiện khi sink tự khử trùng theo khóa idempotency** (API thanh toán có idempotency key, upsert theo khóa chính). Attempts vẫn là at-least-once (54,0 attempts cho 50 task ở crash 10%): exactly-once là tính chất của *effect quan sát được*, không phải của số lần thử.
- **Checkpoint theo lô là cái bẫy**: DAG 200 task, crash 5% — flush mỗi 50 task giảm ghi bền 200 → 4 nhưng trùng nổ 3,60 → **761,30** và attempts 206,8 → 977,3, vì phần làm lại lại phơi ra trước crash tiếp theo (siêu tuyến tính). Flush mỗi 2 task đã tăng trùng 3,60 → 8,97 để tiết kiệm nửa số ghi. Ghi bền rẻ hơn trùng lặp gần như luôn luôn, trừ khi effect vô hại khi lặp.
- **Naive sụp theo hàm mũ độ dài**: crash 2%/attempt, chuỗi 200 task cần trung bình 2.428,8 attempts và 2.212,5 effect trùng, trong khi checkpoint/ledger chỉ 202,2 attempts. Xác suất một lượt chạy sạch (0,98^n) là toàn bộ câu chuyện.

Giới hạn ghi rõ: executor tuần tự (task song song thật có nhiều cửa sổ crash chồng nhau hơn), sink idempotent khử trùng hoàn hảo theo khóa, ghi bền không bao giờ mất/rách (không mô hình hóa fsync rách hay đĩa hỏng), và crash không xảy ra giữa lúc ghi intent. Mô hình trả lời "chiến lược nào *có thể* đúng", không đo độ trễ fsync thật.

## v0.35.0 — Suy luận tăng dần có quản lý trạng thái (mô phỏng InferGen)

InferGen (arXiv:2612.18018, 2026-12-11, https://arxiv.org/abs/2612.18018 — số liệu thông lượng do tác giả công bố, không tái lập ở đây) biên dịch forward pass lúc huấn luyện thành thực thi suy luận *tăng dần*: giữ trạng thái trung gian, token mới chỉ tính phần mới thay vì chạy lại toàn bộ tiền tố. Module này thu nhỏ cơ chế xuống mô hình chuỗi nhân quả đồ chơi `h_t = tanh(W h_{t-1} + U x_t + b)`, `y_t = V h_t` (d=16, m=8, một bước = 384 MAC) chạy ba cách: `FullRecomputeEngine` chạy lại toàn tiền tố mỗi token, `IncrementalEngine` giữ trạng thái hiện tại, và bản checkpoint thưa (`checkpoint_every=k`) lưu trạng thái mỗi k token để sửa token giữa chuỗi (edit), quay lui (rollback) và rẽ nhánh (fork, chia sẻ checkpoint bất biến copy-on-write). Đầu ra tăng dần phải khớp oracle chạy-lại **chính xác từng bit** — test kiểm điều này, không kiểm xấp xỉ.

```python
from algo_playground import IncrementalEngine, SequenceModel, generate_tokens

model = SequenceModel(dim=16, input_dim=8, seed=0)
eng = IncrementalEngine(model, checkpoint_every=16)
for tok in generate_tokens(512, 8, seed=1):
    out = eng.append(tok)          # mỗi token đúng 1 bước
eng.edit(500, generate_tokens(1, 8, seed=2)[0])   # phát lại hậu tố 12 bước
child = eng.fork()                 # rẽ nhánh, không sao chép float nào
child.rollback(128)                # phát lại tối đa 15 bước từ checkpoint
```

### Benchmark (tái lập: `python benchmarks/bench_incremental.py`)

Nối thêm token (append-only), bước tính đo từ bộ đếm engine:

| n | full chạy lại | tăng dần | tỉ lệ bước | state float k=1 | k=16 |
|---|---|---|---|---|---|
| 64 | 2.080 | 64 | 32,5× | 1.040 | 80 |
| 256 | 32.896 | 256 | 128,5× | 4.112 | 272 |
| 1.024 | 524.800 | 1.024 | 512,5× | 16.400 | 1.040 |
| 4.096 | 8.390.656 | 4.096 | 2.048,5× | 65.552 | 4.112 |

Thời gian thật n=256: full 740,7 ms vs tăng dần 12,5 ms (59×, ít hơn tỉ lệ bước 128,5× vì đầu ra mỗi token và chi phí vòng lặp Python không biến mất).

Sửa một token ở vị trí p trong chuỗi n=512 (bước phát lại):

| p/n | k=1 | k=16 | không checkpoint |
|---|---|---|---|
| 0,00 | 512 | 512 | 512 |
| 0,25 | 385 | 400 | 512 |
| 0,50 | 257 | 272 | 512 |
| 0,75 | 129 | 144 | 512 |
| 0,99 | 7 | 16 | 512 |

Rẽ nhánh: rollback về vị trí ngẫu nhiên trong n=512 rồi nối 32 token lệch, 200 nhánh:

| k | state float | replay/nhánh |
|---|---|---|
| 1 | 8.208 | 0,0 |
| 4 | 2.064 | 1,4 |
| 16 | 528 | 7,8 |
| 64 | 144 | 33,5 |
| 256 | 48 | 131,7 |
| không | 0 | 257,1 |

Quên vô hiệu hóa cache (sửa token nhưng giữ trạng thái cũ): sai số đầu ra cuối theo khoảng cách từ chỗ sửa, n=120, trung bình 6 seed:

| scale của W | xa 0 | xa 5 | xa 10 | xa 20 | xa 40 | xa 119 |
|---|---|---|---|---|---|---|
| 0,5 (co) | 1,64 | 7,3e-3 | 3,2e-5 | 8,3e-10 | 7,7e-17 | 0,0 |
| 1,0 | 3,15 | 0,31 | 2,2e-2 | 1,6e-4 | 1,8e-7 | 1,3e-16 |
| 2,5 (giãn) | 5,31 | 4,65 | 6,65 | 4,81 | 5,14 | 3,71 |

Đọc số liệu cho đúng:

- **Append-only là ca dễ; chi phí thật nằm ở vô hiệu hóa.** Tỉ lệ bước (n+1)/2 là toàn bộ câu chuyện khi dòng token chỉ nối thêm. Nhưng sửa một token ở đầu chuỗi tốn đúng bằng chạy lại toàn bộ (512 bước) bất kể checkpoint dày đến đâu — checkpoint chỉ giúp sửa ở *cuối* chuỗi rẻ (7 bước ở p/n=0,99 với k=1). Không checkpoint thì sửa token cuối cũng phát lại cả 512 bước: trạng thái hiện tại một mình không đủ cho bất kỳ thao tác nào ngoài nối thêm.
- **Checkpoint thưa là đánh đổi sạch, đo được**: replay/nhánh ≈ k/2 (7,8 ở k=16; 33,5 ở k=64; 131,7 ở k=256; không checkpoint 257,1 ≈ n/2) đổi lấy bộ nhớ n/k trạng thái (k=16 giữ 528 float thay 8.208, giảm 15,5×). Mô hình chi phí k* = sqrt(2·giá_float·n·d/số_nhánh) thường cho k* < 1 ở n=512, d=16 — tức checkpoint *dày nhất có thể* là tối ưu trừ khi bộ nhớ bị định giá cao (giá_float=0,1 bước/float, 5 nhánh: k*=18,1). Trạng thái rẻ hơn phát lại gần như luôn luôn, cùng bài học với checkpoint theo lô ở v0.34 nhưng ngược chiều: ở đó ghi bền rẻ hơn trùng lặp, ở đây giữ trạng thái rẻ hơn tính lại.
- **Quên vô hiệu hóa là hỏng im lặng, và mức độ hỏng phụ thuộc tính co/giãn của mô hình**: mô hình co (scale 0,5) sai số cache cũ phân rã hình học theo khoảng cách — sửa cách cuối 10 token sai số chỉ 3,2e-5, sửa ở đầu chuỗi 120 token sai số đúng 0,0 trong float64 (đầu ra giống hệt từng bit dù cache sai). Mô hình giãn (scale 2,5) sai số ~5 ở *mọi* khoảng cách: cache cũ sai vĩnh viễn mà không có tín hiệu nào báo. Đây là lý do hệ tăng dần thật phải vô hiệu hóa theo cấu trúc (phụ thuộc dữ liệu), không thể dựa vào "sửa xa thì chắc không sao" — tính chất đó thuộc về mô hình, không thuộc về runtime.

Giới hạn ghi rõ: mô hình đồ chơi một lớp trạng thái (Transformer thật có KV cache theo lớp/head và chi phí attention O(n) mỗi token kể cả khi tăng dần), token được lưu nguyên văn nên phát lại luôn khả thi (hệ thật có thể không giữ token), và chi phí đếm theo bước/MAC chứ không đo băng thông bộ nhớ — ở quy mô thật, đọc/ghi KV cache thường là nút thắt chứ không phải MAC.

## v0.36.0 — Định tuyến Mixture-of-Experts (token-choice vs expert-choice vs bias cân bằng)

Ba triết lý định tuyến MoE ở cùng ngân sách lượt gán `n*k`: **token-choice** (Switch/GShard — mỗi token chọn top-k expert, expert đầy sức chứa `capacity_factor * n*k/E` thì token rớt), **expert-choice** (Zhou et al. 2022 — mỗi expert tự chọn `n*k/E` token điểm cao nhất, tải cân bằng chính xác theo cấu tạo), và **bias cân bằng không aux-loss** (kiểu DeepSeek — cộng bias riêng từng expert vào điểm chọn, sau mỗi batch expert quá tải bị giảm bias, expert đói được tăng; cân bằng bằng giá thay vì bằng rớt token). Token thuộc chủ đề ẩn, quality thật theo khoảng cách vòng tròn tới expert chính của chủ đề, router thấy điểm nhiễu = quality + thiên vị phổ biến + nhiễu Gaussian. Quality token = expert tốt nhất được gán (shared expert cho sàn cố định); oracle top-k theo quality thật là trần (1,000 mọi kịch bản).

```python
from algo_playground import make_batch, route_token_choice, route_expert_choice, route_bias_balanced

batch = make_batch(n=4096, experts=16, seed=1, zipf=1.0, popularity=0.6)
route_token_choice(batch, k=2, capacity_factor=1.25)   # rớt 6,8% token
route_expert_choice(batch, k=2)                        # cân bằng tuyệt đối, bỏ đói 13,3%
batches = [make_batch(n=4096, experts=16, seed=100+i, zipf=1.0) for i in range(20)]
route_bias_balanced(batches, k=2, lr=0.05)             # không rớt, imb -> ~1,11
```

### Benchmark (tái lập: `python benchmarks/bench_moe_routing.py`)

n=4.096, 16 expert, k=2. `q` = quality trung bình, `imb` = tải max/mean (1,00 là cân bằng hoàn hảo):

| Kịch bản | token-choice cf=1,25 | token-choice cf=inf | expert-choice | bias cân bằng 20 batch |
|---|---|---|---|---|
| Chủ đề đều | q=0,985 rớt 0,0% imb 1,07 | q=0,985 imb 1,07 | q=0,969 đói 1,8% imb 1,00 | q=0,985 imb 1,07 |
| Zipf chủ đề | q=0,881 rớt 8,1% imb 1,62 | q=0,986 imb 2,88 | q=0,822 đói 13,3% imb 1,00 | q=0,928 rớt 0% imb 1,11 |
| Expert 0 nổi tiếng +0,6 | q=0,971 rớt 0,0% imb 1,50 | q=0,972 imb 3,88 | q=0,969 đói 1,8% imb 1,00 | q=0,983 rớt 0% imb 1,09 |
| Zipf + nổi tiếng | q=0,883 rớt 6,8% imb 1,86 | q=0,978 imb 5,57 | q=0,822 đói 13,3% imb 1,00 | q=0,937 rớt 0% imb 1,13 |
| Router nhiễu σ=0,5 | q=0,852 rớt 0,0% imb 1,06 | q=0,852 imb 1,06 | q=0,768 đói 9,5% imb 1,00 | q=0,848 rớt 0% imb 1,07 |

Đọc số liệu cho đúng:

- **Cân bằng tải và chất lượng là hai trục khác nhau**: expert-choice cân bằng *chính xác* (imb đúng 1,00 mọi kịch bản, test kiểm từng expert nhận đúng n*k/E token) nhưng bỏ đói 13,3% token dưới Zipf trong khi token khác được tới 6 expert — cùng ngân sách phép tính, q=0,822 thua cả token-choice bị cắt sức chứa (0,881). Ngân sách lãng phí vào trùng lặp không hiện trên biểu đồ tải.
- **Token-choice chỉ mua lại quality bằng mất cân bằng**: nới cf 1,25 → 2 → inf dưới Zipf: q 0,881 → 0,961 → 0,986 nhưng imb 1,62 → 2,21 → 2,88 (Zipf + expert nổi tiếng: imb tới 5,57). Sức chứa không giải quyết lệch, nó chuyển lệch thành token rớt.
- **Bias cân bằng thắng token-choice bị cắt nhưng không thắng định tuyến tự do**: 20 batch Zipf đạt imb ~1,11, rớt 0%, q=0,928 — hơn cf=1,25 (0,881) nhưng dưới cf=inf (0,986), vì cân bằng bằng giá nghĩa là đẩy token sang expert kém phù hợp hơn. Đây là đánh đổi thật của aux-loss-free: không mất token, mất một phần chất lượng chọn.
- **k nhỏ + sức chứa chặt thì xếp hạng đảo ngược**: k=1, Zipf + nổi tiếng, cf=1,25: token-choice rớt 50,2% token, q=0,476; expert-choice đói 36,1%, q=0,610. k=4 trở đi token-choice thắng lại (0,986 vs 0,967) vì token có nhiều lựa chọn dự phòng khi expert chính đầy.
- **Shared expert cứu quality, không cứu cân bằng**: sàn 0,45 nâng token-choice 0,883 → 0,914 và expert-choice 0,822 → 0,884 (test kiểm tải không đổi một token nào) — nó là bảo hiểm cho token rớt/đói, không phải cơ chế cân bằng.
- **Nhiễu router phạt expert-choice nặng hơn**: σ 0 → 0,6, token-choice q 1,000 → 0,816 còn expert-choice 1,000 → 0,729 và tỉ lệ đói 0% → 10,0% — token bị bỏ đói không có đường lui, còn token-choice luôn tự chọn được expert nào đó.
- **Bias học được là thiên vị của hôm qua**: học bias ở Zipf cũ (imb 1,09) rồi chủ đề xoay 8 — đóng băng bias thì imb vọt 3,10; thích ứng lr=0,05 hồi về 1,39 (q=0,951), lr=0,2 về 1,13 nhưng q tụt 0,897, lr=0,5 dao động imb 2,41 q=0,833. Bộ điều khiển cân bằng có giới hạn ổn định riêng, và tốc độ học phải theo kịp tốc độ dịch chuyển phân phối.

Giới hạn ghi rõ: quality là hàm khoảng cách chủ đề–expert dựng sẵn (expert thật học chuyên môn cùng lúc với router, vòng phản hồi đó không mô phỏng ở đây), chi phí đếm theo lượt gán chứ không đo all-to-all communication hay đệm theo expert trên phần cứng thật, và batch là đơn vị cân bằng duy nhất (hệ thật còn cân bằng theo sequence/device).


## v0.37.0 — Cache expert MoE ngoài bộ nhớ nhanh: chính sách giữ expert + prefetch

Tiếp nối v0.36: router chọn xong top-k expert, nhưng trên máy biên toàn bộ expert không vừa bộ nhớ nhanh — expert nằm trên SSD, chỉ `capacity` expert được giữ ở tầng nhanh, miss là bước đó đứng chờ nạp. Mô phỏng ba họ trace (64 expert, k=2, 20.000 bước): phổ biến Zipf với token độc lập (tùy chọn xoay hạng phổ biến giữa chừng), chủ đề ẩn bền theo thời gian (topic Markov, mỗi chủ đề k expert nhà + nhiễu), và loop chu trình đều. Chính sách giữ expert: LRU/FIFO/LFU/LFU có aging/ghim tĩnh theo profile đoạn đầu/ghim tĩnh oracle/Belady. Prefetch dự đoán bước t+lookahead (oracle/Markov chuyển đổi expert→expert/phổ biến) vào buffer riêng hoặc thẳng cache chính; nạp expert 10 ms, tính 2 ms/bước nên lookahead cần thiết là 5 bước.

```python
from algo_playground import make_locality_trace, simulate_cache, simulate_prefetch

trace = make_locality_trace()                       # chủ đề bền, 64 expert, k=2
simulate_cache(trace, capacity=8, policy="lru")     # hit 0,884, stall 2,32 ms/bước
simulate_prefetch(trace, capacity=8, predictor="oracle",
                  lookahead=5, buffer_size=16)      # stall 0,08 ms/bước, loads không đổi
simulate_prefetch(trace, capacity=8, predictor="markov",
                  lookahead=5, buffer_size=16)      # stall 2,20 — miss còn lại là bất ngờ
```

### Benchmark (tái lập: `python benchmarks/bench_expert_cache.py`)

Hit-rate ở capacity 16/64 expert:

| Trace | LRU | FIFO | LFU | LFU aging | ghim profile | ghim oracle | Belady |
|---|---|---|---|---|---|---|---|
| Zipf 1,0 độc lập | 0,573 | 0,510 | 0,692 | 0,689 | 0,701 | 0,701 | 0,766 |
| Zipf 0,5 phẳng hơn | 0,316 | 0,301 | 0,443 | 0,436 | 0,448 | 0,454 | 0,619 |
| Zipf + xoay hạng giữa chừng | 0,572 | 0,510 | 0,595 | 0,679 | 0,396 | 0,603 | 0,765 |
| Chủ đề bền (locality) | 0,913 | 0,905 | 0,736 | 0,775 | 0,734 | 0,734 | 0,951 |
| Loop working set 24 | 0,000 | 0,000 | 0,000 | 0,309 | 0,667 | 0,667 | 0,652 |

Đọc số liệu cho đúng:

- **Xếp hạng chính sách đảo theo hình dạng trace**: token độc lập Zipf thì LFU thắng LRU rõ (0,692 vs 0,573) và ghim tĩnh gần như tối ưu trong nhóm online; chủ đề bền thì ngược lại, LRU 0,913 còn LFU sụp 0,736 vì bộ đếm tần suất giữ expert của chủ đề cũ. Không có chính sách giữ expert "đúng" ngoài ngữ cảnh trace — router sinh ra trace nào thì cache phải theo trace đó.
- **Ghim tĩnh là đặt cược phân phối không đổi**: profile 10% đầu trace đạt 0,701 ngang ghim oracle khi phân phối đứng yên, nhưng xoay hạng giữa chừng thì sụp 0,396, dưới cả LRU (0,572) và xa ghim oracle (0,603). LFU thuần cũng mang nợ lịch sử (0,595), aging chia đôi bộ đếm khôi phục 0,679 — vượt cả ghim oracle vì nó thích ứng được cả hai pha.
- **Từ chối nạp vượt được trần Belady**: Belady là trần của chính sách miss-bắt-buộc-chèn; trên loop 24 với capacity 16, ghim tĩnh (miss thì nạp dùng rồi bỏ, không chèn) đạt 0,667, hơn Belady 0,652, trong khi LRU/FIFO/LFU đều 0,000. Admission/bypass là quyết định thật, không phải chi tiết — cùng bài học W-TinyLFU ở v0.3, nay ở tầng expert.
- **Prefetch dời thời điểm nạp, không giảm byte nạp**: mọi bộ dự đoán đều có loads = miss gốc + số prefetch lãng phí (test kiểm đẳng thức này); oracle lookahead=5 kéo stall locality 2,32 → 0,08 ms/bước ở cùng 4.641 lần nạp. Nhưng bộ dự đoán online chỉ lấy được một phần nhỏ: Markov 2,20, phổ biến 2,11 — vì LRU đã bắt hết phần locality đoán được, miss còn lại chủ yếu là expert nhiễu bất ngờ. Trần oracle và trần online cách nhau xa nhất đúng ở trace Zipf độc lập (stall 1,02 vs 8,43 ms/bước): không có cấu trúc thời gian thì không có gì để dự đoán.
- **Lookahead và buffer là một cặp**: nạp 10 ms/tính 2 ms thì lookahead=1 chỉ che được 2 ms (loop: stall 20,00 → 16,00 ms/bước), lookahead=5 mới che hết (0,01) — nhưng buffer phải chứa cả cửa sổ budget×lookahead=10 expert: buffer 8 thì expert bị đuổi trước khi tới lượt, 39.982 prefetch lãng phí và stall quay về 20,00 như không prefetch. Thiếu một trong hai là mất trắng cả cơ chế.
- **Prefetch vào thẳng cache chính là tự đầu độc**: locality capacity 4, dự đoán phổ biến budget=2 — buffer riêng stall 2,67 → 2,36 ms/bước, vào thẳng cache thì 3,29 với loads gấp đôi (10.994 vs 5.342); budget=8 vào cache: stall 19,32, loads 178.976, vì expert nạp trước đuổi expert sắp dùng rồi chính nó bị đuổi và bị nạp lại vòng vòng. Buffer riêng không phải tối ưu nhỏ, nó là điều kiện để prefetch không phản tác dụng.
- **Batch trung gian là vùng tệ nhất**: Zipf capacity 16, nạp/token ở B=1 là 0,854, B=16 hợp 18,6 expert phân biệt/bước vượt capacity nên thrash (hit 0,081, nạp/token 1,066 — tệ hơn không batch), B=64 hợp bão hòa 40,9 expert mới khấu hao được (0,640). Locality capacity 8 nạp/token gần như phẳng theo B (0,232 → 0,246) dù hit-rate sụp 0,884 → 0,005: hit-rate trên hợp batch không so được với hit-rate từng token, phải đo nạp/token.

Giới hạn ghi rõ: miss trong một bước nạp tuần tự (băng thông chia sẻ; nạp song song nhiều luồng SSD sẽ đổi stall nhưng không đổi byte), stall không dời lịch các bước sau (lạc quan cho prefetch), expert mọi cái cùng kích thước, và trace là mô hình dựng sẵn chứ không phải trace router thật — số liệu đọc tỉ lệ và cơ chế, không đọc tuyệt đối cho một model cụ thể.


## v0.38.0 — Cắt token thị giác vs token cold kích hoạt lại (mô phỏng HotSwap-VLM)

Cắt token kiểu FastV/PyramidDrop xóa token vĩnh viễn theo điểm chú ý ở lớp cắt; HotSwap-VLM (arXiv:2612.24366) giữ token điểm thấp ở trạng thái "cold" — bỏ query/MLP, vẫn qua key–value, hidden state ước lượng từ token hot — và đánh giá lại từng lớp để kích hoạt lại. Mô phỏng tách cơ chế thành ba trục: độ trôi độ liên quan theo lớp (tiêu điểm nhóm vật thể đi bộ ngẫu nhiên + nhóm token "đáp án" bị nén ở lớp sớm, chỉ quan trọng ở lớp sâu), chất lượng bộ ước lượng token cold (stale/group/blend theo hệ số gamma/perfect), và chi phí đường cold `kv_frac` (token hot tốn 1, cold tốn `kv_frac`, bị cắt tốn 0). So sánh cả ở cùng ngân sách hot lẫn cùng tổng chi phí (`budget_for_cost` giải ngân sách, trả `None` dưới sàn chi phí).

```python
from algo_playground import make_token_field, simulate_pruning, budget_for_cost

field = make_token_field(seed=1, drift=0.3)     # 1.024 token, 32 lớp
simulate_pruning(field, "static", 0.05)                       # cắt ở lớp 2, mất hẳn
simulate_pruning(field, "hotswap", 0.05, estimate="group")    # cold + kích hoạt lại
budget_for_cost("hotswap", 0.15, kv_frac=1/6)                 # None: dưới sàn 0,219
```

### Benchmark (tái lập: `python benchmarks/bench_hotswap.py`)

Trung bình 5 seed, `q` = khối lượng độ liên quan giữ được sau lớp cắt, `ans` = recall khối lượng token đáp án ở 1/4 lớp cuối. Cùng ngân sách hot b=0,05:

| drift | static | progressive | hotswap/stale | hotswap/group | hotswap/blend γ=0,8 | oracle |
|---|---|---|---|---|---|---|
| 0,0 | q=0,353 ans=0,000 | 0,356 / 0,000 | 0,360 / 0,042 | 0,357 / 0,110 | 0,389 / 0,569 | 0,398 / 0,727 |
| 0,3 | q=0,311 ans=0,000 | 0,351 / 0,000 | 0,393 / 0,066 | 0,432 / 0,135 | 0,472 / 0,428 | 0,490 / 0,535 |
| 0,6 | q=0,260 ans=0,000 | 0,332 / 0,000 | 0,455 / 0,135 | 0,532 / 0,166 | 0,588 / 0,358 | 0,623 / 0,431 |

Chi phí ở b=0,05: static/progressive 0,109, hotswap 0,258 (kv=1/6). Cùng tổng chi phí 0,25 (drift 0,3): static q=0,639; hotswap/group q=0,764 khi kv=0, 0,706 khi kv=0,05, nhưng 0,386 khi kv=1/6; ở chi phí đích 0,15 hotswap kv=1/6 không khả thi (sàn 0,219) và hòa vốn quanh kv≈0,04.

- **Không trôi thì kích hoạt lại không mua được gì**: drift=0, hotswap/group q=0,357 ngang static 0,353 nhưng chi phí gấp 2,4 lần (0,258 vs 0,109 ở kv=1/6). Giá trị của cơ chế tỉ lệ với độ trôi: drift=0,6 cùng ngân sách hot, static sụp 0,260 còn hotswap/group giữ 0,532, gần oracle 0,623 — quyết định cắt ở lớp 2 hết hạn, quyết định từng lớp thì không.
- **Token đáp án là nơi cắt vĩnh viễn thua tuyệt đối**: ans của static bằng 0,000 ở mọi drift với b≤0,10 (token bị nén ở lớp sớm nên bị cắt trước khi quan trọng, và không có đường quay lại); progressive chỉ cứu được khi lịch cắt còn giữ chúng tới lớp sâu (ans=0,096 ở b=0,10, drift=0). Đây là dạng lỗi không hiện trên q trung bình: q static 0,311 trông "chấp nhận được" trong khi phần token quyết định đáp án mất sạch.
- **Bẫy cold: kích hoạt lại chỉ cứu thứ bộ ước lượng nhìn thấy**: hotswap/stale ở b=0,01 ans vẫn 0,000 mọi drift — token đáp án tăng vọt trong lúc cold thì điểm cũ thấp giữ nó ở ngoài vĩnh viễn, giống hệt bị cắt. Ước lượng group nâng ans lên 0,135 (b=0,05, drift 0,3), blend γ=0,8 lên 0,428, perfect 0,535: toàn bộ lợi ích phía đáp án nằm ở việc đường KV rẻ hé lộ được bao nhiêu về token cold, không nằm ở cơ chế đóng/mở.
- **Trả tiền khám phá rẻ hơn refresh**: probe ngẫu nhiên 2% token cold mỗi lớp nâng ans 0,135 → 0,269 với chi phí +0,013; refresh dense mỗi 8 lớp ans=0,396 nhưng chi phí 0,332 (gấp ba static cùng ngân sách hot). Khám phá có mục tiêu thắng khám phá toàn bộ theo từng đơn vị chi phí, đúng bài học epsilon của v0.33.
- **Sàn chi phí là câu hỏi kế toán phải hỏi mọi tuyên bố "% FLOPs"**: với kv=1/6 (KV là 2/12 ma trận d×d của một lớp), ngân sách hot 1% vẫn tốn 22,7% chi phí dense trong mô hình này, và cùng tổng chi phí 0,25 hotswap thua static rõ (0,386 vs 0,639) vì ngân sách hot bị đường cold ăn mất; hòa vốn ở kv≈0,02–0,05 tùy mức chi phí đích. Tuyên bố 1% FLOPs của paper chỉ khớp nếu đường cold gần như miễn phí trong cách đếm của họ (ví dụ chỉ đếm attention của token thị giác, hoặc KV cập nhật bằng phép chiếu rẻ) — mô phỏng không bác bỏ số liệu của họ, nó chỉ ra giả định kế toán mà số liệu đó đứng trên.

Giới hạn ghi rõ: độ liên quan là trường dựng sẵn (salience × tiêu điểm nhóm × nhiễu), không phải attention thật của VLM; chất lượng đo bằng khối lượng giữ được chứ không phải độ chính xác trả lời; chi phí đếm theo token-lớp, không tính attention bậc hai theo độ dài chuỗi hay bộ nhớ KV.

## v0.39.0 — Heavy-hitter cho streaming attention: bảo đảm giữ fact (mô phỏng Tally)

Streaming attention giữ cửa sổ trượt token gần nhất; token bị đẩy ra thường mất hẳn kể cả khi chứa fact sẽ bị hỏi lại. Họ SnapKV chấm salience một lần rồi giữ top-k tĩnh. Tally (arXiv:2612.23871) coi token bị đẩy ra là fact có trọng số salience, giữ trong M slot bằng weighted Misra–Gries kèm forward decay, cập nhật ghi đè KV mới nhất thay vì trung bình, đọc thì refresh. Khác biệt cơ chế là **bảo đảm**: mọi fact có trọng số đã decay vượt `total/(M+1)` chắc chắn còn trong slot, và từ đó suy ra horizon giữ lại dạng đóng (`guaranteed_horizon`). Mô phỏng: dòng 20.000 lần nhắc fact Zipf trên 2.000 fact, chính sách `lru`/`top_salience` (kiểu SnapKV)/`tally`/`tally_avg` (ablation trung bình giá trị)/`oracle` (top-M trọng số decay thật), recall đo bằng thước decay đánh giá cố định tách khỏi decay của policy.

```python
from algo_playground import make_fact_stream, simulate_slots, guaranteed_horizon

stream = make_fact_stream(seed=1, phase_shift_at=0.5)
simulate_slots(stream, "tally", slots=64, decay=0.9995)        # weighted MG + decay
simulate_slots(stream, "top_salience", slots=64)               # top-k tĩnh kiểu SnapKV
guaranteed_horizon(50, rate=1.0, decay=0.9995, slots=64)      # ~1.930 bước bảo đảm
```

### Benchmark (tái lập: `python benchmarks/bench_tally.py`)

Trung bình 4 seed, weighted recall ở decay đánh giá 0,9995:

| slots | lru | top_salience | tally | oracle |
|---|---|---|---|---|
| 8 | 0,198 | 0,198 | 0,331 | 0,418 |
| 32 | 0,417 | 0,356 | 0,462 | 0,570 |
| 64 | 0,509 | 0,411 | 0,580 | 0,658 |
| 256 | 0,760 | 0,650 | 0,818 | 0,845 |

Đổi pha giữa dòng (64 slot): lru 0,509→0,439, top_salience 0,411→0,271, tally 0,580→0,530, oracle 0,658→0,608.

- **Bảo đảm 1/(M+1) không bao giờ bị vi phạm và gần như chặt**: kiểm tra mỗi 250 bước trên mọi tổ hợp decay/slot trong test, 0 vi phạm, heavy recall luôn 1,000. Đối thủ phân biệt rate=1 (trường hợp xấu nhất cho bộ đếm): fact w0=50, 64 slot, decay 0,9995 được bảo đảm ≥1.911 bước và bị đẩy ra thật ở bước 1.937 (1,01×); không decay bảo đảm 3.200, bị đẩy đúng 3.200 (1,00×). Horizon dạng đóng không phải giới hạn lỏng cho vui — nó là thời điểm mất fact thật trong dòng đối kháng, nên lập ngân sách slot theo nó là lập theo trường hợp xấu nhất thật.
- **Top-k tĩnh ngồi lì là lỗi đắt nhất khi đổi pha**: top_salience thua cả LRU ở mọi số slot ≥16 và sụp 0,411→0,271 khi đổi pha (fact pha cũ điểm cao chặn cửa fact pha mới vĩnh viễn, vì điểm không decay và không cộng dồn). Tally cộng dồn trọng số + decay nên chỉ tụt 0,580→0,530, giữ khoảng cách với oracle gần như không đổi.
- **Decay tối ưu là decay khớp horizon câu hỏi, không phải decay "đúng" tuyệt đối**: đo recall bằng chính decay của policy là tự lừa (decay nhanh làm trọng số gần hiện tại áp đảo thước đo). Ở thước cố định: horizon dài (eval 0,9999) không decay thắng 0,473 vs decay 0,995 chỉ 0,356 — quên fact cũ vẫn bị hỏi; horizon ngắn sau đổi pha (eval 0,998) decay 0,9995 thắng không decay 0,626 vs 0,617. Chọn decay là chọn giả định về việc câu hỏi tương lai còn nhớ quá khứ bao lâu.
- **Giữ được slot mà trả giá trị sai vẫn là sai**: fact cập nhật giá trị (2% mỗi lần nhắc), tally ghi đè và tally_avg giữ cùng slot (recall 0,587 như nhau) nhưng stale rate 0,000 vs 0,152 và updated accuracy 0,146 vs 0,098. Trung bình KV biến một phần sáu câu trả lời giữ được thành sai lặng lẽ — đúng trục paper báo cáo chênh lệch lớn nhất (19,3 điểm ở fact đã cập nhật).
- **Refresh khi đọc giúp ít hơn kỳ vọng ở ngân sách này**: boost 0→20 (đọc mỗi 50 bước theo trọng số thật) chỉ nâng recall 0,580→0,588, vì fact được đọc vốn đã nặng và boost cũng thổi total lên nâng ngưỡng cho mọi fact khác. Refresh kéo dài horizon của từng fact rõ rệt trong test đối kháng, nhưng ở dòng Zipf nó chủ yếu bảo vệ thứ đã an toàn.

Giới hạn ghi rõ: salience là số dựng sẵn (độ quan trọng × log-normal), không phải attention thật; fact là đơn vị nguyên tử, không có chồng lấn token/KV thật; cửa sổ trượt gần nhất không mô hình hóa (chỉ slot heavy-hitter); đọc chọn theo trọng số thật là giả định hào phóng cho refresh.


## v0.40.0 — Compute-Commit-Retrieve: đáp án sống ở recurrent hay KV? (mô phỏng arXiv:2612.23920)

Mô hình hybrid ghép khối recurrent (trạng thái cố định) với attention có KV cache; câu hỏi cơ chế là fact đã đọc trong prefill thật sự nằm ở đâu khi mô hình trả lời. Paper Compute, Commit, Retrieve (arXiv:2612.23920v1) báo cáo: recurrent *tính* binding trong prefill, attention *commit* kết quả vào KV ở token bằng chứng, query *retrieve* từ KV — hoán đổi trạng thái recurrent cuối không lật đáp án nào, ghi đè KV tên đã sửa + token kế tiếp khôi phục 84–93% đáp án khi tính lại 4 token thay vì ~100. Mô phỏng đồ chơi tách ba nơi chứa thông tin để can thiệp độc lập: trạng thái recurrent là ma trận liên kết cố định `M` (dim×n_values, chồng chất `outer(key, onehot)`), KV là danh sách entry (key, value) mà commit ghi kết quả dưới key của tên, retrieve là attention softmax trên KV (tùy chọn cộng `recurrent_weight` lần điểm recurrent để đo rò rỉ).

```python
from algo_playground import make_keys, prefill, swap_components, repair
import random

rng = random.Random(7)
keys = make_keys(64, 32, rng)
bindings = [(i, rng.randrange(8)) for i in range(64)]
state = prefill(bindings, keys, 8, rng=rng)                 # compute + commit
prefill(bindings, keys, 8, commit="none", rng=rng)          # tính mà không commit
swap_components(state, other, recurrent=True)               # hoán đổi trạng thái cuối
repair(state, 5, correct_value, scope="commit")             # sửa fact: 2 token tính lại
```

### Benchmark (tái lập: `python benchmarks/bench_hybrid_commit.py`)

Dung lượng (dim 32, 8 giá trị, trung bình 10 seed):

| binding | recurrent thuần | hybrid | KV float | recurrent float |
|---|---|---|---|---|
| 4 | 1,000 | 1,000 | 160 | 256 |
| 16 | 0,975 | 1,000 | 640 | 256 |
| 64 | 0,713 | 1,000 | 2.560 | 256 |
| 256 | 0,382 | 1,000 | 10.240 | 256 |

- **Tính mà không commit thì như không tính**: recurrent thuần sụp theo số binding (giao thoa chồng chất trên trạng thái cố định), hybrid giữ 1,000 nhưng trả bằng KV tăng tuyến tính — commit là mua dung lượng bằng bộ nhớ tăng trưởng. Bỏ commit (KV thô: token giá trị nằm dưới key riêng của nó) hybrid chỉ còn 0,109 ở 64 binding, gần mức đoán mò: kết quả tính ra phải được ghi dưới key truy xuất được mới dùng được.
- **Can thiệp hoán đổi định vị đáp án**: ghép recurrent phản thực + KV gốc → accuracy theo gốc 1,000, theo phản thực 0,000; ghép ngược lại → 0,000/1,000. Đáp án đi theo KV hoàn toàn. Nhưng ranh giới đo được: cộng điểm recurrent vào readout với trọng số 0,5 lật 18,8% đáp án khi hoán đổi trạng thái, trọng số 1,0 lật 64,1% — "đáp án sống ở KV" là tính chất của tỉ lệ readout, không phải của kiến trúc nói chung.
- **Sửa fact rẻ — trừ khi giá trị cũ đã bị sao chép**: ghi đè commit gốc tốn 2 token tính lại thay vì toàn tiền tố (64–256 token) và khôi phục 100% khi không có echo. Một echo (token tóm tắt sao chép giá trị cũ dưới cùng key) hạ khôi phục xuống 0,400, hai echo xuống 0,000 — attention chia đều cho mọi bản sao, một bản đúng không thắng hai bản cũ. Ghi đè mọi bản sao luôn khôi phục 100% ở chi phí 2+số echo token. Sửa nhầm token tên (nơi không commit) tốn 1 token và không cứu được gì.
- **Fact dây chuyền phá sửa cục bộ**: giá trị sau suy ra từ giá trị trước, lệch tại mắt xích 4/32 thì sửa commit của nó (2 token) để hạ nguồn đúng 0,000 — mọi commit hạ nguồn đã tính từ giá trị sai. Chỉ tính lại hậu tố (56 token) mới đúng hết; lệch càng sớm hậu tố càng dài. Sửa cục bộ chỉ hợp lệ cho fact độc lập, không bản sao.
- **Commit chọn lọc thắng commit mọi token ở margin**: chỉ commit token bằng chứng margin 0,936 với 64 entry; commit mọi token + 200 distractor margin 0,429, thêm 800 lần nhắc tên không giá trị còn 0,068 với 1.128 entry (accuracy vẫn 1,000 — margin chết trước accuracy). Commit yếu (`commit_strength` 0,1, ít head sâu) co margin tuyến tính xuống 0,018: đáp án đúng nhưng mong manh trước bất kỳ nhiễu readout nào.

Giới hạn ghi rõ: binding là đơn vị nguyên tử với key ngẫu nhiên gần trực giao, recurrent là bộ nhớ liên kết chồng chất cổ điển chứ không phải khối linear-attention thật; echo/dây chuyền là cơ chế dựng sẵn để đo giới hạn của sửa cục bộ, không phải đo trên mô hình thật; số liệu paper (70–93% margin, 84–93% khôi phục) chưa tự tái lập.

## v0.41.0 — Cắt thành phần đàn hồi: một thứ tự cho mọi mức sparsity (mô phỏng BanDiT)

BanDiT (arXiv:2612.25139, nộp 2026-12-15) biến một Diffusion Transformer đóng băng thành mô hình đàn hồi: xếp hạng thành phần theo ảnh hưởng lên mẫu cuối quỹ đạo, cắt theo một thứ tự lồng nhau duy nhất cho mọi mức sparsity (đổi mức giữa các bước sampling), cộng adapter nhỏ (~0,9% tham số) điều kiện theo mức sparsity; tác giả báo DiT-XL/2 cắt 40% compute vẫn gần dense trên ImageNet 256×256. Mô phỏng đồ chơi rút cơ chế xuống denoiser chuỗi 48 unit `x <- tanh(x + s_i·a_i(c)·u_i)` (cổng theo ngữ cảnh `c`, dim 16): cắt unit là bỏ bước của nó, sai số là MSE điểm cuối so với dense trên ngữ cảnh kiểm tra. Bão hòa tanh làm unit sớm bị suy giảm qua mọi unit sau nó — vị trí trong chuỗi là một phần của độ quan trọng mà độ lớn trọng số không nhìn thấy. Đối đầu sáu cách xếp hạng lồng nhau (độ nhạy leave-one-out 48 lượt/ngữ cảnh hiệu chuẩn, proxy Jacobian bậc nhất 1 lượt, độ lớn trọng số, ngẫu nhiên, muộn-trước, sớm-trước), adapter bias/affine theo mức, lịch ngân sách đổi giữa chừng, loại bỏ tham lam và oracle vét cạn trên model nhỏ.

```python
from algo_playground import make_denoiser, make_contexts, rank_by_jacobian, prefix_set, fit_adapter, endpoint_mse

model = make_denoiser(seed=0, n_units=48, dim=16)
cal, test = make_contexts(1, 64), make_contexts(2, 128)
order = rank_by_jacobian(model, cal)          # một lượt dense/ngữ cảnh
active = prefix_set(order, 19)                # cắt 60%, tập lồng nhau
adapter = fit_adapter(model, cal, active)     # affine 32 số cho mức này
endpoint_mse(model, test, active, adapter)
```

### Benchmark (tái lập: `python benchmarks/bench_elastic_pruning.py`)

Xếp hạng lồng nhau (MSE điểm cuối, trung bình 3 seed, hiệu chuẩn 48/kiểm tra 96 ngữ cảnh):

| giữ | cắt | sens (48 lượt) | jac (1 lượt) | mag | rand | late | early |
|---|---|---|---|---|---|---|---|
| 12 | 75% | 0,01855 | 0,01855 | 0,04866 | 0,09168 | 0,02136 | 0,13502 |
| 19 | 60% | 0,00975 | **0,00814** | 0,01846 | 0,06721 | 0,01280 | 0,13126 |
| 28 | 42% | 0,00296 | 0,00302 | 0,00868 | 0,04846 | 0,00481 | 0,10776 |
| 38 | 21% | 0,00074 | 0,00073 | 0,00260 | 0,00944 | 0,00165 | 0,06835 |

- **Proxy Jacobian một lượt ngang hoặc thắng leave-one-out 48 lượt**: trùng top-19 ở 17–18/19 mỗi seed, và ở cắt 60% còn tốt hơn (0,00814 vs 0,00975). Độ nhạy leave-one-out đo việc bỏ *một* unit khỏi dense; khi bỏ 29 unit cùng lúc, xấp xỉ bậc nhất cộng dồn của Jacobian ngoại suy tốt hơn. Xếp hạng đắt nhất không phải xếp hạng tốt nhất cho cắt sâu.
- **Độ lớn trọng số mù vị trí, và mù nặng dần theo bão hòa**: mag thua sens 1,9× ở cắt 60% (scale 0,45); quét scale 0,15→1,00 khoảng cách mag/sens đi 1,0×→9,2× — càng bão hòa, unit sớm càng bị nuốt bất kể trọng số lớn. Giữ nửa cuối chuỗi (late, không cần hiệu chuẩn) thắng mag ở mọi mức; giữ nửa đầu (early) thảm họa 0,131 ở cắt 60%, tệ hơn cả ngẫu nhiên.
- **Adapter phải có hệ số co giãn, bias thuần vô ích**: ngữ cảnh đối xứng nên phần dư trung bình ~0, bias còn làm held-out tệ đi một chút (0,01112→0,01119 ở giữ 19). Affine từng chiều (32 số/mức) giảm MSE 28% ở giữ 12 (0,02265→0,01626), 19% ở giữ 19, 10% ở giữ 28, và alpha trung bình đi 0,749→0,987 khi sparsity giảm — bản cắt *vượt* dense về biên độ (ít lớp co tanh hơn) nên adapter chủ yếu là phanh, không phải ga. Adapter khớp ở phân phối cũ vẫn chuyển được khi ngữ cảnh trôi (shift 1: 0,01091→0,00844).
- **Ngân sách nên tăng dần dọc quỹ đạo**: cùng 24 unit hoạt động thật, lịch tăng dần 12→36 đạt MSE 0,00419, thắng hằng số 24 (0,00510) và giảm dần (0,00592); đặc đầu 36→12 sụp 0,01502 dù ngân sách trung bình bằng nhau — compute dồn vào đoạn sớm bị các bước sau nuốt. Đổi sparsity giữa chừng chỉ có lợi khi đổi đúng chiều.
- **Loại bỏ tham lam gần oracle nhưng đắt, và không thắng mọi mức**: model 16 unit, giữ 4 backward 0,03389 bằng đúng oracle vét cạn (nhìn thẳng tập kiểm tra), giữ 8 là 0,01412 vs oracle 0,01359, nhưng chi phí ~136 lượt/ngữ cảnh so với 16 của leave-one-out, và lợi thế co lại khi giữ nhiều (giữ 12: 0,00386 vs loo 0,00391). Tương tác/dư thừa giữa unit chỉ đáng trả giá ở cắt sâu — cặp unit trùng lặp dựng tay cho thấy vì sao: bỏ một cái gần như miễn phí, bỏ cả cặp mới mất thật, leave-one-out đánh giá thấp cả cặp.
- **Trôi phân phối làm xếp hạng cũ mất một phần giá trị, không sụp**: hiệu chuẩn shift 0, kiểm tra shift 1, giữ 19 sens cũ 0,01091 vs hiệu chuẩn lại 0,00923 (mag vẫn 0,02117); giữ 28 hiệu chuẩn lại không còn thắng (0,00218 vs 0,00191) — ở sparsity thấp thứ tự cũ đủ tốt, hiệu chuẩn lại chỉ thêm nhiễu lấy mẫu.

Giới hạn ghi rõ: unit là bước tanh cổng theo ngữ cảnh chứ không phải block DiT, compute đếm bằng số unit hoạt động, adapter affine từng chiều là bản thu nhỏ của adapter điều kiện theo sparsity; số liệu ImageNet của paper chưa tự tái lập. Unit đóng góp 0 vẫn áp tanh lên trạng thái nên cắt nó không miễn phí — khác block residual, ghi rõ trong module và test.

## v0.42.0 — Mã hóa vị trí vật rắn SE(3) cho token ảnh (mô phỏng RigidPE)

RigidPE (arXiv:2612.23668v1, nộp 2026-12-15) coi mỗi token ảnh là một vật rắn có tư thế SE(3) suy từ hình học camera và tia patch, mã hóa kênh bằng biểu diễn ma trận tổng quát thay tọa độ mặt phẳng ảnh; tác giả khẳng định hình học tương đối chính xác trong attention, bất biến hệ quy chiếu toàn cục và chi phí mã hóa tuyến tính (abstract không đưa số benchmark). Mô phỏng rút cơ chế xuống toán kiểm chứng được: nếu `rho` là một biểu diễn của SE(3) thì `q^T rho(T_i^{-1} T_j) k = (rho(T_i)^{-T} q)^T (rho(T_j) k)` — điểm chỉ phụ thuộc tư thế tương đối nhưng mã hóa từng token O(N·d), biến đổi toàn cục triệt tiêu ở giữa. Ở đây `rho_s(T) = [[R, t/s], [0, 1]]` theo khối 4 kênh (vẫn là biểu diễn với mọi hệ số tỉ lệ độ dài `s > 0`), token sinh từ camera thật (tia patch + độ sâu), đối chứng bias tương đối theo cặp (oracle), rotation-only trực giao, PE tuyệt đối 3D sinusoid và RoPE 2D theo tọa độ ảnh.

```python
from algo_playground import Pose, camera_tokens, score, score_pairwise_oracle
import random
from algo_playground import random_rotation, random_content

rng = random.Random(0)
toks = camera_tokens(Pose(random_rotation(rng), (0.5, -0.3, 0.2)), grid=8)
q, k = random_content(rng), random_content(rng)
score("rigid", toks[0], toks[1], q, k)            # mã hóa từng token
score_pairwise_oracle(toks[0], toks[1], q, k)     # bằng nhau tới 1e-14
```

### Benchmark (tái lập: `python benchmarks/bench_rigid_pe.py`)

- **Bất biến chính xác, và phân tích bằng oracle**: áp biến đổi toàn cục ngẫu nhiên (quay + dời ~3 m) lên mọi tư thế, điểm rigid đổi tối đa 1,1e-14, khớp bias tương đối theo cặp tới 8,9e-15; PE tuyệt đối 3D đổi tới 13,2 — cùng một cảnh, đổi hệ quy chiếu là đổi attention. RoPE 2D đổi 0 nhưng vì lý do sai: nó không nhìn thấy hình học 3D chút nào.
- **Aliasing giữa các camera**: đổi token key sang camera khác tại cùng tọa độ `(u, v)`, điểm RoPE 2D giống hệt (Δ = 0,0000 mọi token — hai camera khác nhau cho cùng mã hóa), rotation-only Δ TB 4,37 (thấy hướng, mù vị trí: dời key 5 m điểm không đổi chút nào), rigid Δ TB 15,08. Token đa góc nhìn cần tư thế, không cần tọa độ ảnh.
- **Cái giá giấu trong biểu diễn thuần nhất**: `rho` không trực giao nên chuẩn vector đã mã hóa phình tuyến tính theo khoảng cách từ gốc dù điểm số bất biến — dời cảnh 0→1.000 m, `||q'||` đi 8,38→3.234, sai số điểm khi lưu float32 đi 8,6e-08→3,9e-04 (~4.500×). Bất biến sống nhờ triệt tiêu số lớn; đặt gốc tọa độ xa cảnh (GPS/UTM thay vì gốc cục bộ) là tự phá độ chính xác. **QK-norm phá bất biến thẳng tay**: chuẩn hóa q/k sau mã hóa làm điểm đổi 0,30 dưới biến đổi toàn cục — thói quen ổn định huấn luyện phổ biến xung đột trực tiếp với tính chất paper quảng bá.
- **Hệ số tỉ lệ `s` là núm vặn thật**: `s` 0,1→30, chuẩn `||q'||` 53,98→6,52 còn độ nhạy điểm khi key dời 0,1 m giảm đúng tỉ lệ nghịch 8,10→0,027; bất biến giữ ở mọi `s`. Chọn `s` cỡ thang độ dài cảnh là cách giữ chuẩn vừa phải mà không mất hình học tương đối.
- **Chi phí tuyến tính đúng như khẳng định**: mã hóa q/k N=256/1.024/4.096 tốn 13,9/55,4/227,3 ms, trong khi dựng ma trận bias theo cặp N=256 đã 3.016 ms và 65.536 float (N=4.096 là 16,8 triệu float, ngoại suy ~770 s ở Python thuần) — phân tích biểu diễn biến bài toán O(N²) thành O(N·d) mà không xấp xỉ.
- **Nhiễu tư thế truyền thẳng vào điểm**: nhiễu vị trí sigma 0,001/0,01/0,05/0,2 m cho |Δđiểm| TB 0,0075/0,0748/0,374/1,496 — tuyến tính theo sigma, không có cơ chế tự sửa; RoPE 2D miễn nhiễm (Δ=0) chính vì mù. Chất lượng mã hóa bị chặn bởi chất lượng ước lượng độ sâu/tư thế đầu vào.

Giới hạn ghi rõ: biểu diễn thuần nhất 4×4 theo khối là bản thu nhỏ kiểm chứng được của "biểu diễn ma trận tổng quát" trong paper (chi tiết biểu diễn của tác giả chưa công bố trong abstract), nội dung q/k là vector Gaussian chứ không phải feature ảnh thật, và chưa đo chất lượng downstream — chỉ đo tính chất hình học/số học của mã hóa.


## v0.43.0 — Xếp hạng tiến độ robot: regression toàn cục vs preference cục bộ (mô phỏng RoboPRM)

RoboPRM (arXiv:2612.23627, nộp 2026-12-15) huấn luyện process reward model cho điều hướng robot bằng hai mục tiêu cùng lúc: hồi quy tiến độ toàn cục, và xếp hạng ưu tiên cục bộ giữa các ứng viên rẽ nhánh từ cùng một lịch sử (counterfactual rollout nhiễu hành động chuyên gia nhiều thang, nhãn subgoal từ simulator); tác giả báo xếp hạng cục bộ hơn model tiến độ tốt nhất trước 15,7 điểm trên LIBERO, scorer plug-and-play tăng thành công vòng kín tối đa 7,2 điểm. Mô phỏng rút cơ chế xuống scorer tuyến tính 3 đặc trưng `(progress_obs, alignment, spurious)`: mỗi nhóm K ứng viên chia sẻ lịch sử, mỗi ứng viên có `delta` tiến độ thật, `quality` căn chỉnh cục bộ mà nhãn tiến độ không chứa, và phạt trượt nặng khi quality dưới ngưỡng; utility thật = `delta + 0,08·quality − 0,2·trượt`. Đối chứng: `global` hồi quy nhãn tiến độ, `local` pairwise logistic trên cặp cùng lịch sử, `combined` cả hai, `utility_regression` hồi quy thẳng utility oracle, `cross_history` xếp hạng cặp khác lịch sử.

```python
import random
from algo_playground import make_prm_groups, train_scorer, prm_evaluate

train = make_prm_groups(random.Random(0), 400, 8)
test = make_prm_groups(random.Random(1000), 400, 8)
for method in ("global", "local", "combined"):
    w = train_scorer(method, train, seed=0)
    print(method, w, prm_evaluate(w, test))
```

### Benchmark (tái lập: `python benchmarks/bench_robo_prm.py`)

- **Mục tiêu huấn luyện quyết định, không phải kiến trúc** (3 seed, K=8): global pair_acc 0,626, regret best-of-8 0,116, chọn ứng viên trượt 22,3% — trọng số alignment học được đúng ~0,000 vì quality độc lập với nhãn tiến độ, regression không có lý do gì để nhìn nó. Local pair 0,848, regret 0,020, trượt 0%; combined tốt nhất 0,889 / 0,009 / 0% (oracle utility 0,131, combined đạt 0,123). Hồi quy thẳng utility oracle cũng chỉ 0,836 / 0,024, thua combined: nhãn tuyệt đối bắt model học cả offset lịch sử chung mà hiệu cặp cùng lịch sử triệt tiêu miễn phí.
- **Trọng số hai loss là núm vặn thật**: rank_weight 0→0,25→1→5 cho pair 0,631→0,870→0,890→0,868; quá nhỏ thì alignment không kịp học, quá lớn (25) huấn luyện phân kỳ ở lr cố định (pair 0,166, trượt 82%). Local thuần quá tay theo hướng ngược lại: trọng số alignment 2,18 so combined 0,19 — pairwise logistic không có thang tuyệt đối nên phóng đại đặc trưng quyết định nhãn cặp.
- **Lợi thế có điều kiện**: quality_weight=0 (quality vô ích) global thắng local 0,853 vs 0,814; quality nhỏ (0,02) regret local 0,038 gấp đôi global 0,019 vì quá trọng alignment; quality lớn (0,16) global sụp 0,584 / regret 0,247 còn combined 0,915 / 0,008. Xếp hạng cục bộ chỉ đáng khi khác biệt cục bộ thật sự quyết định kết quả.
- **Nhiễu đo alignment giết combined trước**: sigma 0→0,25→1→2, combined pair 0,923→0,890→0,282→0,374 (sụp dưới cả global 0,631, bất ổn huấn luyện khi đặc trưng nhiễu lớn ở lr cố định), local thoái hóa êm 0,872→0,853→0,727→0,640, sigma=4 mọi scorer dưới global. Scorer dùng để chọn hành động cần đặc trưng cục bộ đo được tử tế, không chỉ nhãn cặp.
- **Best-of-K khuếch đại cả lợi thế lẫn regret**: K=2→64 utility oracle 0,044→0,222, combined 0,040→0,201 (regret 0,004→0,021), global 0,055 ở K=2 chỉ lên 0,095 ở K=64 — thêm ứng viên không cứu scorer mù quality, nó chỉ cho scorer tốt nhiều thứ tốt hơn để chọn.
- **Cặp cùng lịch sử khử nhiễu ngữ cảnh, nhưng hiệu ứng nhỏ ở model tuyến tính**: train corr(ngữ cảnh, quality)=0,6, cross_history học trọng số spurious 0,096 vs local −0,006; test đảo dấu tương quan pair cross 0,814 vs local 0,819 — cơ chế có thật nhưng thiệt hại khiêm tốn, phần thắng chính của RoboPRM nằm ở mục tiêu preference chứ không phải khử nhiễu.
- **Vòng kín**: đích 1,1 trong 16 bước, best-of-8 mỗi bước — global thành công 29,7%, 3,22 lần trượt/episode; local 99,7% (10,40 bước), combined 100% (9,44 bước, oracle 8,82). Chọn sai ứng viên trượt lặp lại tích lũy thành thất bại nhiệm vụ, không chỉ regret từng bước.

Giới hạn ghi rõ: quality độc lập với tiến độ là giả định trung tâm (nếu quality tương quan tiến độ trong dữ liệu chuyên gia, regression toàn cục sẽ học nó gián tiếp), scorer tuyến tính 3 đặc trưng, utility dạng cộng + ngưỡng trượt là mô hình đồ chơi của subgoal simulator, và bất ổn ở nhiễu alignment lớn phụ thuộc optimizer/lr cố định chứ không phải tính chất của mục tiêu combined.

## v0.44.0 — Nhiều peer nghiên cứu qua bảng tin chung: trùng lặp, lease, đầu độc (mô phỏng Hydra)

Hydra / Hydra 1 Flash (Perplexity, model card 2026-12-16, https://huggingface.co/perplexity-ai/hydra-1-flash) hậu huấn luyện thuần RL một MoE 321B để nhiều peer chung trọng số tìm web/chạy code phối hợp bất đồng bộ qua bảng tin chung không giám sát nội dung tin; hãng báo WANDR K=1→4 mean reward 65,5%→80,6%, latency mô hình hóa 97→69,3 phút. Mô phỏng rút giao thức xuống bài toán thu thập 120 mảnh bằng chứng (giá trị/khối lượng việc/chủ đề lognormal), peer khác nhau tốc độ/đơn giá/kỹ năng theo chủ đề/xác suất trích xuất hỏng, tham lam theo mật độ giá trị trên ràng buộc đang binding (chi phí ở chế độ ngân sách, thời gian ở chế độ hạn chót). Bốn giao thức: `independent` không giao tiếp, `board` bảng tin chung (thấy bản đăng sau độ trễ), `lease` board + claim-lease có TTL, `lease_verify` thêm kiểm chứng chọn lọc mảnh giá trị cao. Bản đăng đầu tiên là chính thức (first-post-wins) nên bản hỏng đầu độc được bảng. `oracle_bound` là cận trên fractional-knapsack theo chi phí rẻ nhất từng mảnh.

```python
import random
from algo_playground import make_hydra_peers, make_hydra_shards, simulate_hydra_peers

shards = make_hydra_shards(random.Random(0))
peers = make_hydra_peers(random.Random(100), 4, skill_sigma=0.5)
for policy in ("independent", "board", "lease"):
    r = simulate_hydra_peers(shards, peers, policy, budget=40.0, seed=0)
    print(policy, round(r.reward, 2), r.duplicates)
```

### Benchmark (tái lập: `python benchmarks/bench_hydra_peers.py`)

- **Ngân sách cố định thì thêm peer không tự nó đáng** (5 seed, ngân sách 40): independent K=1→8 reward 113,79→77,25 (chi phí trùng lặp 30,79/40 — peer giống thứ tự tham lam giẫm chân nhau); board đỉnh ở K=2 (131,30) rồi giảm K=8 còn 110,96 vì trùng in-flight tăng theo K; lease tăng đơn điệu 113,79→135,32→141,88→143,17 nhưng bão hòa, và phần tăng đến từ đa dạng kỹ năng chứ không từ song song: skill_sigma=0 thì K=4 bằng đúng K=1 (112,21), sigma=1,0 thì 114,70→162,07. Cận oracle cũng tăng theo K (113,97→151,36) vì thêm peer là thêm lựa chọn kỹ năng rẻ cho từng mảnh — so reward với bound cùng K mới công bằng.
- **Hạn chót cố định thì thêm peer là mua thưởng bằng chi phí** (hạn chót 12): lease K=1→4→8 reward 62,84→149,93→167,59 nhưng chi phí 11,89→47,14→78,38, reward/chi phí giảm 5,28→3,18→2,14. Con số kiểu "K=4 reward +15 điểm, latency giảm" chỉ có nghĩa khi nói rõ ràng buộc nào đang binding.
- **Bảng tin xóa trùng lặp đã đăng, không xóa trùng lặp đang bay**: board K=4 còn 20,4 lần trùng (12,44 chi phí), lease độ trễ 0 đúng 0 lần trùng mọi K/seed. Nhưng độ trễ bảng 0,5 đã đưa lease về gần board (23,0 lần trùng, reward 141,88→124,44) và delay 4 lease/board gần như nhau (104,45/101,63) — claim chỉ chống trùng khi nó tới được peer khác trước khi peer đó quyết định.
- **Bảng không giám sát bị đầu độc, kiểm chứng toàn bộ lại quá đắt**: error 0,2 lease mất 16,0 mảnh chính thức hỏng, reward 141,88→111,19. Kiểm chứng mọi mảnh (25% chi phí trích xuất) ở error=0 là thuế thuần 121,57, và chỉ thắng lease ở error=0,4 (92,25 vs 90,85). Kiểm chứng chọn lọc mảnh giá trị ≥3 thắng từ error=0,1 (126,36 vs 125,63; error 0,2: 116,25; 0,4: 96,50) và gần như miễn phí khi không lỗi (138,72). Ngưỡng kiểm chứng tối ưu tăng khi lỗi hiếm — kiểm chứng là bảo hiểm, mua theo giá trị mảnh chứ không mua toàn bộ.
- **TTL ngắn là thuế, trừ khi peer treo hẳn**: không hang, TTL 0,5 reward 143,28 vs TTL vô hạn 149,93 (7,0 lần trùng vô ích — mảnh khác còn nhiều, straggler giữ một mảnh không chặn ai). Hang 5%/lần trích xuất thì TTL 2 thắng vô hạn 118,15 vs 114,39, nhưng thiệt hại chính là peer chết hẳn (reward sụp từ ~150 xuống ~115) chứ không phải mảnh bị khóa; TTL chỉ cứu phần khóa.
- **Peer đắt nên ngồi ngoài khi ngân sách binding**: 2 peer rẻ-chậm + 2 peer đắt-nhanh cùng ngân sách 40, cho tất cả làm reward 131,07 (bound 152,96); cho peer đắt ngồi ngoài (`min_efficiency_ratio=0,6`) reward 148,71 nhưng makespan 8,50→40,08. Mật độ tham lam của từng peer không tự sửa được chuyện này vì đơn giá nhân đều mọi mật độ của chính peer đó — quyết định điều phối nằm ở tầng dispatch, không ở tầng chọn mảnh.

Giới hạn ghi rõ: mảnh độc lập (không phụ thuộc/điều kiện tiên quyết giữa các mảnh, không giảm giá trị biên khi mảnh cùng chủ đề chồng nhau), peer tham lam biết đúng giá trị/khối lượng việc của mọi mảnh (nghiên cứu thật phải ước lượng), bản hỏng chỉ mất giá trị chứ không gây hại chủ động kiểu tin sai dẫn peer đi lạc, và peer treo là chết hẳn không hồi phục/thay thế.

## v0.45.0 — Ma sát capstan Euler–Eytelwein: khuếch đại hàm mũ, vùng chết, trượt từng phần (mô phỏng MuJoCo 4.2)

MuJoCo 4.2.0 (Google DeepMind, 2026-12-16, https://mujoco.readthedocs.io/en/latest/changelog.html) thêm ma sát capstan cho spatial tendon: khối ràng buộc `mjCNSTR_FRICTION_CAPSTAN` giữ tỉ lệ lực căng hai đầu dây trong giới hạn Euler–Eytelwein, có trong MJX/Warp; hãng báo `primalnoslip` nhanh 1,2–2,1× trên model ví dụ (số hãng công bố, chưa tự tái lập). Mô phỏng rút vật lý xuống dạng đóng: dây qua chuỗi đoạn tiếp xúc (mu, góc quấn beta), `M = sum mu_i*beta_i`, dính iff `exp(-M) <= T_load/T_hold <= exp(M)`. Trong tọa độ `u = integral mu dtheta`, profile `log T` là 1-Lipschitz — nên profile khi dính không duy nhất mà nhớ lịch sử nạp tải: đổi tải chỉ viết lại vùng trượt từng phần từ đầu tải lan vào, vùng dính giữ nguyên (hysteresis). Kèm creep mu tĩnh→mu động (thời gian tới trượt dạng đóng), độ tin cậy khi mu lognormal (xác suất giữ qua `math.erf`, phân vị mu), và gia tốc khi đã trượt với mu động.

```python
from algo_playground import Capstan, PartialSlip

c = Capstan.wraps(mu=0.2, n_wraps=2)
c.max_load(hold=10.0)        # 123,5 N: mỗi vòng nhân exp(2*pi*0.2) = 3,51
c.hold_range(load=10_000.0)  # (810, 123453): vùng chết rộng x152
ps = PartialSlip.from_impending(c, hold=10.0)  # profile sắp trượt
ps.set_load(ps.load * 0.5)   # vùng trượt ngược sâu 0,347/2,513 của tiếp xúc
```

### Benchmark (tái lập: `python benchmarks/bench_capstan.py`)

- **Khuếch đại hàm mũ, không tuyến tính**: lực giữ 10 N, mu=0,2: 1 vòng giữ 35 N, 2 vòng 123 N, 3 vòng 434 N, 5 vòng 5.355 N (×3,51/vòng); mu=0,3, 5 vòng giữ 123.916 N. Mô hình `F <= mu*N` với N cho trước không có cơ chế này vì lực pháp tuyến tự nó tỉ lệ lực căng — đó là toàn bộ điểm của capstan/tời quấn dây.
- **Vùng chết hai chiều rộng exp(2M)**: tải 10.000 N, mu=0,2, 2 vòng: mọi lực giữ trong [810, 123.453] N đều đứng yên (rộng ×152); dưới 810 N tải trượt xuống, trên 123.453 N lực giữ kéo ngược tải lên. Hạ tải có kiểm soát là giữ lực trong khoảng này, không phải "giữ càng chặt càng an toàn"; mu=0,3, 3 vòng khoảng rộng ×81.612.
- **Trượt từng phần + hysteresis**: từ sắp trượt (123,5 N), giảm tải còn 90/70/50/25/10% chỉ viết lại 2/7/14/28/46% chiều dài tiếp xúc phía tải (độ sâu đúng `log(tỉ lệ giảm)/2` theo tọa độ u), phần dính giữ nguyên profile cũ. Cùng đầu mút 10→50 N, profile nạp trực tiếp vs qua chu trình lên biên rồi xả khác nhau L1=0,932, lực căng điểm giữa 22,4 vs 35,1 N — ma sát tĩnh có trí nhớ, đảo chiều hoàn toàn phải quét qua toàn bộ vùng chết exp(2M).
- **Creep biến "đang dính" thành trượt có hẹn giờ**: mu tĩnh 0,30 suy giảm hàm mũ về mu động 0,20 (tau=60 s, 2 vòng): tỉ lệ tải/giữ 10 không bao giờ trượt (dưới giới hạn mu động 12,3), 15 trượt sau 111,9 s, 20 sau 57,4 s, 40 sau 4,0 s — dù cả bốn đều dính thoải mái ở giới hạn mu tĩnh 43,4. Kiểm tra tĩnh tại thời điểm nạp tải không nói gì về một phút sau.
- **Bất định mu bị số mũ khuếch đại**: mu lognormal trung vị 0,20, sigma log 0,35, cần giữ tỉ lệ 100: 2 vòng P(giữ)=4,2%, 3 vòng 28,4%, 4 vòng 59,9%. Thiết kế theo mu trung vị (3,66 vòng) giữ được đúng 50% số lần; độ tin cậy 95% cần thiết kế theo phân vị 5% của mu (0,112) → 6,52 vòng, gần gấp đôi. Hệ số an toàn trên lực không thay được hệ số an toàn trên mu vì mu nằm trong số mũ.
- **Thứ tự đoạn không đổi giới hạn nhưng đổi điểm nóng**: mu cao phía giữ vs phía tải cùng tải tối đa 41,1 N nhưng lực căng giữa 35,1 vs 11,7 N — áp lực/mòn cục bộ dời theo thứ tự, tổng M thì không. Khi đã trượt, lực hãm là `hold*exp(mu_kinetic*beta)` (66 N với giữ 10 N, mu động 0,15, 2 vòng): tải 100 N vẫn tăng tốc +1,71 m/s² ở m=20 kg, tải dưới 66 N tự hãm lại.

Giới hạn ghi rõ: dây mềm không khối lượng, mu không đổi theo áp lực/vận tốc trong từng đoạn, mô hình partial slip cứng (đổi tải nhỏ trong bao Lipschitz không viết lại profile trong — dây thật có độ giãn đàn hồi nên vùng trượt lan liên tục từ đầu tải), creep là một hàm mũ đơn tau, và chưa mô phỏng ràng buộc capstan trong solver Newton/CG như MuJoCo thật.

## v0.46.0 — False merge "my brother": bộ nhớ agent gộp nhầm người (mô phỏng arXiv:2612.25673)

"My Mom Is Not Your Mom" (arXiv:2612.25673v1, nộp 2026-12-16, https://arxiv.org/abs/2612.25673v1) đo lỗi tham chiếu phụ thuộc ngữ cảnh trong bộ nhớ agent: 120 cặp lịch sử hai người nói, "my brother" của hai người khác nhau bị gộp thành một thực thể; tác giả báo Graphiti lưu fact gộp/gán sai 39/120 ca diễn đạt tương đối vs 3/120 ca nêu tên rõ (+30,0 điểm %, 95% [+21,7; +39,2]), Cognee +13,3 điểm, Mem0 +6,7 điểm (số tác giả công bố, chưa tự tái lập). Mô phỏng rút gọn: mỗi speaker có 4 quan hệ (brother/mother/boss/roommate), mỗi quan hệ một thực thể thật với 4 thuộc tính; dòng mention tương đối ("my brother") hoặc nêu tên ("my brother Nam"); đối chứng store khóa cụm từ / khóa (speaker, relation) oracle / chỉ chuẩn hóa khi có tên / entity resolution theo nhất quán thuộc tính (lỏng và require_match) / đoán speaker theo recency khi mất metadata / phrase store kèm nhật ký provenance để sửa chữa.

```python
from algo_playground import PhraseStore, SpeakerStore, Mention

store = PhraseStore()
store.write(Mention(0, "brother", "city", "Hue"))
store.write(Mention(1, "brother", "city", "Vinh"))
store.query(0, "brother", "city")   # "Vinh": anh trai của speaker 0 bị ghi đè
SpeakerStore().query(0, "brother", "city")  # khóa (speaker, relation): không gộp
```

### Benchmark (tái lập: `python benchmarks/bench_false_merge.py`)

- **Khóa cụm từ gộp toàn bộ**: 4 speaker × 4 quan hệ, mention tương đối: phrase store còn 4 khóa cho 16 thực thể thật, purity 0,000, accuracy hỏi tương đối 0,375, swap 0,625 (trả thuộc tính của người khác); oracle khóa speaker 1,000/0,000. Thêm speaker accuracy sụp về phía 1/n (n=2: 0,556; n=8: 0,245; n=16: 0,216, phần dư trên 1/n là trùng giá trị tình cờ) còn swap leo 0,444 → 0,784.
- **Nêu tên cứu phía ghi, không cứu phía đọc**: named=1,0 purity 1,000 và hỏi nêu tên accuracy 1,000, nhưng hỏi tương đối accuracy 0,000 (fact nằm ở khóa tên, truy vấn "my brother" không thấy). named=0,5: purity 0,789, hỏi nêu tên 0,519, hỏi tương đối vẫn 0,362 — chuẩn hóa lúc ghi vô ích nếu lúc đọc vẫn nói tương đối mà không gắn speaker.
- **Entity resolution theo thuộc tính không cứu được**: consistency lỏng purity 0,065/15,6 khóa, require_match (chỉ gộp khi có bằng chứng dương) purity 0,733 nhưng vỡ thành 49 khóa cho 16 thực thể thật (mỗi thuộc tính một mảnh, và cập nhật thật — chuyển thành phố — trông hệt mâu thuẫn nên tách nhầm); accuracy cả hai ~0,36–0,38 ngang phrase store vì truy vấn tương đối vẫn mơ hồ giữa các thực thể đã tách. Tách phía ghi mà không có speaker phía đọc chỉ đổi lỗi gộp lấy lỗi phân mảnh.
- **Accuracy bị pool giá trị thổi phồng**: pool 2 giá trị accuracy 0,622 dù purity vẫn 0,000 (trùng tình cờ 50%); pool 8 còn 0,375. Benchmark bộ nhớ agent đo accuracy trên thuộc tính ít giá trị (giới tính, nhóm tuổi) sẽ che giấu false merge — phải đo purity/swap riêng.
- **Mất metadata speaker thì đoán không bù được**: recency guess accuracy 0,109 khi không biết speaker nào, 0,450 khi biết 50%, 0,691 khi biết 75%, chỉ 1,000 khi biết hết — quan hệ giữa hai lần nói của cùng speaker quá thưa để suy từ recency. Chuỗi quan hệ lồng nhau nhân lỗi: "my brother's wife's boss" depth 3 với 4 speaker P(ít nhất một mắt gộp nhầm)=0,984 theo dạng đóng 1−(1/n)^depth.
- **Chỉ provenance sửa được**: phrase store + nhật ký nguồn gốc từng fact tách lại khớp đúng ground truth; không nhật ký khôi phục được 0 thực thể vì giá trị bị ghi đè đã mất. False merge là lỗi không đảo ngược được nếu không giữ nguồn gốc — phòng bằng khóa (speaker, relation) rẻ hơn sửa.

Giới hạn ghi rõ: mention mang đúng một thuộc tính (hệ thật trích nhiều thuộc tính/câu nên consistency resolution có thêm bằng chứng), tên nêu ra duy nhất theo thực thể, giá trị thuộc tính tĩnh trừ ca cập nhật dựng tay, và chưa mô phỏng bước trích xuất LLM (paper đo cả lỗi trích xuất lẫn lưu trữ).

## v0.47.0 — Hogwild Hartigan k-means: chuyển từng mẫu, song song theo batch (mô phỏng arXiv:2612.24756)

"Hogwild Hartigan k-means" (arXiv:2612.24756v1, 2026-12-15, https://arxiv.org/abs/2612.24756v1): Lloyd kẹt ở phân hoạch khởi tạo ở chiều cao/nhiễu lớn, Hartigan chuyển từng mẫu khi SSE giảm thật nhưng tuần tự, Hogwild áp tiêu chí Hartigan cho mini-batch cập nhật đồng loạt trên snapshot cũ — đổi tính đơn điệu lấy song song, batch lớn dao động; tác giả báo GPU NMI ngang Hartigan CPU, nhanh ~100× ở chế độ nặng (số tác giả công bố, chưa tự tái lập). Mô phỏng: cụm Gaussian đẳng hướng tâm trên mặt cầu (tỉ lệ separation/noise quyết định chồng lấn, không phụ thuộc chiều), khởi tạo nhãn ngẫu nhiên, đối chứng Lloyd / Hartigan tuần tự / Hogwild batch 1–600, kèm biến thể tự thêm "guarded Hogwild" (kiểm delta SSE chính xác của cả batch từ tổng vector/tổng bình phương từng cụm, batch làm SSE tăng thì chia đôi đệ quy). NMI tự cài đo khôi phục cụm thật.

```python
from algo_playground import hartigan, hogwild, lloyd, make_blobs, random_labels

points, true_labels, _ = make_blobs(600, 8, 64, separation=0.7, seed=0)
init = random_labels(600, 8, seed=100)
lloyd(points, 8, init).sse                      # basin của Lloyd
hartigan(points, 8, init).sse                   # basin khác, thường tốt hơn
hogwild(points, 8, init, 16, seed=0).sse        # batch 16 trên snapshot cũ
hogwild(points, 8, init, 600, seed=0, guarded=True).sse  # đơn điệu trở lại
```

### Benchmark (tái lập: `python benchmarks/bench_hogwild_kmeans.py`)

- **Lloyd kẹt mà Hartigan thoát, ca tay**: điểm 0,1,2,3,5 nhãn [0,0,0,0,1] — mọi điểm đã ở tâm gần nhất nên Lloyd 0 moves, SSE 5,0; Hartigan chuyển điểm 3 (tâm hai cụm cùng dịch) SSE 4,0. Hệ số n/(n−1) trong delta Hartigan là phần Lloyd bỏ qua: điểm kéo tâm cụm mình về phía mình nên trông "gần nhà" hơn thật.
- **Basin do đường đi quyết định, không do polish**: n=600, k=8, nhãn ngẫu nhiên, 4 seed — d=64/sep=0,7 Lloyd SSE 40.101/NMI 0,936, Hartigan trực tiếp 38.422/0,983; d=128/sep=0,6: 78.315/0,953 vs 77.400/0,969; d=16/sep=0,8: 9.350/0,763 vs 9.307/0,782. Nhưng Hartigan polish *sau* Lloyd chỉ giảm SSE 0,07–0,17% (16–29 moves): tối ưu Lloyd gần tối ưu Hartigan cục bộ của chính nó, chỉ là basin tệ hơn. Muốn lợi thế Hartigan phải chạy Hartigan từ đầu, gắn thêm vào cuối Lloyd gần như vô ích.
- **Lợi thế lớn nhất ở vùng tách vừa**: d=64 quét separation 0,4→1,2, NMI Hartigan 0,799/0,975/1,000/0,982/0,937 vs Lloyd 0,773/0,925/0,938/0,947/0,935 — đỉnh chênh ở sep=0,7 (+0,062), hai đầu thu hẹp (quá chồng lấn thì không ai cứu được; tách rõ Lloyd vẫn kẹt basin nhưng NMI đã cao). Ở sep=1,2 SSE Hartigan thấp hơn hẳn (44.157 vs 46.472) mà NMI gần ngang — SSE và khôi phục cụm thật không cùng một trục.
- **Batch đổi vòng tuần tự lấy chất lượng, mượt tới một điểm**: d=64/sep=0,7, batch 1: SSE 37.884/NMI 1,000/2.000 rounds (mô hình song song); batch 4: 38.568/0,977/700; batch 16: 38.620/0,978/177 (+1,9% SSE, rounds giảm 11×); batch 64: 38.965/0,957/67; batch 200: 39.651/0,936/31; batch 600 (cả dữ liệu một snapshot): 38.967/0,958/12 nhưng dao động chu trình 1/3 seed, không hội tụ. Batch 4–16 SSE không bao giờ tăng theo batch mà chất lượng vẫn rớt — quyết định cũ không cần làm SSE tăng mới gây hại, nó chỉ chọn basin tệ hơn một cách đơn điệu.
- **Guarded cứu đơn điệu, không cứu basin**: kiểm delta chính xác + chia đôi batch bị từ chối (trung bình 3,0 batch ở batch=64, 2,0 ở batch=600) xóa mọi lần SSE tăng và chu trình dao động (hội tụ 3/3), rounds chỉ tăng 67→83 và 12→16; nhưng SSE cuối +2,84% so batch=1 *giống hệt* bản không guard ở cả hai cỡ batch. Đơn điệu là tính chất của quỹ đạo, không phải của điểm đến.

Giới hạn ghi rõ: cụm đẳng hướng cùng kích thước kỳ vọng, khởi tạo nhãn ngẫu nhiên (k-means++ sẽ đổi basin của cả hai), "rounds" là mô hình song song chứ không phải thời gian tường GPU, và guarded là mở rộng tự thêm không có trong paper.

## v0.48.0 — Sparse attention dùng chung danh sách key cho query lân cận (mô phỏng CubeSA, arXiv:2612.25814)

"CubeSA" (arXiv:2612.25814v1, 2026-12-16, https://arxiv.org/abs/2612.25814v1): sparse attention mức token cho DiT đa phương thức — query lân cận không–thời gian gom thành "cube" dùng chung một danh sách key chọn động bằng low-rank indexer, thay chọn theo block thô hay từng query; tác giả báo DiT nhanh 1,40–1,63×, PSNR hơn dynamic block sparsity 2,7–5,7 dB (số tác giả công bố, chưa tự tái lập). Mô phỏng tách cơ chế dùng chung ra đo riêng: query trên lưới 3D 4×8×8 với trường chủ đề trơn + nhiễu riêng từng query (`heterogeneity`), 520 key theo cụm chủ đề (xếp theo chủ đề để block key mạch lạc) + 8 key needle chỉ khớp một vùng nhỏ, full attention làm oracle. Bốn cách chọn: per-query top-k, block (chấm block bằng key trung bình, lấy nguyên block), cube dùng chung (gộp điểm mean/max/logsumexp), và tự thêm adaptive (chia đôi cube khi phương sai query vượt ngưỡng). Indexer low-rank mô hình bằng cơ sở PCA của key. Ba trục chi phí đếm tách bạch — loads/query (key phân biệt phải nạp), pairs/query (cặp attention tính), indexer/query — vì kết luận đổi theo trục giữ bằng nhau.

```python
from algo_playground import make_scene, select_cube, select_per_query, evaluate_cube_sa

scene = make_scene(seed=1)                       # 256 query, 520 key
evaluate_cube_sa(scene, select_per_query(scene, 16))          # loads/q = 16
evaluate_cube_sa(scene, select_cube(scene, 128, (2, 2, 2), agg="max"))  # loads/q = 16
```

### Benchmark (tái lập: `python benchmarks/bench_cube_sa.py`)

- **Cùng k thì dùng chung luôn thua, cùng loads thì thắng**: k=16, heterogeneity=0,35, 3 seed — per-query mass 0,607/err 0,631, cube 2×2×2 mean mass 0,438/err 1,211, block mass 0,226/err 1,833; nhưng cube nạp 2,0 key/query so 16,0 và indexer chấm 65 so 520 điểm/query. Giữ loads/query=16 bằng nhau, cube 8 query được k=128: mass 0,847 (max)/err 0,177, thắng hẳn per-query k=16 — cái lợi của dùng chung không nằm ở chọn giỏi hơn mà ở được chọn *nhiều hơn* trên cùng ngân sách nạp. Đổi lại pairs/query tăng 16→128: nếu nút thắt là FLOPs attention chứ không phải băng thông nạp KV, lợi thế biến mất. Cube 2×4×4 (32 query) k=128 chỉ loads 4,0/query mà mass 0,764, vẫn trên per-query loads 16.
- **Block thô thua cả hai trục**: block 16 lấy nguyên block mass 0,226 ở loads 18,4/query — tệ hơn cube ở mọi trục đo, vì một block mạch lạc theo chủ đề vẫn chứa phần lớn key không ai trong nhóm cần, và chấm bằng key trung bình pha loãng đúng key quan trọng. Đây là khoảng trống CubeSA nhắm vào, và mô phỏng tái hiện được thứ tự đó.
- **Heterogeneity là điều kiện sống còn**: cube mean k=16 mass 0,567 (het=0) → 0,438 (0,35) → 0,262 (0,8) → 0,171 (1,5), trong khi per-query chỉ 0,676 → 0,530. Nhưng ở cùng loads, cube max k=128 vẫn thắng per-query k=16 ở mọi mức het đo (mass 0,898/0,847/0,749/0,688 vs 0,676/0,607/0,540/0,530) — k lớn đệm được cả query khác nhau, ít nhất tới het=1,5 trong mô hình này.
- **Cách gộp điểm quyết định needle**: mean pha loãng key chỉ một query trong cube cần (needle recall k=16: mean 0,742, logsumexp 0,759, max 0,851; k=128: 0,947/0,953/1,000) và max cũng thắng mass/err ở k lớn (0,847/0,177 vs mean 0,833/0,215), chỉ thua err nhẹ ở k=16 (1,245 vs 1,211) vì max dành chỗ cho key của từng query riêng lẻ. Ca tay trong test: 1 query khớp needle + 7 query khớp key chung, k=1 mean chọn key chung, max chọn needle.
- **Indexer low-rank lỗi nặng, k lớn là đệm**: chiếu PCA rank 8 (dim 32) per-query k=16 mass sụp 0,607 → 0,311, needle 1,000 → 0,500; rank 2 mass 0,071. Nhưng cube max k=128 cùng indexer rank 8 mass 0,634 — vẫn trên per-query indexer đầy đủ k=16 (0,607) ở cùng loads. Chọn thừa rẻ hơn chọn đúng khi ngân sách nạp được chia sẻ; indexer học thật (không phải PCA) sẽ đỡ hơn, nhưng hướng đệm bằng k là thật.
- **Adaptive theo phương sai mua chất lượng bằng loads**: cube 2×4×4 max k=64 mass 0,610 ở loads 2,0 (het=0,35); adaptive ngưỡng 0,2 mass 0,802 ở loads 31,1, gần per-query k=64 (0,836, loads 64) với nửa loads; het=0 ngưỡng 0,2 mass 0,838 ở loads 15,8. Ngưỡng càng thấp càng trượt về per-query (het=0,8, ngưỡng 0,1: tách hết, bằng đúng per-query) — adaptive không phá được trade-off, nó chỉ tự chọn điểm trên đường cong theo độ giống nhau thật của query.

Giới hạn ghi rõ: query/key tổng hợp (trường sin trơn + cụm chủ đề), value gắn với chủ đề của key, indexer PCA thay indexer học, loads đếm key phân biệt mỗi nhóm chứ không mô hình cache phần cứng, và không có cross-attention đa phương thức như DiT thật.


## v0.49.0 — Tóm tắt chunk bị bỏ qua bằng khai triển Taylor (mô phỏng Facet, arXiv:2612.23927)

"Facet" (arXiv:2612.23927, nộp 2026-12-15, https://arxiv.org/abs/2612.23927): sparse attention lai giữ chunk bị bỏ qua dưới dạng tóm tắt — khai triển Taylor bậc hai của log-partition của chunk `L(q) = log Σ exp(q·k_i)` quanh một anchor query gần block query thật (một hàng attention chính xác tại anchor cho log-mass, tilted mean key/value, độ cong Cov_p[k], Jacobian đầu ra Cov_p[v,k]), tính lồi cho bracket tiếp tuyến/độ cong chứa log-mass thật, bound lỗi output từng hàng quyết định chunk nào tính chính xác; tác giả báo lỗi log-mass 0,091→0,014 so tóm tắt zero-query, hơn 1,0 điểm RULER-64K cùng chi phí, trong 0,2 điểm dense ở prefill 2,15× (số tác giả công bố, chưa tự tái lập). Mô phỏng tách cơ chế ra đo riêng: 16 chunk × 32 key cụm chủ đề, block 32 query quanh một hướng chung, anchor là trung bình block; đối đầu prune (exact top-r theo log-mass tại anchor, bỏ hẳn phần còn lại — chi phí xếp hạng tính cả), tóm tắt zero-anchor/tangent/diag/full-Hessian, và hybrid exact top-r theo đóng góp bound lỗi (share × bound) hoặc theo mass, phần còn lại tóm tắt. Chi phí đếm multiply-add gồm setup tóm tắt khấu hao theo block query — đúng chỗ cơ chế này có thể thua.

```python
from algo_playground import make_facet_scene, evaluate_facet, summarize_chunk, log_mass_bracket

scene = make_facet_scene(seed=1)                 # 16 chunk x 32 key, 32 query
evaluate_facet(scene, "prune", exact_budget=4)   # err 0,21
evaluate_facet(scene, "hybrid", exact_budget=4)  # err 0,0007
```

### Benchmark (tái lập: `python benchmarks/bench_facet.py`)

- **Tóm tắt thắng prune hai bậc độ lớn ở cùng ngân sách exact**: r=4/16 chunk, 3 seed — prune err 0,2148, hybrid 0,0007, hybrid-mass 0,0007; r=2 prune 0,6037 vs hybrid 0,0010; r=12 prune vẫn 0,0839. Lý do cấu trúc: mass bị prune mất nguyên vẹn (chunk bị bỏ giữ share thật, đầu ra renormalize trên phần còn lại), còn mass tóm tắt chỉ bị xấp xỉ. Ngay cả khi mass tập trung (center=4, query_scale=2) prune4 err 0,1266 vs hybrid4 0,0003; needle giấu trong chunk lệch hướng: zero-anchor 0,0331, full summary 0,0023, hybrid4 0,0008 thắng hybrid-mass 0,0010 (bound bắt được chunk needle mà mass share chưa lộ hết).
- **Anchor gần thắng zero-anchor, và bậc hai thắng tiếp tuyến ở log-mass**: một chunk, khoảng cách tới anchor 0,4 — lỗi log-mass zero 0,00317, tangent 0,00946, diag 0,00200, full 0,00012; ở 1,6: 0,01513/0,15160/0,03113/0,00905. Tangent một mình tệ hơn cả zero-anchor khi xa anchor (thiếu độ cong thì log-mass hụt hệ thống); toàn cảnh policy: lmErr zero 0,0009, tangent 0,0211, diag 0,0012, full 0,0001 — nhưng output err tangent 0,0020 gần diag 0,0019, vì lỗi log-mass chung cho mọi chunk triệt tiêu một phần khi renormalize.
- **Hessian đầy đủ có thể đắt hơn exact**: dim 16, chunk 32, Q=32 — summary full 12.928 ops/query vs exact 12.288, hybrid4 14.400; tangent 4.736 và diag 5.248 rẻ hơn exact 2,4–2,6× ở output err 0,0020/0,0019 vs full 0,0012. Bảng hòa vốn theo chunk: full chỉ thắng exact khi chunk đủ lớn hoặc block đủ dài (dim 16: chunk 256/Q=32 full 3.664 vs exact 6.144; chunk 32 cần Q=256: 451 vs 768), và thua nặng ở dim lớn (dim 64, chunk 256, Q=256: full 9.352 vs exact 18.432 còn thắng, nhưng Q=32: 42.112 thua 2,3×). Setup m·d² là cái giá giấu của "tóm tắt bậc hai"; diag giữ gần hết chất lượng đầu ra ở setup m·d.
- **Bound chứng nhận đúng nhưng lỏng ~1.354×**: summary-only bound 1,6555 so err thật 0,0012; dùng bound làm quy tắc dừng (hybrid tol) thì tol=1,0 đã exact 3,4/16 chunk, tol=0,1 exact 13,9/16 ở ops 18.034 > exact 12.288, tol=0,01 exact toàn bộ. Bracket log-mass cũng lỏng tương tự (khoảng cách 0,4: bề rộng 0,1527 so lỗi Taylor-2 0,00012, ~1.270×) vì bound dùng đường kính chunk (Popoviciu D²/4) thay độ cong thật dọc hướng δ. Giá trị thực của bound ở đây là *xếp hạng* chunk để exact (hybrid thắng/hoà hybrid-mass ở needle và query spread lớn: qSpread=1,0 hybrid4 0,0166), không phải chứng nhận tuyệt đối — muốn chứng nhận dùng được phải bound theo độ cong đo được, không theo đường kính.
- **Hai trục làm tóm tắt sụp**: query block tản (qSpread 0,05→1,0) full summary err 0,0001→0,1093, zero-anchor 0,0031→0,1193 — anchor cũ mất giá trị khi block không còn là một block, hybrid4 giữ 0,0166; key trong chunk tản (kSpread 0,1→1,2) full 0,0001→0,0214. Cả hai đều là ||δ|| và bán kính chunk trong bound — tóm tắt Taylor chỉ sống trong vùng lân cận mà khai triển còn đúng.

Giới hạn ghi rõ: key/value tổng hợp theo cụm, một anchor cho cả block (Facet thật chọn anchor theo block query của từng chunk), bound đường kính tự thêm để kiểm chứng được chứ không phải bound nguyên văn của paper, ops đếm multiply-add không mô hình băng thông nạp KV.


## v0.50.0 — Khám phá có kiểm toán độc lập (mô phỏng Audited Discovery, arXiv:2612.23740)

"Audited Discovery" (arXiv:2612.23740, nộp 2026-12-15, https://arxiv.org/abs/2612.23740): agent khoa học tự test hàng trăm giả thuyết rồi tự báo cáo nên claim sai nhiều — tách khám phá khỏi báo cáo: agent khám phá trên một phần dữ liệu và đăng ký claim ứng viên, audit độc lập test claim trên holdout và chọn báo cáo dưới kiểm soát FDR, protocol không phụ thuộc loại agent. Tác giả báo 18–66% claim tự báo cáo là sai trên 5 hệ agent synthetic/semi-synthetic, sau audit FDR quan sát tối đa 1,3%, cùng mức FDR audit báo nhiều phát hiện đúng hơn correction trên dữ liệu khám phá (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: 500 giả thuyết, tỉ lệ `pi1` hiệu ứng thật độ lớn `delta` (noncentrality toàn dữ liệu), chia khám phá `f` / holdout `1-f`, z một phía; peeking mô hình hóa bằng agent thử `tries` phân tích giữ p nhỏ nhất (null p khám phá thành Beta(1, tries), các biến thể vẫn mang tín hiệu thật — đơn giản hóa ghi rõ). Chiến lược: `self` tự báo cáo `p_disc < 0,05`, `bh_disc` Benjamini–Hochberg q=0,05 trên mọi p khám phá, `audit` đăng ký claim `p_disc < claim_alpha` rồi BH trên p holdout của riêng claim, `audit_bonf` Bonferroni trên claim, `audit_all` BH trên mọi p holdout không lọc claim, `bh_full` BH trên z gộp toàn dữ liệu (trần không-peek không-chia). Oracle: nhãn thật cho FDP chính xác, dạng đóng E[claim sai] `m0*(1-(1-alpha)**tries)` và power khám phá, BH toàn null có FDR đúng bằng q.

```python
from algo_playground import make_audit_scene, run_audit_average

run_audit_average(range(400))            # self FDR 0,390; audit FDR 0,018, true 16,4
run_audit_average(range(250), tries=10)  # peek 10 lần: self 0,782, bh_disc 0,432, audit 0,035
```

### Benchmark (tái lập: `python benchmarks/bench_audited_discovery.py`)

- **Tự báo cáo sai 39%, audit gấp đôi phát hiện đúng của correction trên dữ liệu khám phá**: m=500, pi1=0,10, delta=3, chia 50/50, 400 seed — self FDR 0,390 (34,3 đúng/22,2 sai), bh_disc FDR 0,047 nhưng chỉ 8,1 đúng, audit FDR 0,018 với 16,4 đúng, audit_bonf 5,4 đúng (FWER quá chặt), bh_full trần 30,5 đúng — chia dữ liệu trả giá gần một nửa phát hiện so gộp toàn bộ, nhưng đó là giá của việc agent đã nhìn dữ liệu khám phá. Audit bảo thủ hơn q danh nghĩa (0,018 << 0,05) vì pool claim đã giàu hiệu ứng thật.
- **Peeking phá mọi thứ trừ audit**: tries 1→2→5→10→20, self FDR 0,391→0,492→0,669→0,782→0,852, bh_disc 0,051→0,096→0,224→0,432→0,746 (BH trên dữ liệu đã peek mất bảo đảm), audit 0,016→0,021→0,033→0,035→0,044 vẫn dưới q=0,05 — p holdout của claim null vẫn đều bất kể claim được chọn thế nào. Peeking chỉ đánh thuế power audit qua pha loãng pool claim (56→338 claim, true 16,8→10,8 ở tries=20); peek nhẹ tries=2 còn tăng true 16,8→19,9 trong mô hình này vì biến thể phân tích vẫn mang tín hiệu thật và đăng ký thêm claim thật.
- **Hiệu ứng thật càng hiếm, tự báo cáo càng sụp**: pi1 0,30→0,01 self FDR 0,142→0,876, audit FDR 0,005→0,038 và true luôn gấp ~2–3× bh_disc (pi1=0,05: 7,1 vs 2,5; pi1=0,01: 1,0 vs 0,3) nhưng chỉ ~một nửa bh_full ở mọi pi1.
- **Tỉ lệ chia có cao nguyên tối ưu f=0,3–0,5, và lọc claim không phải lúc nào cũng tốt**: audit true f=0,1→0,3→0,5→0,9 là 9,0→16,8→16,8→1,0 (khám phá quá ít thì claim thật không được đăng ký, audit quá ít thì không đủ lực xác nhận). Ở f<=0,3, audit_all (BH mọi p holdout, bỏ lọc claim) thắng audit (f=0,1: 27,0 vs 9,0) vì khám phá yếu loại claim thật trước khi audit kịp xét; từ f=0,5 lọc claim thắng rõ (16,8 vs 8,3) vì BH trên 56 claim dễ hơn trên 500 giả thuyết.
- **Ngưỡng đăng ký claim tối ưu ở giữa**: claim_alpha 0,005→0,05→0,10→0,50 cho audit true 9,4→16,8→17,7→12,3, FDR 0,005→0,016→0,024→0,039 — đăng ký lỏng pha loãng pool làm ngưỡng BH chặt lại, đăng ký chặt bỏ sót claim thật; đỉnh quanh 0,10, lỏng gấp đôi ngưỡng báo cáo thông thường.
- **Toàn null và winner's curse**: pi1=0, 1.000 seed — self luôn báo ~24,8 claim sai (FDR 1,000), bh_disc/audit/audit_all/bh_full FDR 0,060/0,040/0,055/0,049 quanh q=0,05 đúng lý thuyết. Claim null ở tries=5 trông như hiệu ứng z_disc=2,09 nhưng z_audit=-0,01 (101 claim), claim thật z 3,29→2,13 — hiệu ứng báo cáo từ dữ liệu khám phá thổi phồng cả hai loại, chỉ holdout mới cho ước lượng không thiên lệch.

Giới hạn ghi rõ: giả thuyết độc lập, hiệu ứng thật cùng độ lớn delta, peeking là min của tries lần thử độc lập cùng mang tín hiệu (agent thật peek thích ứng theo kết quả trung gian), audit chỉ BH/Bonferroni trên claim chứ không dùng p khám phá làm trọng số, chưa mô hình chi phí thu thập holdout hay claim đăng ký có ngân sách top-K.

## v0.51.0 — Huấn luyện trên pool orchestration (mô phỏng MORL/D-MORL, arXiv:2612.24687)

MORL (arXiv:2612.24687, nộp 2026-12-15, https://arxiv.org/abs/2612.24687): huấn luyện RL agent trên một pool nhiều orchestration (ReAct, plan-search, plan-verify, ...) thay một orchestration cố định, các nhóm GRPO độc lập theo orchestration; D-MORL dùng Discounted-UCB phân bổ lại ngân sách rollout vì giá trị orchestration trôi theo năng lực policy — đơn giản thắng sớm chặn trần, phức tạp chỉ ích khi policy đủ giỏi, orchestration từng bị đánh giá thấp phải hồi sinh được. Tác giả báo hơn baseline một-orchestration cùng ngân sách rollout trung bình 5,3 điểm EM trên 7 benchmark Search QA, OOD multi-hop +7,8 Bamboogle/+5,7 MuSiQue (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: policy có kỹ năng ẩn `s` trong [0,1], orchestration `k` có ngưỡng `theta`, trần reward `ceil`, trần kỹ năng dạy được `cap`, xác suất thành công `p_k(s) = ceil/(1+exp(-a(s-theta)))`. Mỗi vòng ngân sách 16 nhóm GRPO (G=8 rollout/nhóm) phân bổ cho pool 5 orchestration bậc thang; tín hiệu học mỗi nhóm tỉ lệ phương sai reward trong nhóm nhân khoảng trống `cap - s` — nhóm chết (mọi rollout cùng kết quả, advantage GRPO = 0) không dạy được gì. Bộ phân bổ chỉ thấy reward trung bình của orchestration được cấp nhóm, ước lượng của orchestration bị bỏ rơi đóng băng trong khi kỹ năng trôi: `single`/`uniform`/`greedy`/`ucb`/`ducb` (D-MORL, số đếm phai theo gamma), cộng biến thể tự thêm `sig_ducb` (bandit theo tín hiệu ước lượng `p_hat(1-p_hat)` thay vì reward) và `softmax_sig` (phân bổ tỉ lệ kèm sàn khám phá). Oracle: DP trên lưới kỹ năng với động lực kỳ vọng, dạng đóng xác suất nhóm chết `p^G + (1-p)^G` và advantage thành công đơn độc `sqrt(G-1)`. Mọi bộ phân bổ rollout-matched.

```python
from algo_playground import make_pool, make_allocator, run_morl_average

pool = make_pool("ladder")
run_morl_average(pool, {"ducb": lambda: make_allocator("ducb", c=0.5, gamma=0.90),
                        "sig_ducb": lambda: make_allocator("sig_ducb", c=0.15, gamma=0.88)})
# ducb skill 0,685; sig_ducb skill 0,864 (oracle DP 0,990)
```

### Benchmark (tái lập: `python benchmarks/bench_morl.py`)

- **Bandit theo reward kẹt trần, discount cứu một phần, chia đều thắng D-UCB theo reward ở kỹ năng cuối**: 60 vòng, 40 seed — single0/greedy skill 0,380 (đúng cap của orchestration đơn giản, greedy dồn 99% ngân sách vào đó vì reward 0,61 của nó vẫn cao nhất trong tầm nhìn đóng băng), ucb 0,394, ducb (gamma=0,90) 0,685 với train reward cao nhất 0,647, uniform 0,761 nhưng train reward chỉ 0,317 và 40,8% nhóm chết, sig_ducb 0,864 với 4,8% nhóm chết, softmax_sig 0,786, oracle tín hiệu 0,990 (DP kỳ vọng cũng 0,990, lịch tối ưu leo bậc thang vòng 0/4/10/15/20). Single tốt nhất biết trước (single1) chỉ 0,579 — pool thắng mọi orchestration cố định, nhưng *cách phân bổ* quyết định thắng bao nhiêu.
- **Phân bổ theo pha cho thấy discount leo bậc chậm**: ducb share vòng 0–19 là 90% orchestration 0, vòng 20–39 chuyển 77% sang orchestration 1, vòng 40–59 chia 48/48 cho orchestration 1–2 và không bao giờ chạm bậc 3–4 trong 60 vòng; sig_ducb chạm bậc 3–4 ở pha cuối (25%/20%) nhưng vẫn để 45% ngân sách ở orchestration 0 vì `p_hat(1-p_hat)` của nó vẫn gần cực đại (p≈0,61) trong khi tín hiệu thật bằng 0 trên cap — ước lượng tín hiệu không nhìn thấy cap, đó là khoảng cách 0,864 vs oracle 0,990.
- **Gamma là núm hồi sinh, gamma=1 sụp về greedy**: ducb skill gamma 1,00→0,97→0,93→0,90→0,85→0,75 là 0,380→0,484→0,650→0,685→0,679→0,688 (train reward đỉnh ở gamma=0,90), sig_ducb 0,380→0,404→0,744→0,862→0,901→0,905 — quên nhanh hơn vẫn tốt trong chân trời này vì ước lượng cũ sai hệ thống theo hướng bi quan với orchestration khó. Ước lượng trung bình không đổi khi phai (cả tử và mẫu cùng nhân gamma), chỉ bonus khám phá lớn lại.
- **Pool thiếu cầu nối thì không bộ phân bổ nào cứu được, và sig_ducb thua uniform khi cầu nối quá khó lúc đầu**: pool gap (đơn giản + sâu nhất) oracle kỳ vọng cũng chỉ 0,398 — orchestration sâu chết tín hiệu ở kỹ năng 0,38. Pool bridge (3 bậc) oracle 0,983 nhưng sig_ducb chỉ 0,404 thua uniform 0,673 (nhóm chết 45,6%): cầu nối có p≈0,001 lúc đầu nên tín hiệu ước lượng ≈0 và bonus c=0,15 không đủ vượt tín hiệu 0,21 của bậc đơn giản — thang khám phá phải khớp thang tín hiệu, chia đều thì thô nhưng không bao giờ mù hẳn.
- **Nhóm GRPO lớn thắng ở cùng ngân sách rollout**: G=2/4/8/16/32 (128 rollout/vòng) sig_ducb skill 0,621/0,733/0,864/0,916/0,917, nhóm chết 53,9%→2,2% — dạng đóng `p^G+(1-p)^G` cho p=0,05 là 0,905 ở G=2 còn 0,194 ở G=32. Bão hòa từ G=16 vì số nhóm/vòng còn 8 khiến ước lượng phân bổ thô lại. Ngược lại oracle chết 18,1% nhóm ở pha cuối vì p→0,97 mọi rollout cùng thành công — tín hiệu chết ở cả hai cực.
- **Sự cố công cụ và prompt dị thể**: orchestration 2 sụp (p nhân 0,05) vòng 20–39 rồi hồi phục — sig_ducb 0,864→0,719, uniform 0,761→0,689, ducb 0,685→0,662, ucb không đổi 0,394 vì nó chưa bao giờ dùng orchestration đó. Prompt dị thể sigma 0→0,15 gần như không đổi uniform (0,761→0,765) nhưng làm sig_ducb tụt 0,864→0,770 và nhóm chết tăng 4,8%→10,9% — ước lượng tín hiệu nhạy với nhiễu độ khó prompt hơn chia đều.

Giới hạn ghi rõ: kỹ năng một chiều và tín hiệu học là proxy phương sai nhân khoảng trống cap (GRPO thật còn chuẩn hóa advantage, cắt tỉa, KL), orchestration không có chi phí token/độ trễ khác nhau, không nhiễu chuyển giao âm giữa orchestration, bộ phân bổ chỉ quan sát reward trung bình chứ không quan sát advantage/nhóm chết trực tiếp.

## v0.52.0 — Chứng nhận sparse attention bằng shadow key (mô phỏng Penumbra, arXiv:2612.23910)

Penumbra (arXiv:2612.23910v1, nộp 2026-12-15, https://arxiv.org/abs/2612.23910v1): sparse attention chứng nhận khối lượng softmax giữ lại — bound theo tóm tắt nhiều key quá lỏng buộc tính exact phần lớn key, Penumbra giữ "shadow key" 4-bit cho từng key kèm norm sai số lượng tử hóa của chính nó nên mỗi key bỏ qua có khoảng điểm rộng đúng bằng sai số của nó, branch-and-bound trên cây chunk ngữ nghĩa chọn tile tính exact, chứng nhận xác định theo từng hàng query. Tác giả báo Llama-3.1-8B-Instruct ở tau=0,90 chỉ tính exact 31,8% attention so 72,6% tree-bound thuần, prefill nhanh 2,02x (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: 512 key trong 16 cụm ngữ nghĩa, dim 32, query gần tâm cụm. Shadow key lượng tử hóa đều từng kênh `bits` bit (scale theo từng key, hoặc một scale chung toàn tensor), khoảng điểm `q.k_hat/sqrt(dim) +- ||q||.e/sqrt(dim)` với `e = ||k - k_hat||` (Cauchy–Schwarz) luôn chứa điểm thật. Chọn tập exact tham lam theo cận trên giảm dần tới khi `sum_S exp(s) / (sum_S exp(s) + sum_ngoài exp(upper)) >= tau` — khi đó khối lượng giữ thật chắc chắn >= tau. Đối chứng: `tile` (bound tâm+bán kính chunk, chọn nguyên tile), `shadow_topk` (chọn theo điểm shadow, không khoảng, không chứng nhận), `oracle` (ít key exact nhất đạt tau, sàn của mọi chứng nhận). Chi phí đếm tách bạch: shadow vẫn chấm điểm mọi key ở độ chính xác thấp (160 bit/key ở 4-bit gồm norm+scale, so 512 bit fp16), phần tiết kiệm là tính exact + nạp V của key bị bỏ.

```python
from algo_playground import make_penumbra_scene, run_penumbra_average, select_penumbra, select_tile

scene = make_penumbra_scene(seed=1)
run_penumbra_average(scene, {"penumbra4": lambda s, q: select_penumbra(s, q, 4, 0.90),
                             "tile": lambda s, q: select_tile(s, q, 0.90)})
# penumbra4 exact 26,2% retained 0,941; tile exact 66,4% retained 0,991 (oracle sàn 16,6%)
```

### Benchmark (tái lập: `python benchmarks/bench_penumbra.py`)

- **Shadow key từng key thắng bound chunk cùng hướng paper**: tau=0,90 — oracle sàn exact 16,6%, penumbra 4-bit 26,2% (retained thật 0,941, min 0,934, chứng nhận không bao giờ vi phạm), tile bound tâm+bán kính 66,4%, shadow 2-bit 78,8% (khoảng quá rộng), shadow 8-bit 17,1% gần sàn oracle. Paper báo 31,8% vs 72,6% trên Llama-3.1-8B — mô hình đồ chơi tái lập được thứ tự và khoảng cách tương đối, không phải con số tuyệt đối.
- **Độ tản cụm giết bound chunk, shadow không quan tâm**: spread 0,15→0,35→0,70 tile exact 38,3%→66,4%→93,4% (bán kính tile phình, một key xa tâm làm lỏng bound mọi key trong tile) trong khi penumbra4 đứng 26,7%→26,2%→24,3% và oracle còn giảm 17,3%→14,7%. Bound dùng chung trả giá theo key tệ nhất trong chunk; bound từng key trả giá theo sai số của chính nó.
- **Cái giá giấu: Cauchy–Schwarz lỏng ~sqrt(dim)**: bề rộng khoảng 4-bit trung bình 0,961 nhưng độ lỏng trung vị `||q||.e / |q.(k-k_hat)|` là 8,5x ở dim 32 (4,0x ở dim 8, 16,9x ở dim 128) vì sai số lượng tử gần trực giao với q — khoảng đúng nhưng bảo thủ theo chiều, và đó là lý do penumbra4 giữ thừa 0,941 thay vì đúng 0,90. Số bit là núm đổi lưu trữ lấy độ chặt: 2/3/4/6/8-bit exact 78,8/39,6/26,2/18,6/17,1% ở 96/128/160/224/288 bit/key — 4-bit là điểm gãy, thêm bit sau đó mua rất ít.
- **Không khoảng thì không chứng nhận**: shadow_topk chọn đúng 16,6% key như oracle và retained trung bình 0,902 nhưng min 0,898 < tau (tau=0,5: min 0,482) — ước lượng đạt tau không có nghĩa thật đạt tau, và không có tín hiệu nào báo khi nó trượt. Chứng nhận mua bảo đảm bằng ~10 điểm phần trăm key exact thêm.
- **Bẫy norm sai số và scale chung**: lưu norm sai số thiếu 30% khoảng vẫn chứa mọi điểm thật (độ lỏng Cauchy–Schwarz hấp thụ), thiếu 60% bắt đầu vi phạm 2,0% khoảng, norm=0 chứng nhận vẫn báo đạt 100% trong khi min retained 0,899 < 0,90 — chứng nhận nói dối lặng lẽ, phải làm tròn norm lên. Một kênh outlier x30 phá scale chung toàn tensor: bề rộng khoảng 0,977→9,584, exact 20,1%→93,0% (chứng nhận vẫn đúng, chỉ đắt) — scale theo từng key là bắt buộc, không phải tối ưu tùy chọn.
- **Tau cao thì mọi chứng nhận đều đắt**: tau 0,5/0,9/0,99/0,999 penumbra4 exact 4,0/26,2/70,1/92,3% (oracle 2,9/16,6/60,3/89,1%, tile 20,3/66,4/94,1/99,6%) — phần đuôi khối lượng nằm ở nhiều key điểm thấp mà bound không loại được, khoảng cách penumbra–oracle co lại khi tau→1 vì cả hai cùng phải lấy gần hết.

Giới hạn ghi rõ: key cụm Gaussian và query gần tâm cụm (attention thật có cấu trúc vị trí/đầu khác nhau), chọn tham lam theo cận trên thay branch-and-bound cây chunk của paper, không đếm chi phí chấm shadow trên phần cứng thật (ops độ chính xác thấp rẻ hơn nhưng không miễn phí), V không lượng tử hóa.

## v0.53.0 — Hợp nhất expert RL: drift siêu cộng tính + selective reversion (mô phỏng Merging RL Experts, arXiv:2612.24751)

Merging RL Experts (arXiv:2612.24751v1, nộp 2026-12-15, https://arxiv.org/abs/2612.24751v1): cộng cập nhật trọng số nhiều expert RL độc lập giữ năng lực chuyên biệt nhưng độ lệch phân phối miền tổng quát tăng siêu cộng tính — KL hợp nhất 1,21–1,97× tổng KL từng expert — tập trung ở tập nhỏ tọa độ nhạy dùng chung; selective reversion đưa riêng tọa độ nhạy về gốc giảm drift 60–80%, vượt uniform scaling cùng dịch chuyển tham số (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: dim 384, K=4 expert, mỗi expert có tín hiệu kỹ năng trên khối riêng rời nhau 48 tọa độ + cú đẩy tương quan `rho` trên 24 tọa độ nhạy dùng chung (Fisher trung vị 8 so 0,4 khối riêng) + nhiễu nhỏ. Drift miền tổng quát `D(delta) = 0.5 * sum f_i delta_i^2` (xấp xỉ KL bậc hai), retention `1 - L_k(delta)/L_k(0)` với loss toàn phương quanh cập nhật của chính expert. Đối chứng: `sum`/`average`/`uniform` alpha, `ties` (cắt top-keep, bầu dấu, trung bình rời), `dare` (bỏ ngẫu nhiên + phóng đại), `revert_*` đưa m tọa độ về gốc chọn theo độ nhạy thuần `f_i` / điểm tham `f_i delta_i^2` / `|delta_i|` / ngẫu nhiên / oracle biết đúng tập nhạy; so cả cùng độ dịch chuyển L2 như paper.

```python
from algo_playground import make_expert_merge_scene, merge_revert, merge_sum, run_expert_merge_average

scenes = [make_expert_merge_scene(seed=s) for s in range(20)]
run_expert_merge_average(scenes, {"sum": merge_sum,
                                  "revert": lambda s: merge_revert(s, 24, "sensitivity")})
# sum drift 1,625 retention 0,912; revert drift 0,485 (-70%) retention 0,960
```

### Benchmark (tái lập: `python benchmarks/bench_expert_merge.py`)

- **Siêu cộng tính sinh hoàn toàn từ tọa độ dùng chung**: K=4 tỉ số drift hợp nhất/tổng drift từng expert đo 1,694, dạng đóng `1 + share_nhạy*(K-1)*rho` dự đoán 1,725 (share nhạy một expert 0,483 nhưng sau cộng chiếm 0,685 drift). `rho=0` (cú đẩy độc lập) tỉ số 1,029 gần cộng tính, `rho=1` lên 2,287; K=1→8 tỉ số 1,000→2,531 và retention của sum rơi 1,000→0,657 vì tọa độ nhạy bị overshoot K lần — thêm expert không chỉ thêm drift mà còn ăn retention, reversion ở K=8 giữ retention 0,916.
- **Selective reversion cắt 70% drift và tăng retention**: revert 24 tọa độ theo độ nhạy drift 1,625→0,485, retention 0,912→0,960 (bỏ overshoot nên kỹ năng còn tốt hơn sum); revert nửa tập (m=12) drift còn 0,759 retention 0,939. Cùng độ dịch chuyển L2, uniform scaling drift 1,454 (gấp 3,0×) ở retention thấp hơn 0,919 — co đều trả giá trên mọi tọa độ kỹ năng, reversion chỉ chạm tọa độ nó đưa về gốc. Đúng thứ tự paper báo (giảm 60–80%, vượt uniform cùng dịch chuyển).
- **Cách chọn tọa độ quyết định tất cả**: độ nhạy thuần `f_i` gần như oracle (drift 0,485/retention 0,960 so oracle 0,486/0,961, trúng 23,9/24 tọa độ nhạy); điểm tham `f_i delta_i^2` giảm drift sâu hơn (0,360) nhưng cắn tọa độ kỹ năng `|delta|` lớn nên retention sụp 0,753 (chỉ trúng 14,8/24); xếp theo `|delta_i|` mù Fisher drift 0,882 retention 0,502; ngẫu nhiên gần như vô ích 1,531. Nhận diện *tọa độ nhạy* khác tối ưu *drift từng bước* — cái sau tham và trả bằng kỹ năng.
- **TIES mạnh bất ngờ, DARE trả thuế phương sai**: ties keep=0,2 drift 0,607 retention 0,971 (cú đẩy nhạy nhỏ nên bị cắt mất, kỹ năng lớn được giữ; cùng L2 drift 0,669 retention 0,970 — frontier khác reversion chứ không thua hẳn). DARE không thiên lệch theo kỳ vọng nhưng E[drift] có thuế phương sai dạng đóng khớp Monte Carlo (drop 0,9: 0,542/0,527 so average 0,073) và retention âm -0,142 vì tọa độ kỹ năng của một expert bị phóng đại 10× rồi chia K — bỏ ngẫu nhiên cần kèm cắt/bầu dấu như DARE+TIES gốc, đứng một mình nó phá kỹ năng rời.
- **Fisher nhiễu thoái hóa êm, kỹ năng trên tọa độ nhạy vẫn được bảo vệ**: Fisher ước lượng nhiễu lognormal sigma 0,5/1,0/2,0 drift revert 0,508/0,616/1,087 (sigma=2 vẫn hơn sum 1,625) — nhận diện tọa độ nhạy không cần Fisher chính xác tuyệt đối. Khi kỹ năng thật nằm trên tọa độ nhạy (overlap_w=1, skill 0,03→0,10) sum retention sụp 0,583→-0,175 còn reversion giữ 0,886→0,631 ở drift ~0,47 không đổi: sum overshoot tọa độ nhạy K lần nên đưa về gốc vẫn gần đích hơn cộng dồn, reversion chỉ thua khi K nhỏ hoặc kỹ năng nhạy là phần lớn năng lực.

Giới hạn ghi rõ: drift là xấp xỉ KL bậc hai quanh gốc (KL thật bão hòa/phi tuyến ở dịch chuyển lớn), khối kỹ năng rời nhau hoàn toàn và cú đẩy nhạy cùng hướng là giả định trồng sẵn theo cơ chế paper mô tả — expert thật chồng lấn kỹ năng và Fisher ước lượng từ dữ liệu miền tổng quát có sai số cấu trúc, không chỉ nhiễu lognormal; retention là loss toàn phương đồ chơi, không phải benchmark năng lực.

## v0.54.0 — Prior latent thích ứng theo quan sát (mô phỏng ADAPT-M, arXiv:2612.25728)

ADAPT-M (arXiv:2612.25728v1, nộp 2026-12-16, https://arxiv.org/abs/2612.25728v1): action head kiểu ACT/CVAE huấn luyện posterior `q(z | a, o)` thấy hành động thật nhưng suy luận phải lấy mẫu từ prior; prior cố định `N(0, I)` không phụ thuộc quan sát nên lệch train–inference. Prior thích ứng `p(z | o)` dự đoán thống kê latent từ quan sát; tác giả chứng minh KL kỳ vọng tách hạng thông tin có điều kiện không khử được + hạng xấp xỉ prior khử được, họ thích ứng chứa prior cố định thì KL không lớn hơn, và báo SFT LIBERO 94,8%→97,5%, RoboTwin 2.0 58,3%→65,8% chỉ đổi prior (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: quan sát `x` quyết định trung bình latent `mu(x) = A x` (phương sai từng chiều `tau^2`), phong cách ẩn `m ∈ {+1, −1}` không thấy trong quan sát dịch posterior thành `N(mu(x) + m·v, sigma_q^2 I)`, decoder trực giao nên hành động = latent, thành công khi mẫu prior vào bán kính `r` quanh một tâm phong cách. Đối chứng: `fixed` N(0,I), `var_only` khớp phương sai biên, `mean_only` trung bình thích ứng phương sai 1, `adaptive` đẳng hướng tối ưu, `adaptive_diag` phương sai từng chiều, `learned` ridge từ demo, `shrunk` co trung bình nhiễu; lấy mẫu so cắm thẳng trung bình prior; KL kỳ vọng dạng đóng + `I(z; m | x)` tính số 1D dọc `v`.

``python
from algo_playground import make_adapt_scene, adaptive_diag_prior, adapt_success_rate, expected_kl_fixed

scene = make_adapt_scene()
expected_kl_fixed(scene)                                  # 5,430 nats
adapt_success_rate(scene, adaptive_diag_prior(scene))     # ~0,457 (fixed ~0,106)
adapt_success_rate(scene, adaptive_diag_prior(scene), deterministic_mean=True)  # 0,000
``

### Benchmark (tái lập: `python benchmarks/bench_adapt_m.py`)

- **Prior cố định trả phí cho thông tin nó không dùng được**: E KL fixed 5,430 vs adaptive_diag 2,512, thành công lấy mẫu 0,106 vs 0,457 (trần posterior 0,994). Khoảng cách fixed−mean_only đúng `0,5·L·tau^2`: tau 0→2 KL fixed 3,430→11,430 thành công 0,234→0,032 trong khi adaptive đứng yên 2,512/0,457 — quan sát càng giàu thông tin prior cố định càng thiệt, đúng cơ chế paper chỉ ra. Chỉ khớp phương sai biên (`var_only` 4,930/0,073) gần như vô ích, chỉ đúng trung bình (`mean_only` 3,430/0,234) lấy gần hết phần KL nhưng phương sai từng chiều mới lấy phần thành công còn lại (diag 0,457 vs đẳng hướng 0,253).
- **Phân rã KL: hạng không khử được bão hòa, giá xấp xỉ Gaussian thì không**: `I(z; phong cách | quan sát)` tăng 0→0,6931 = ln2 (một bit) khi `||v||` 0→1,7 rồi đứng yên, nhưng KL của prior Gaussian khớp moment vẫn tăng 2,512→4,867 ở `||v||=4` — phần chênh là giá của việc xấp xỉ hỗn hợp hai mode bằng một Gaussian, không prior Gaussian theo quan sát nào khử được. Muốn khử phải prior đa mode, không phải prior thích ứng tốt hơn.
- **Cắm trung bình prior rơi đúng giữa hai mode — và ít dữ liệu lại cứu nó**: cắm `z = mu(x)` cách cả hai tâm đúng `||v||=1,7 > r=1,5` nên thành công 0,000 dù trung bình hoàn hảo. Nhưng prior học bằng ridge từ 20 demo cắm trung bình thành công 0,844, 100 demo 0,515, 10.000 demo 0,001 — trong khi KL cải thiện đơn điệu 2,988→2,513 và lấy mẫu ổn định ~0,46. Cơ chế: nhãn huấn luyện nhiễu đúng `m·v` nên sai số trung bình học được nằm dọc hướng phong cách, vô tình chọn một mode; dữ liệu nhiều xóa sai số đó và trung bình tiến về điểm giữa hai mode. Triển khai cắm-trung-bình (kiểu z=0 của ACT) đo trên ít demo sẽ cho kết luận ngược với khi scale dữ liệu.
- **Tối ưu KL ≠ tối ưu thành công ở phương sai prior**: phương sai khớp moment tối ưu KL (3,415) lấy mẫu quá tản, co còn 0,2× thành công 0,253→0,380 dù KL tệ đi 3,415→8,196; co quá 0,05× thành công lại rơi 0,251 về phía cắm-trung-bình 0. Ngân sách KL trong huấn luyện CVAE và bán kính thành công lúc triển khai kéo phương sai prior về hai phía.
- **Nhiễu quan sát giết lợi thế thích ứng, co trung bình cứu một phần**: obs_noise 0→1,5 thành công diag 0,457→0,069, qua fixed 0,106 ở khoảng 1,2 — prior thích ứng tin quan sát mù quáng thì tệ hơn không tin. Trung bình ước lượng nhiễu `eps` nên co theo `alpha* = tau^2/(tau^2+eps^2)` (eps=1: alpha*=0,5 KL 4,540 vs không co 5,668, co về 0 là 5,662 — ước lượng nhiễu bằng tín hiệu thì dùng nửa vẫn hơn bỏ hẳn).
- **Chiều latent khuếch đại mọi thứ**: L 2→16 KL fixed 3,438→17,386 thành công 0,509→0,000, diag 1,522→5,002 và 0,805→0,007 — cả hai sụp theo chiều vì bán kính cố định, nhưng prior cố định sụp trước một bậc chiều; cắm trung bình fixed ở L=8 (0,044) còn thắng lấy mẫu fixed (0,004) vì mẫu N(0,I) tự thêm nhiễu xa tâm.

Giới hạn ghi rõ: latent Gaussian một phong cách nhị phân, decoder trực giao và bán kính thành công là đồ chơi — policy thật có decoder phi tuyến hấp thụ một phần lệch prior, phong cách liên tục/đa chiều và prior thích ứng là mạng nơ-ron chứ không phải ridge; tỉ lệ thành công tuyệt đối không so với LIBERO/RoboTwin, chỉ thứ tự và cơ chế (phí thông tin quan sát, bão hòa ln2, cắm-trung-bình giữa mode, sai số dọc phong cách) là khẳng định của mô phỏng.


## v0.55.0 — Gán danh tính đa góc nhìn = Minimum Cost Multicut (mô phỏng arXiv:2612.23742)

"Learning Affinities, Optimizing Identities" (arXiv:2612.23742v2, nộp 2026-12-15, sửa 2026-12-16, https://arxiv.org/abs/2612.23742v2): gán danh tính nhất quán cho mask vật thể đa góc nhìn được đặt thành bài toán tổ hợp — đồ thị nút là mask, cạnh là affinity từng cặp, lời giải là phân hoạch tối ưu toàn cục (Minimum Cost Multicut), transformer học affinity "không thiên lệch" từ ngoại hình + hình học chỉ trên dữ liệu trong nhà tổng hợp. Abstract không đưa số cụ thể; tác giả khẳng định clustering hơn heuristic và SOTA zero-shot hạ nguồn (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: 40 mask thuộc 8 vật thể, affinity hai kênh ngoại hình/hình học mỗi kênh log-odds ±1,6 cộng nhiễu Gaussian (tổng ±3,2), cộng thiên lệch hệ thống `bias` vào mọi cặp quan sát được, cặp vật thể song sinh giống hệt ngoại hình, mask lạc, cặp không quan sát được có affinity 0. Mục tiêu `F(P) = Σ_{cùng cụm} w_ij`. Đối chứng: `threshold_cc` thành phần liên thông cạnh `w > 0`, gộp tham lam single/average/complete linkage dừng khi liên kết ≤ 0, `local_search` di chuyển nút + gộp cụm trên mục tiêu (khởi tạo từ CC hoặc đơn lẻ), `exact_multicut` vét cạn mọi phân hoạch làm oracle ở n ≤ 12. Chất lượng đo pairwise F1 + số cụm, khoảng cách mục tiêu so oracle đo riêng.

``python
from algo_playground import make_multicut_scene, agglomerative, threshold_cc, pairwise_prf

scene = make_multicut_scene(seed=1)              # 40 mask, 8 vật thể
pairwise_prf(scene.labels, agglomerative(scene.weights()))[2]   # 1,000
pairwise_prf(scene.labels, threshold_cc(scene.weights()))[2]    # ~0,28 (bắc cầu gộp hết)
``

### Benchmark (tái lập: `python benchmarks/bench_multicut.py`)

- **Heuristic ngưỡng sụp vì bắc cầu, tối ưu toàn cục thì không**: noise 0,6→1,0→1,4, CC F1 0,975→0,283→0,186 (cụm 7,8→2,3→1,0) trong khi average linkage giữ 1,000/1,000/0,998 và local search 0,976 ở noise 2,0 nơi average còn 0,903. Cơ chế thuần túy tổ hợp: 700 cặp xuyên vật thể, chỉ cần vài affinity dương tình cờ là CC nối mọi vật thể thành một; single linkage sụp giống hệt CC ở mọi mức (nó *là* CC theo từng bước gộp), complete linkage đi cực ngược lại — không bao giờ gộp thừa nhưng vỡ vụn (noise 2,0: 14,8 cụm, F1 0,665). Đây đúng là lý do paper bỏ heuristic ngưỡng để tối ưu phân hoạch toàn cục.
- **Thiên lệch affinity là núm vặn số cụm, có vách tại |bias| = tổng tín hiệu**: bias −1,5→+2,5 average linkage giữ F1 0,977–1,000, nhưng bias +3,5 (qua vách 3,2 = 1,6+1,6) mọi bộ giải tối ưu mục tiêu đều gộp thành 1 cụm F1 0,186 — kể cả oracle exact: tối ưu hoàn hảo một mục tiêu thiên lệch cho danh tính sai hoàn toàn. Phía âm bias −3,5 vỡ vụn 21,3 cụm F1 0,485, và ở đó CC lại thắng (0,848) vì ngưỡng cố định vô tình thành bộ lọc. Ngoại lệ duy nhất phía dương là complete linkage: F1 1,000 ở bias +3,5 vì cạnh xuyên vật thể *yếu nhất* vẫn âm — miễn nhiễm bias dương đổi bằng vỡ vụn ở mọi trục khác (thiếu cạnh p=0,5: 22,8 cụm F1 0,420; bias −1,5: 0,743). "Affinity không thiên lệch" của paper không phải khẩu hiệu: bias hệ thống không bị trung bình hóa mất, nó dịch thẳng điểm tối ưu.
- **Khởi tạo quyết định local search có kẹt hay không**: bias +1,5 local search từ CC kẹt 7,1 cụm F1 0,865 với mục tiêu thấp hơn hẳn, từ đơn lẻ F1 1,000; bias +2,5 kẹt 4,4 cụm F1 0,510 so 0,977. Cụm gộp thừa do bắc cầu là tối ưu cục bộ thật theo nước di chuyển từng nút — gỡ một mask khỏi cụm gộp luôn lỗ vì nó còn cạnh dương tới phần còn lại. Cùng hiện tượng ở cặp song sinh geo_weight=2: local từ CC 0,876, từ đơn lẻ/average 1,000. Bài học vận hành: đừng khởi tạo tìm kiếm cục bộ từ heuristic ngưỡng; khởi tạo từ đơn lẻ hoặc agglomerative.
- **Song sinh ngoại hình cần kênh hình học đủ nặng**: 4 cặp vật thể giống hệt ngoại hình, chỉ ngoại hình F1 0,615 đúng 4 cụm (mỗi cặp song sinh gộp một), geo_weight 0,5 không đổi, 1,0 lên 0,759, 2,0 mới tách sạch 1,000 — kênh đúng phải nặng gấp đôi kênh bị lừa mới thắng vì affinity song sinh xuyên vật thể là +1,6−geo_weight·1,6, chỉ âm khi geo_weight > 1 và cần biên cho nhiễu. Complete linkage tách song sinh sớm hơn (geo_weight 0,5: 0,814) nhưng trả bằng vỡ vụn.
- **Thiếu cạnh là giới hạn thông tin, không phải giới hạn bộ giải**: observe_prob 0,5 average vỡ 11,9 cụm F1 0,886, local từ CC cứu một phần 9,3 cụm 0,916 (mục tiêu tổng dùng tính bắc cầu qua cạnh còn lại); p=0,25 mọi bộ giải quanh 0,55–0,57; p=0,1 tất cả hội tụ đúng 0,177/32,5 cụm — dưới ngưỡng đó affinity còn lại không đủ xác định danh tính, đổi bộ giải không mua được gì. Mask lạc thì ngược lại: 20 mask lạc trên 40 mask thật average/local vẫn F1 0,993, cụm 26,8 ≈ 8+20 — multicut tự để mask lạc đứng riêng vì mọi cạnh của nó đều âm kỳ vọng.
- **Khoảng cách tới oracle và giá của exact**: n=10, noise ≤1,6 average/local đạt đúng mục tiêu tối ưu (gap 0,000) trong khi CC để gap 66,6 ở noise 1,6 và complete 12,4; noise 2,4 gap average 1,588, local từ đơn lẻ 0,182, local từ CC 2,260, và F1 của chính oracle exact chỉ 0,952 — phần còn lại là nhiễu affinity chứ không phải bộ giải. Exact vét cạn theo số Bell: n=10 0,09 s, n=12 3,32 s (4.213.597 phân hoạch), trong khi average/local ở n=200 tốn 664/1.101 ms F1 1,000 — heuristic đạt tối ưu mục tiêu ở nhiễu vừa nên exact chỉ đáng làm oracle kiểm chứng.

Giới hạn ghi rõ: affinity Gaussian hai kênh với tín hiệu đối xứng ± là đồ chơi — affinity học thật có tương quan theo góc nhìn, sai số không Gaussian và cấu trúc không gian (mask cùng góc nhìn không thể cùng vật thể, ràng buộc paper có thể khai thác); F1 tuyệt đối không so với benchmark của paper, chỉ thứ tự bộ giải và cơ chế (bắc cầu của ngưỡng, vách bias tại tổng tín hiệu, kẹt khởi tạo, trọng số kênh cứu song sinh, giới hạn thông tin khi thiếu cạnh) là khẳng định của mô phỏng.

## v0.56.0 — Chia sẻ prefix cache có cổng admission nhiễu (mô phỏng DP-Prefix, arXiv:2612.23651)

"DP-Prefix" (arXiv:2612.23651, 2026-12-15, https://arxiv.org/abs/2612.23651): chia sẻ prefix cache KV giữa người dùng tạo kênh rò rỉ thời gian — hit cache làm TTFT nhanh hơn nên kẻ tấn công đo thời gian để đoán prefix của người khác. Thay vì cách ly hoàn toàn hay heuristic không bảo đảm, cơ chế admission dựa trên sparse histogram chỉ đưa prefix vào cache dùng chung khi mức phổ biến đủ lớn dưới nhiễu, cho bảo đảm differential privacy ở mức query/user. Tác giả báo TTFT giảm tới 31,61× so cách ly ở epsilon=1, giữ trung bình 78% cache hit của chia sẻ không hạn chế (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định: 50 user, 200 prefix phổ biến Zipf + 30% query dùng prefix riêng tư lặp lại của chính user, 20.000 query, cache 128, cùng tổng ngân sách bộ nhớ. Đối chứng: `isolated` (LRU riêng từng user, dung lượng chia đều), `shared` (LRU dùng chung nạp mọi prefix), `k_anon` (chỉ nạp khi ≥ k user khác nhau đã dùng), `noisy` (đếm user khác nhau + một nhiễu Laplace thang 1/epsilon vẽ một lần mỗi prefix, admit khi đếm nhiễu vượt ngưỡng ln(1/delta)/epsilon, admission dính). Kẻ tấn công probe prefix riêng của nạn nhân sau 200 query nền, lợi thế = P(hit|nạn nhân đã query) − P(hit|không). Xác suất admit dạng đóng là đuôi Laplace, tỉ lệ giữa dataset kề nhau bị chặn e^epsilon (kiểm bằng lưới số + Monte Carlo).

``python
from algo_playground import make_stream, simulate_prefix_cache, attacker_advantage

stream = make_stream(seed=1)
simulate_prefix_cache(stream, policy="shared").hit_rate          # 0,637
simulate_prefix_cache(stream, policy="noisy", epsilon=2.0).hit_rate  # ~0,60
attacker_advantage("shared", trials=200, background=200)         # 0,995
attacker_advantage("noisy", epsilon=2.0, trials=200, background=200)  # 0,000
``

### Benchmark (tái lập: `python benchmarks/bench_dp_prefix.py`)

- **Cổng nhiễu mua gần hết lợi ích chia sẻ ở epsilon vừa, lợi thế tấn công ~0**: cache 128, isolated hit 0,104/TTFT mô hình 9,07, shared 0,638/4,26 nhưng lợi thế suy luận thành viên 0,995 — gần như đọc thẳng được nạn nhân đã query prefix riêng hay chưa. k-anonymity k=5 hit 0,602 lợi thế 0; noisy epsilon=2 hit 0,602 ngang k=5, epsilon=4 hit 0,613, cả hai lợi thế đo được 0,000 (dạng đóng P(admit|count=1) ở epsilon=4 chỉ 0,0027). Epsilon=8 hit 0,628 sát shared nhưng lợi thế leo 0,140 và bắt đầu admit prefix riêng (223 prefix admitted so 200 phổ biến) — vách riêng tư nằm giữa epsilon 4 và 8 ở ngưỡng ln(1/delta)/epsilon với delta=1e-4, vì ngưỡng tụt xuống ~1,15 ngang count của một nạn nhân đơn lẻ. Phía chặt: epsilon=0,5 hit 0,506, epsilon=0,25 còn 0,366 (admit 39/200 prefix phổ biến) — bảo đảm mạnh trả bằng hit rate thật.
- **Xác suất admit là vách theo count quanh ngưỡng**: epsilon=1 (ngưỡng 9,21) P(admit) ở count 1/2/5/10 là 0,0001/0,0004/0,0074/0,773 — prefix dưới ngưỡng gần như không bao giờ vào, trên ngưỡng vào gần chắc chắn, nên cơ chế hành xử như k-anonymity với k≈ngưỡng nhưng biên mềm có bảo đảm hình thức thay vì vách cứng đoán được. Admission kích hoạt ngay tại probe của kẻ tấn công không rò gì: query đó vẫn miss vì mới nạp vào cache, nên P(hit|không nạn nhân)=0 ngay cả epsilon=1000 — kênh rò chỉ mở khi nạn nhân tự kích hoạt admission trước.
- **Cổng admission đồng thời là vệ sinh cache ở dung lượng nhỏ**: capacity 16/32/64, k=5 và noisy epsilon=1 thắng shared (32: 0,404/0,412 vs 0,349) vì prefix riêng tư của 50 user làm ô nhiễm cache dùng chung, đẩy prefix phổ biến ra; hit phổ biến của cổng 0,86–0,88 so shared 0,746 ở cache 128. Nhưng capacity 256/512 shared thắng đậm (0,869/0,983 vs cổng 0,648/0,596) vì cổng không bao giờ phục vụ prefix riêng lặp lại (hit_private=0,000 mọi chính sách cổng, shared 0,388) — cái giá riêng tư là toàn bộ hit riêng tư, và nó chỉ đáng khi cache chật hoặc riêng tư thật sự cần. Quét tỉ lệ riêng tư: cổng thắng shared khi riêng tư ≤15% (0,733 vs 0,717), thua từ 30%, và ở 70% isolated (0,322) vượt cổng (0,242) vì cache riêng phục vụ đúng prefix lặp của chủ nó.
- **k-anonymity vỡ sắc dưới Sybil, đếm query vỡ dưới thổi phồng**: k=5 với 3 danh tính Sybil lợi thế vẫn 0 (probe là user thứ 5, admission ngay tại probe nên miss), 4 Sybil lợi thế nhảy thẳng 1,000 — vách cứng của heuristic là điểm tấn công chính xác, trong khi cổng nhiễu không có số Sybil ma thuật nào tương tự ở epsilon vừa. Đếm theo query thay vì user khác nhau: một user lặp prefix riêng 50 lần tự đẩy qua cả k=5 lẫn noisy epsilon=1, probe của user khác hit; đếm distinct chặn đứng. Clip đóng góp theo user chặn tiếp trục còn lại: 3 user × 100 prefix, user_clip=10 chỉ admit 10 prefix thay vì 100 — đúng lý do bản user-level của paper cần contribution bounding, không chỉ nhiễu.
- **Eviction tự xóa kênh rò, prefix mới nổi trả độ trễ admission**: nền 1.000 query đẩy prefix nạn nhân khỏi cache 128 nên shared lợi thế về 0,000 mà không cần bảo vệ gì — kênh thời gian chỉ sống trong cửa sổ cache còn giữ prefix, tấn công phải probe sớm. Ngược lại prefix phổ biến mới xuất hiện: shared hit từ query thứ 2, k=5 sau 5 query, noisy epsilon=1 sau ~10,2 query, epsilon=0,5 sau ~19,9 — độ trễ xấp xỉ ngưỡng admission, nhưng hit đoạn mới vẫn 0,990–0,998 trên 2.000 query nên chi phí là một lần, không phải thuế thường trực.

Giới hạn ghi rõ: một nhiễu Laplace vẽ một lần + ngưỡng cố định là bản thu nhỏ của sparse histogram (bản thật quản lý cache quanh tín hiệu admission nhiễu/giới hạn, composition theo thời gian, delta theo N); TTFT mô hình hóa tuyến tính hit=1/miss=10 nên tỉ lệ TTFT không so với 31,61× của paper; prefix riêng tư không bao giờ được cổng phục vụ là lựa chọn mô hình (hệ thật có thể giữ cache riêng cho chủ prefix cộng cổng cho chia sẻ chéo — hướng mở rộng tự nhiên). Khẳng định của mô phỏng là thứ tự chính sách và cơ chế: vách epsilon, cổng thắng cache chật/thua cache rộng, Sybil/thổi phồng phá heuristic, eviction xóa kênh.

## v0.57.0 — Khôi phục nhánh anh em trong speculative decoding dạng cây (mô phỏng ReTree, arXiv:2612.26034)

"ReTree" (arXiv:2612.26034v1, nộp 2026-12-16, https://arxiv.org/abs/2612.26034v1): khi kiểm chứng cây draft dừng tại mismatch, nhánh anh em đã được target chấm điểm trong cùng lượt forward thường bị bỏ phí; ReTree xét tần suất ứng viên từng xuất hiện tại mismatch với cùng target token, so xác suất target tại nút hiện tại, có stop-token guard, và tiếp tục dọc nhánh khôi phục bằng logits gốc trong cùng ngân sách cây với path prior cục bộ theo request. Tác giả báo temperature 0, ngân sách 16 nút, nhanh hơn DDTree 9,3–10,5%, độ dài chấp nhận +11,8–12,9% trên bảy tác vụ Qwen3-4B/8B (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định và cái giá ẩn: target phụ thuộc ngữ cảnh hai token cuối với độ nhạy `sensitivity` điều khiển được (0 = Markov bậc một), draft là target nhiễu logit cố định; cây draft 16 nút rẽ nhánh 4 mở best-first theo xác suất đường draft, mỗi nút lưu argmax target theo ngữ cảnh của chính nó. Kiểm chứng đi dọc cây, mismatch thì phát token sửa và dừng (`tree`), hoặc ghép cây con của nút anh em mang đúng token sửa rồi tiếp tục bằng logits đã chấm (`retree`) — logits đó tính theo tiền tố nhánh anh em chứ không phải tiền tố thật, nên token sau ghép có thể lệch chuỗi greedy thật khi target nhạy ngữ cảnh. Đối chứng cổng ghép: xác suất target tại ứng viên (`retree_prob`), khớp token cha với tiền tố thật (`retree_ctx`), tần suất thành công học theo token sửa (`retree_freq`, path prior). Mỗi ô trung bình 600 vòng ngữ cảnh độc lập, cùng dãy ngữ cảnh cho mọi policy; đo token/vòng, token đầu khớp greedy thật, tỉ lệ vòng khớp hoàn toàn.

```python
from algo_playground import ReTreeWorld, simulate_retree

w = ReTreeWorld(seed=1)                      # sensitivity=0.7
simulate_retree(w, 600, policy="tree").tokens_per_round    # 3,093
simulate_retree(w, 600, policy="retree").tokens_per_round  # 3,448
simulate_retree(w, 600, policy="retree").exact_round_rate  # 0,835
simulate_retree(w, 600, policy="retree_freq").exact_round_rate  # 0,937
```

### Benchmark (tái lập: `python benchmarks/bench_retree.py`)

- **Ghép nhánh anh em mua ~11,5% token ở ngân sách 16, trả bằng exactness**: chain 2,120 token/vòng, tree 3,093, retree 3,448 (+11,5%, cùng hướng +11,8–12,9% của paper) với 0,205 lần ghép/vòng và nút lãng phí giảm 13,91→13,55/16 — nhưng chỉ 83,5% vòng khớp hoàn toàn chuỗi greedy thật, token chính xác đầu vòng 3,163 (vẫn hơn tree 3,093 vì lệch xảy ra muộn). Cái giá nằm đúng chỗ cơ chế dự đoán: logits cây con ghép chấm theo tiền tố anh em, không phải tiền tố thật vừa cam kết.
- **Cổng tần suất học được thắng cổng xác suất, cổng khớp ngữ cảnh chính xác mà vô dụng**: `retree_freq` (path prior theo token sửa) đạt 3,267 token, 3,147 token chính xác, exactness 0,937; `retree_prob` ngưỡng 0,3 cùng số lần ghép (0,097 vs 0,093) chỉ đạt 3,115 token chính xác, exactness 0,918 — lịch sử theo token biết token sửa nào ổn định theo ngữ cảnh, xác suất tại nút thì không. Nâng ngưỡng xác suất 0,5 exactness 0,977 nhưng token chính xác đứng yên 3,112. `retree_ctx` (chỉ ghép khi token cha khớp tiền tố thật) exactness 1,000 nhưng chỉ ghép 0,002/vòng — điều kiện đủ cho lossless gần như không bao giờ xảy ra tự nhiên.
- **Độ nhạy ngữ cảnh quyết định ghép có lossless hay không, và cổng xác suất sụp khi nhạy cao**: sensitivity=0 (invariance liệt kê đủ =1,000) retree 4,143 vs tree 3,847 exactness 1,000 — ghép là miễn phí thật. Sensitivity 0,3 invariance 0,567 retree exactness 0,993; 0,7 invariance 0,281 exactness 0,835; 1,5 invariance 0,140 exactness 0,848. Ở sensitivity ≥1,0 cổng xác suất 0,3 gần như hết tác dụng (exactness 0,870/0,863 so 0,860/0,848 không cổng, vì target tự tin theo ngữ cảnh sai vẫn tự tin), trong khi cổng tần suất giữ exactness 0,938/0,930 — nó học từ kết quả thật thay vì tin độ tự tin.
- **Ngân sách lớn khuếch đại cả lợi lẫn hại, ghép nhiều lần/vòng là đường dốc**: ngân sách 4 retree gần như không có ứng viên (0,017 ghép/vòng, +1,2% token), 16 ghép 0,205 (+11,5%), 64 ghép 0,638 token 5,347 vs tree 4,038 (+32%) nhưng exactness còn 0,570. Bỏ giới hạn một lần ghép/vòng ở ngân sách 64: token vọt 7,165 (1,52 ghép/vòng, nối cây con này sang cây con khác) exactness sụp 0,470 — mỗi lần ghép là một lần đánh cược ngữ cảnh, và ngân sách lớn cho nhiều vé cược hơn chứ không cho cược an toàn hơn.
- **Rẽ nhánh 3–4 là điểm ngọt, mở rộng best-first thắng breadth/depth**: branching 1 (chain) retree vẫn cứu được từ nút phía sau trên chính chuỗi (2,525 vs 2,120) vì token sửa xuất hiện lại dọc chuỗi; branching 3 token 3,458, 4 là 3,448, 8 tụt 3,337 (cây nông, cây con ghép ngắn). Mở rộng breadth-first tree chỉ 2,678 retree 2,890; depth-first bằng đúng chain 2,120/2,525 — ngân sách nút phải cân độ sâu đường chính với độ sâu cây con bảo hiểm, best-first theo xác suất đường làm việc đó tự nhiên.
- **Draft tệ thì khôi phục càng đáng, EOS thường thì cơ hội biến mất**: nhiễu draft 0 tree 3,987 retree 4,380 (+9,9%); nhiễu 2,5 tree sụp 1,782 retree 2,105 (+18,1%) — mismatch càng thường, nhánh anh em càng có giá. Ngược lại EOS càng thường (eos_bias −8→1, tỉ lệ vòng dừng EOS 0→0,525) ghép/vòng tụt 0,205→0,040 và lợi token teo +11,5%→+2,7%: stop-token guard chặn ghép qua EOS là đúng, nhưng nó cũng cắt luôn phần lớn cơ hội khôi phục ở tác vụ trả lời ngắn.

Giới hạn ghi rõ: vòng kiểm chứng lấy ngữ cảnh đầu vòng độc lập đều thay vì chuỗi sinh liên tục (chuỗi greedy xác định của mô hình Markov nhỏ rơi vào chu trình ngắn làm thống kê suy biến); target greedy temperature 0, chưa mô phỏng lấy mẫu/acceptance xác suất; chi phí vòng tính bằng nút chấm điểm, không tính dựng cây draft/attention thật; lịch sử tần suất trong mô phỏng quan sát được token đầu sau ghép có khớp argmax thật hay không — hệ thật phải ước lượng tín hiệu này gián tiếp, đúng vai trò path prior của paper. Khẳng định của mô phỏng là cơ chế: ghép nhánh anh em thắng token cùng hướng paper, exactness chỉ miễn phí khi target ít nhạy ngữ cảnh hoặc có cổng học được token nào ổn định, và cổng xác suất là tín hiệu yếu dần theo độ nhạy.

## v0.58.0 — Giá của việc hỏi lại: khó chịu tích lũy và lock-out (mô phỏng The Price of Asking Again, arXiv:2612.26901)

"The Price of Asking Again" (arXiv:2612.26901v1, nộp 2026-12-16, https://arxiv.org/abs/2612.26901v1): hỏi làm rõ không có chi phí cố định — trạng thái khó chịu của người dùng tăng khi câu hỏi thừa, hồi phục theo thời gian và làm câu hỏi sau đắt hơn; quyết định hỏi/đoán là MDP với bộ phát hiện mơ hồ không hoàn hảo, quy tắc tối ưu = VOI tĩnh + giá khó chịu tương lai phụ thuộc trạng thái, kèm phân tích lock-out (không bao giờ hỏi nữa thì không học được mức chịu đựng; posterior sampling/quan sát thụ động gỡ được). Tác giả báo quy tắc tĩnh trong 0,01% tối ưu ở 63–84% kịch bản lưới tham số (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ cơ chế quyết định và cái giá ẩn: mỗi bước nhiệm vụ mơ hồ với xác suất 0,35 (hỏi tránh lỗi trị giá 3,0), bộ phát hiện cho tín hiệu nhị phân (sens 0,85/fpr 0,25, lợi ích kỳ vọng posterior 1,940 khi tín hiệu cao, 0,292 khi thấp); khó chịu nguyên 0–20, chi phí hỏi `0,55 + 0,12·a`, hỏi thừa nhảy +4, hỏi hữu ích +1, hồi phục 1/bước. Đối chứng `static` (hỏi khi lợi ích kỳ vọng > c0, mù trạng thái), `myopic` (thấy giá hiện tại, mù tương lai), `optimal` từ value iteration chính xác (gamma 0,99, dư Bellman < 1e-9), đánh giá chính sách bằng giải hệ tuyến tính chính xác và phân phối dừng chính xác. Phần lock-out: người dùng kiên nhẫn (c0=0,55) hoặc khó tính (c0=2,2, vượt lợi ích kỳ vọng tín hiệu cao nên tối ưu cho loại đó là không bao giờ hỏi), trợ lý giữ posterior, một câu hỏi bộc lộ loại.

```python
from algo_playground import AskParams, evaluate_policy, policy_static, value_iteration

p = AskParams()
value_iteration(p)[0]                 # 48,694
evaluate_policy(p, policy_static(p))[0]  # 32,047
```

### Benchmark (tái lập: `python benchmarks/bench_asking_price.py`)

- **Quy tắc tĩnh gần tối ưu ở đa số lưới nhưng sụp thảm ở phần còn lại**: trên lưới 192 ô (decay × inc × slope × c0), static trong 0,01% tối ưu ở 57,8% ô (cùng hướng 63–84% của paper), trong 1% ở 61,5% — nhưng 27,6% ô static cho giá trị âm (hỏi mãi ở trần khó chịu, trả chi phí tối đa cho lợi ích không đổi), tệ nhất gap tương đối 148× khi decay=0. Myopic (thấy giá hiện tại) trong 1% ở 74,0% ô: phần lớn giá trị của trạng thái nằm ở giá hiện tại, premium tương lai là phần còn lại. Ở tham số mặc định static mất 34,2% giá trị (V0 32,047 vs 48,694; thưởng/bước 0,212 vs 0,481, khó chịu trung bình 7,75 vs 1,76), myopic mất 17,0% (40,434).
- **Hồi phục là công tắc, không phải núm vặn**: decay ≥2 static = myopic = optimal chính xác (khó chịu không kịp tích lũy tới mức giá cắn), decay=1 gap static 34,2%, decay=0 khó chịu thành ngân sách câu hỏi cả đời hữu hạn — tối ưu chỉ hỏi khi a ≤ 11 rồi không bao giờ hỏi nữa (V0 4,72, thưởng dừng 0), còn static hỏi ở trần mãi mãi (gap 8,2×). Độ dốc chi phí cũng vậy: slope=0 static là tối ưu dù khó chịu trung bình 7,75 (trạng thái vô nghĩa khi giá không phụ thuộc nó), slope=0,03 gap 0,1%, slope=0,12 gap 34,2%, slope ≥0,3 thưởng static âm.
- **Detector yếu giết quy tắc tĩnh trước khi giết tối ưu**: detector hoàn hảo static = optimal, hỏi thừa 0; sens 0,95/fpr 0,05 vẫn ngang nhau; sens 0,85/fpr 0,25 gap 34,2%; sens 0,7/fpr 0,4 static ghim khó chịu ở trần 20, thưởng −1,900/bước trong khi tối ưu vẫn +0,271 (hỏi 0,314, thừa 0,162); detector vô ích (0,5/0,5) tối ưu vẫn kiếm +0,169/bước bằng cách hỏi theo prior có tiết chế, static vẫn −1,900. Tín hiệu càng yếu, câu hỏi thừa càng thường, và quy tắc mù trạng thái tự đẩy mình vào vùng giá đắt nhất rồi ở lì đó.
- **Premium tương lai có hình bướu và tụt ở trần**: ngưỡng hỏi tối ưu = c(a) + premium(a, tín hiệu); premium tín hiệu cao tăng 0,332 (a=0) → đỉnh 0,964 (a=4) → giảm dần → 0,402 ở trần a=20 (hỏi thừa không đẩy khó chịu cao hơn trần được nữa, nên "đã giận tối đa thì hỏi thêm rẻ hơn" ở biên tương lai — nhưng c(a) hiện tại vẫn đắt nhất). Premium tín hiệu thấp cao hơn hẳn (đỉnh 1,727) vì xác suất hỏi thừa cao. Gamma càng lớn gap càng phình (gamma 0,5 static = optimal; 0,9 gap 1,7%; 0,99 gap 34,2%; 0,999 gap 53,0%) dù premium bão hòa ~0,34: thiệt hại của static là dòng thưởng dừng thấp hơn tích lũy, không phải một quyết định sai lớn. Câu hỏi hữu ích xoa dịu (inc_useful −5) nâng V0 48,69→57,90 và tỉ lệ hỏi tối ưu về đúng mức static 0,460.
- **Lock-out là thật và Thompson gỡ gần như miễn phí**: người dùng kiên nhẫn, prior kiên nhẫn 0,1/0,3, greedy MAP (tin là khó tính) hỏi 0 lần trong 500 bước, thưởng 0, không bao giờ học — mất trắng 241,14 của oracle. Thompson lấy mẫu loại từ posterior học được ở bước ~25 (prior 0,1) / ~10 (prior 0,3), thu 228,26/236,79 (95–98% oracle); khi người dùng thật khó tính, giá thăm dò của Thompson là đúng một câu hỏi rồi học (thưởng −0,40/−0,18 so oracle 0). Quan sát thụ động 2%/bước cũng gỡ được nhưng chậm hơn (học ở bước ~47, thu 217,70) và không tốn câu hỏi thăm dò. Static không lock-out nhưng thảm họa ngược: người dùng khó tính thưởng −263,56. Bất đối xứng là điểm chính: bi quan + greedy mất toàn bộ giá trị, thăm dò theo posterior mất tối đa một câu hỏi.

Giới hạn ghi rõ: lợi ích và tín hiệu nhị phân, khó chịu rời rạc nguyên hồi phục tuyến tính, chi phí tuyến tính theo khó chịu; loại người dùng chỉ khác chi phí gốc và một câu hỏi bộc lộ loại chính xác (hệ thật quan sát nhiễu, học chậm hơn, nhưng bất đối xứng lock-out giữ nguyên); chưa mô phỏng người dùng bỏ đi (churn) khi khó chịu chạm trần. Khẳng định của mô phỏng là cơ chế: quy tắc tĩnh đúng ở vùng hồi phục nhanh/giá phẳng/detector tốt và sụp đúng ở ba trục đó, premium tương lai là đại lượng đo được có hình dạng không đơn điệu, và lock-out được gỡ bằng thăm dò tỉ lệ với niềm tin chứ không phải bằng hỏi nhiều hơn một cách mù quáng.

## v0.59.0 — Đặt knot LUT thích ứng theo độ cong + lỗi trọng số truy vấn (mô phỏng AKQ+UWE, arXiv:2612.26217)

"Adaptive Knot Quantization with Usage-Weighted Error for Efficient Look-Up Table Compression in Image Super-Resolution" (arXiv:2612.26217v1, nộp 2026-12-16, https://arxiv.org/abs/2612.26217v1): LUT thay convolution bằng tra bảng nhưng lưu trữ là nút thắt trên thiết bị biên; ShiftLUT nén bằng bước lấy mẫu đều theo dung sai lỗi (EAS) — bước đều bỏ qua độ cong của hàm LUT, lỗi tính đều bỏ qua phân phối tần suất truy vấn. AKQ đặt knot dày nơi hàm cong mạnh, thưa nơi gần tuyến tính; UWE tính lỗi nội suy có trọng số tần suất truy vấn để chỉ số hiếm khi được hỏi không chi phối quyết định nén. Tác giả báo AKQ+UWE+EAS giảm lưu trữ 107,52 → 33,38 KiB (−69,0%) với PSNR gần không giảm (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ hai cơ chế và cái giá ẩn: LUT một chiều trên lưới 257 điểm (nền trơn + bump cong hẹp tại x≈0,72 + tùy chọn điểm gãy), truy vấn tập trung quanh x≈0,30, nén thành k knot nội suy tuyến tính từng đoạn. Đối chứng bước đều kiểu ShiftLUT, lấy mẫu mật độ `(w·|f''|²)^alpha`, greedy chèn dần knot giảm lỗi nhiều nhất, và quy hoạch động phân đoạn tối ưu đúng k knot cho từng mục tiêu (UWE trọng số truy vấn / MSE đều kiểu PSNR / minimax lỗi lớn nhất kiểu dung sai EAS) làm trần của mục tiêu đó; chi phí đoạn O(1) bằng tổng tiền tố. Kèm sàn trọng số phòng thủ `w_beta = (1−beta)w + beta·đều` chống lệch phân phối truy vấn, và mở rộng hai trục tách được phân bổ knot dưới ngân sách ô.

```python
from algo_playground import SegmentCosts, evaluate_knots, knots_dp, knots_uniform, lut_function, make_grid, usage_weights

xs = make_grid(257); fs = lut_function(xs); w = usage_weights(xs)
evaluate_knots(xs, fs, w, knots_uniform(257, 17)).weighted_mse        # 1,488e-03
evaluate_knots(xs, fs, w, knots_dp(SegmentCosts(xs, fs, w), 17)).weighted_mse  # 4,061e-05
```

### Benchmark (tái lập: `python benchmarks/bench_lut_knots.py`)

- **Đặt knot theo độ cong thắng bước đều một bậc độ lớn, và công thức mật độ rẻ thắng greedy chèn dần ở k nhỏ**: k=17 UWE uniform 1,488e-03 (max_err 0,582 — bump cong nằm lọt giữa hai knot đều), density alpha=1/5 7,408e-05, greedy 2,371e-04, trần DP-UWE 4,061e-05 (uniform thua trần 36,6×). Greedy chèn dần thua density ở k=9–33 (mỗi lần chèn tối ưu cục bộ, không nhìn trước) và chỉ bắt kịp ở k=65 (3,802e-07 vs 4,158e-07, trần 2,687e-07). Density bỏ trọng số truy vấn: UWE tệ hơn 3,4× nhưng plain MSE tốt hơn 2,0× — hai trục AKQ (độ cong) và UWE (truy vấn) tách bạch đo được.
- **Mũ mật độ tối ưu đúng lý thuyết alpha=1/5, tập trung quá tay tự hại**: alpha 0 (uniform) 1,488e-03 → 0,1: 2,318e-04 → 0,2: 7,408e-05 (đỉnh) → 0,3: 1,558e-04 → 0,5: 1,370e-03 gần như mất hết lợi thế → 0,8: 2,794e-03 tệ hơn cả uniform. Mật độ tối ưu L2 cho nội suy tuyến tính từng đoạn là `(w|f''|²)^(1/5)`; dùng thẳng độ cong làm mật độ (alpha lớn) bỏ đói phần còn lại của miền.
- **Ba mục tiêu lỗi xung đột thật, không mục tiêu nào miễn phí**: k=17 DP-UWE thắng UWE (4,061e-05) nhưng plain 2,504e-04 và max 0,0591; DP-plain plain 1,031e-04 nhưng UWE 9,296e-05 (2,3×); DP-minimax max 0,0236 nhưng UWE 1,924e-04 (4,7× trần UWE). Theo dung sai EAS max_err ≤ 0,02: minimax cần 20 knot, DP-UWE 31, density 36, uniform 109; tol 0,01 uniform cần 218/257 knot (gần như không nén) còn minimax 29 — bước đều trả giá cho vùng cong nhất ở mọi nơi.
- **UWE mua ~2,3× khi truy vấn tập trung, và hóa đơn đến khi phân phối dời**: lợi UWE so DP-plain đo bằng UWE: truy vấn rộng (width 0,5) 1,09×, width 0,1 2,29×, cực tập trung width 0,02 còn 1,83× (vùng truy vấn hẹp tới mức độ cong trong vùng quyết định). Nén theo usage x≈0,30 rồi usage dời sang bump x≈0,72: UWE thuần sụp 4,061e-05 → 7,332e-04 (thua DP-plain 2,584e-04), nhưng sàn beta=0,05 chỉ trả +8,5% ở nhà (4,407e-05) để cắt 40% thiệt hại khi lệch (4,411e-04); beta=0,4 còn 3,058e-04. Uniform khi lệch: 5,573e-02 — thích ứng vẫn thắng bước đều kể cả khi lệch, miễn là không tin tuyệt đối vào phân phối hiệu chuẩn.
- **Chỉ số vị trí knot ăn vào tuyên bố nén**: DP-UWE k=17 đạt UWE mà uniform cần k=40 (số knot −57,5%), nhưng knot thích ứng phải lưu chỉ số: giá trị 1B thì 34B vs 40B (chỉ −15%), giá trị 4B thì 85B vs 160B (−47%), 8B thì 153B vs 320B. Mức −69% của paper đứng trên kích thước mục LUT của họ; LUT mục nhỏ thì chi phí vị trí là hạng nhất.
- **Điểm gãy và hai trục**: hàm có kink, tỉ lệ uniform/DP plain MSE 26,6× (k=9) → 247,3× (k=129) — một knot đặt đúng điểm gãy khôi phục bậc hội tụ mà bước đều không bao giờ có. LUT hai trục tách được ngân sách 1.024 ô: phân bổ greedy theo giảm lỗi biên [49, 20] lỗi 1,161e-06 thắng chia đều [32, 32] 4,016e-06 (3,5×) — trục cong/truy vấn nhiều ăn knot, trục hiền bị bỏ đói có chủ đích; ngân sách thừa (4.096 ô, cả hai trục chạm trần knot) lợi thế biến mất.

Giới hạn ghi rõ: LUT một chiều (hai trục tách được) thay vì LUT 4D siêu phân giải; knot nằm trên lưới gốc, giá trị knot không lượng tử hóa thêm; phân phối truy vấn biết trước khi nén — hệ thật ước lượng từ dữ liệu hiệu chuẩn, chính là nguồn lệch được đo ở mục beta. Khẳng định của mô phỏng là cơ chế: độ cong + truy vấn mua một bậc độ lớn lỗi so với bước đều và mật độ alpha=1/5 gần trần DP, ba mục tiêu lỗi không thay thế nhau, UWE cần sàn phòng thủ chống lệch phân phối, và tuyên bố nén phải tính cả byte chỉ số.

## v0.60.0 — Light-Cone Monte Carlo: chỉnh sửa cục bộ song song trên cache truyền thông điệp (mô phỏng arXiv:2612.26150)

"Light-Cone Monte Carlo" (arXiv:2612.26150v1, nộp 2026-12-16, https://arxiv.org/abs/2612.26150v1): Metropolis sampling với mạng truyền thông điệp (message passing) trên đồ thị cố định — nhiều chỉnh sửa cục bộ được đánh giá song song từ cùng một snapshot cache đặc trưng trung gian, vì mạng L lớp (mỗi lớp một hop) khiến một chỉnh sửa chỉ chạm hình nón ánh sáng bán kính L; các chỉnh sửa cách nhau hơn 2L hop có nón rời nhau nên commit tập con nào được chấp nhận cũng khôi phục đúng cache, chỉ kiểm tra chấp nhận với readout phi tuyến trên pooled summary phải làm tuần tự. Tác giả báo chênh lệch năng lượng double-precision ≤3e-9 eV trên bảy thế tương tác nguyên tử và hợp kim 128.000 nguyên tử thời gian/trial giảm 3,2–8,8× so tính lại cục bộ đã tối ưu (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ ba cơ chế và cái giá ẩn của chúng: đồ thị đường/chu trình/lưới, đặc trưng vô hướng, mạng L lớp `h_{l+1}[i] = act(a·h_l[i] + b·mean_{j~i} h_l[j] + bias)` (tanh hoặc tuyến tính đối chứng), cache mọi lớp 0..L; đánh giá song song từ snapshot + merge patch ghi đè (overwrite) hoặc cộng delta; readout `E(S) = -S + kappa·S²/2` trên pooled summary `S = sum_i h_L[i]`, chấp nhận độc lập từng chỉnh sửa vs tuần tự cập nhật S từng bước vs joint cả batch, phân phối dừng liệt kê chính xác trên hệ nhỏ; kế toán work/depth tách bạch, nới ngưỡng spacing và refresh định kỳ.

```python
from algo_playground import MPParams, cache_error, commit_batch, cycle_graph, forward

adj = cycle_graph(60); x = [0.1 * ((i * 7) % 5 - 2) for i in range(60)]
prm = MPParams(layers=2); cache = forward(adj, x, prm)
res = commit_batch(adj, x, cache, [(10, 1.0), (15, -1.0)], [0, 1], prm)  # cách 5 > 2L
cache_error(res.new_cache, forward(adj, res.new_x, prm))  # 0.0 — chính xác tuyệt đối
res = commit_batch(adj, x, cache, [(10, 1.0), (14, -1.0)], [0, 1], prm)  # cách 4 = 2L
cache_error(res.new_cache, forward(adj, res.new_x, prm))  # 0.141 — nón chạm nhau, cache sai
```

### Benchmark (tái lập: `python benchmarks/bench_light_cone.py`)

- **Ngưỡng 2L sắc tuyệt đối, không có vùng đệm**: lỗi cache sau merge hai chỉnh sửa bằng đúng 0,0 khi khoảng cách > 2L và dương ngay tại khoảng cách = 2L mọi L (L=1: d=2 lỗi 0,439, d=3 lỗi 0; L=2: d=4 lỗi 0,0245, d=5 lỗi 0; L=4: d=8 lỗi 2,75e-04, d=9 lỗi 0). Lỗi tại biên nhỏ dần theo L (tín hiệu yếu đi qua nhiều lớp tanh) — nguy hiểm hơn, không phải an toàn hơn: sai mà khó phát hiện. Merge cộng delta cứu mọi khoảng cách khi mạng tuyến tính (chồng chập) nhưng không cứu mạng phi tuyến.
- **Batching mua depth, không mua work**: nón tốn (L+1)² node-layer trên chu trình lớn (L=2: 9 vs forward đầy đủ 2.880 ở n=960, 320×/đề xuất; lưới 31×31 L=4 nón tâm 85 vs 4.805), nhưng tổng work một lượt quét bằng đúng tính lại cục bộ tuần tự (đề xuất bị từ chối vẫn tốn một nón), depth giảm tối đa batch tối đa ~n/(2L+1) lần (L=2: 192), quét hết mọi nút cần 2L+1 batch lệch offset, và readout tuần tự vẫn là n bước vô hướng không song song hóa được. Theo số bộ xử lý P (n=960, L=2): P=1 nhanh hơn tuần tự 1,0×, P=32 được 10,7×, P=512 được 115,2×, trần 192× = kích thước batch tối đa dù P→∞ — nút thắt Amdahl nằm ở ràng buộc khoảng cách, không ở phần cứng.
- **Readout phi tuyến bắt chấp nhận phải tuần tự**: delta năng lượng hai chỉnh sửa rời nhau không cộng tính, số hạng chéo đúng `kappa·d1·d2` (d1=-2,406, d2=3,050: -0,147 ở kappa=0,02, -0,734 ở kappa=0,1). Chấp nhận độc lập từ trạng thái đầu batch lệch phân phối dừng khỏi Boltzmann TV 0,0126 (kappa=0,02) → 0,1185 (0,1) → 0,7932 (0,3), năng lượng trung bình tự báo thấp hơn thật; chấp nhận tuần tự cập nhật S từng bước (O(1)/chỉnh sửa vì delta summary của nón rời nhau không đổi) giữ TV ~1e-16 mọi kappa. Chấp nhận joint cả batch (một quyết định Metropolis cho cả batch) đúng phân phối nhưng không ergodic ở batch cố định và TV còn 0,05–0,43 theo kappa trong liệt kê.
- **Ba cách chạy, một quỹ đạo**: n=100, L=2, 30 lượt quét cùng seed — light-cone, tính lại cục bộ tuần tự và forward đầy đủ chấp nhận đúng 2.163/3.000, meanE -22,152, lỗi cache 0; khác nhau chỉ ở work (27.000 vs 27.000 vs 900.000) và depth (450 vs 9.000 vs 9.000). Tính chính xác không phải thứ phải đánh đổi khi giữ đúng ngưỡng — nó chỉ mất khi nới ngưỡng.
- **Nới ngưỡng spacing là vay song song trả bằng cache sai vĩnh viễn**: L=2 ngưỡng đúng spacing 5; spacing 4 depth 300→240 nhưng lỗi cache max 0,233 và meanE tự báo -22,744 vs thật -22,692; spacing 3 lỗi 0,666, tự báo -23,082 vs thật -22,796; spacing 2 lỗi 1,166, tự báo -22,492 vs thật -16,584 — chuỗi tưởng mình đang ở năng lượng thấp hơn hẳn thực tế. Refresh forward đầy đủ mỗi 2 lượt quét kéo spacing 2 về -20,568 nhưng work 21.600→28.800 và vẫn không khôi phục đúng quỹ đạo; refresh khi spacing đúng là thuế thuần (work +83% ở refresh=2, kết quả giống hệt).

Giới hạn ghi rõ: đặc trưng vô hướng và trọng số dùng chung mọi lớp thay vì mạng nguyên tử thật; năng lượng là readout toàn cục một summary vô hướng; merge ghi đè là mô hình hóa cách commit patch, không phải cài đặt của tác giả. Khẳng định của mô phỏng là cơ chế: ngưỡng 2L sắc ở đâu, cái giá của việc nới ngưỡng, vì sao chấp nhận phải tuần tự dù đánh giá song song, và batching mua depth chứ không mua work.


## v0.61.0 — Spline phạt độ trơn: phương trình chuẩn ill-conditioned vs Kalman smoother (mô phỏng arXiv:2612.25804)

"A stable algorithm for smoothness-regularized non-parametric regression" (arXiv:2612.25804v1, nộp 2026-12-16, https://arxiv.org/abs/2612.25804v1): spline phạt độ trơn rút về hệ banded nhưng phương trình chuẩn rất ill-conditioned khi điểm thiết kế không đều; tác giả dùng tương đương state-space — forward Kalman filter + backward modified Bryson–Frazier smoother O(n·k³). Tác giả báo k=5, n=10⁴, phân tán thiết kế p=0,6, condition number >10²²: tỉ lệ tọa độ đúng trong dung sai 0,01 là 99,54% (KF) vs 0,34% (sparse Cholesky) / 0,06% (sparse QR), relative MAE 0,005 vs 0,755 / 2167,7 (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giữ đúng cơ chế và tách lỗi số học khỏi lỗi mô hình: trạng thái `s_i = [f, f', …, f^(k-1)]` tại điểm thiết kế, chuyển trạng thái Taylor `T(h)`, nhiễu Wiener tích phân k lần `Q(h)`; bài toán MAP `sum (y_i-f_i)²/r + sum (s_{i+1}-T_i s_i)ᵀ Q_i⁻¹ (s_{i+1}-T_i s_i) + s_0ᵀs_0/kappa` (tương đương phạt `∫(f^(k))²`, `lambda = r/sigma2`, kappa lớn = prior khuếch tán). Bốn bộ giải float64 trên **cùng** hàm mục tiêu — phương trình chuẩn đầy đủ (khử Gauss pivot), phương trình chuẩn + cân bằng đường chéo đối xứng, Cholesky (trả `None` khi pivot không dương), Kalman filter + RTS smoother dạng covariance — đối chiếu oracle chính xác bằng `fractions.Fraction` trên cùng hệ (n=20), nên mọi sai số là sai số số học thuần túy.

```python
from algo_playground import clustered_design, exact_solve, kalman_smoother, solve_normal
import math, random
x = clustered_design(20, 1e-5, seed=2)          # nửa điểm dồn trong [0, 1e-5]
rng = random.Random(2)
y = [round(math.sin(6*v) + 0.05*rng.gauss(0, 1), 10) for v in x]
ref = exact_solve(x, y, k=3, sigma2=1e-4, kappa=1e6)
max(abs(a-b) for a, b in zip(solve_normal(x, y, k=3, sigma2=1e-4, kappa=1e6), ref))    # 0,843
max(abs(a-b) for a, b in zip(kalman_smoother(x, y, k=3, sigma2=1e-4, kappa=1e6), ref)) # 3,1e-11
solve_normal(x, y, k=3, sigma2=1e-4, kappa=1e6, method="cholesky")                     # None — gãy
```

### Benchmark (tái lập: `python benchmarks/bench_kalman_spline.py`)

- **Phương trình chuẩn mất nghiệm, Kalman giữ ~1e-11, cùng một bài toán**: n=20, k=3, sigma2=1e-4, kappa=1e6, nửa điểm dồn trong [0, eps] — sai số max của phương trình chuẩn 0,915 (eps=0,25, gần như chưa dồn!) / 0,843 (eps=0,01) / 0,843 (eps=1e-4) / 0,843 (eps=1e-6) trên thang y~1, tỉ lệ tọa độ đúng trong 0,01 chỉ 0,00–0,50; Kalman 1,9e-11 / 2,3e-12 / 3,1e-11 / 2,5e-11, đúng 100% tọa độ. Cholesky gãy hẳn ở mọi eps (ma trận mất xác định dương trong float64 — đúng hướng số liệu sparse Cholesky 0,34% của paper), và **cân bằng đường chéo không cứu được** (0,84–0,90, có ca còn tệ hơn): bệnh nằm ở condition number bị bình phương khi lập phương trình chuẩn, không nằm ở thang đường chéo. Chênh thang đường chéo của hệ: thiết kế đều 2,1e7, dồn cụm eps=1e-5 tới 8,5e40.
- **Bậc k là núm vặn độ cứng**: eps=1e-4, sigma2=1e-4 — k=1 (random walk) phương trình chuẩn còn sống (2,5e-08), k=2 sai 0,033 (Cholesky sống sót nhưng sai ngang Gauss), k=3 sai 0,91, k=4 sai 1,04, k=5 sai 1,04 và Cholesky gãy từ k=3; Kalman 3,0e-12 → 5,2e-11 mọi k. Ngay thiết kế **đều** k=3 cũng đã tốn phương trình chuẩn 1,7e-03 (Kalman 2,6e-11): dồn cụm chỉ làm bệnh nặng thêm, gốc bệnh là phạt độ trơn bậc cao + prior khuếch tán.
- **sigma2 không cứu được phương trình chuẩn trừ khi bỏ phạt**: k=2 eps=1e-4 — sigma2=1e-8 (phạt cực mạnh) sai 1,28, sigma2=1e-6…1 sai quanh 0,033–0,037 không đổi (sai số bão hòa ở mức "mất hẳn phần dồn cụm"), chỉ sigma2=1e4 (gần nội suy, phạt gần như tắt) mới về 1,8e-06. Kalman 1,4e-12–2,2e-11 mọi sigma2. Cân bằng đường chéo chỉ giúp ở sigma2=1e-8 (1,28→0,31, vẫn mất nghiệm) và còn làm tệ đi ở sigma2=1e4 (1,8e-06→1,2e-04).
- **Dạng covariance của Kalman cũng có trần — kappa khuếch tán cực đoan**: k=2 eps=1e-4 — kappa=100 sai 1,3e-15, kappa=1e6 sai 2,1e-11, kappa=1e13 sai 3,7e-09, kappa=1e16 sụp 0,150 (đúng trong 0,01 chỉ 22% tọa độ), kappa=1e18 suy biến hẳn (ZeroDivision). Phương trình chuẩn thì sai 0,033 bất kể kappa — bệnh của nó không phải prior. Đây là lý do bản gốc dùng modified Bryson–Frazier / khởi tạo diffuse chính xác thay vì đặt kappa khổng lồ vào dạng covariance: "ổn định" của Kalman cũng có điều kiện, chỉ là điều kiện đó nằm ở chỗ khác và kiểm soát được.
- **Hàm mục tiêu tự nó không đánh giá được trong float64**: trạng thái Kalman chính xác tới ~1e-10 từng thành phần (f sai 3,1e-11, f'' sai 1,0e-10) nhưng thay vào hàm mục tiêu cho 5,8e13 thay vì ~4 của nghiệm đúng, vì `Q_i⁻¹` cỡ 1e34 khuếch đại làm tròn float64 của trạng thái; nghiệm phương trình chuẩn cho mục tiêu 8,5e7 — "thấp hơn" mà f sai 0,843. So bộ giải bằng giá trị mục tiêu ở chế độ này là tự lừa; phải so với nghiệm chính xác.
- **Chi phí**: Kalman O(n·k³) n=10.000 k=3 hết 0,81 s; phương trình chuẩn đặc (dense, chưa banded) n=150 đã 1,30 s và tăng bậc ba theo n — bản banded của paper nhanh hơn nhưng cùng bệnh condition number, tốc độ không mua được độ chính xác.

Giới hạn ghi rõ: smoother ở đây là RTS dạng covariance, không phải modified Bryson–Frazier của tác giả (trần kappa ở trên là hệ quả); oracle Fraction giới hạn n nhỏ nên chưa tái lập được chế độ n=10⁴/k=5 của paper; quan sát thiếu/trọng số theo điểm có hỗ trợ và test nhưng chưa benchmark riêng. Khẳng định của mô phỏng là cơ chế: lập phương trình chuẩn bình phương condition number tới mất nghiệm, cân bằng đường chéo không phải thuốc, và dạng state-space tránh được cả hai — trừ trần diffuse của chính nó.

## v0.62.0 — Masking tập trung theo prior cho diffusion VLM (mô phỏng FoDi, arXiv:2612.27166)

Focused Diffusion / FoDi (arXiv:2612.27166v1, nộp 2026-12-16, https://arxiv.org/abs/2612.27166v1): diffusion VLM rời rạc chỉ nhận loss trên token bị mask, mà phần lớn token đa phương thức không cần thông tin chéo modality nên tín hiệu căn chỉnh rất thưa; FoDi dùng prior của model autoregressive đa phương thức chấm điểm mọi token trong corpus rồi tăng xác suất mask cho token quan trọng về mặt đa phương thức. Tác giả báo thắng nhất quán masking đều ở nhiều ngân sách suy luận, SOTA diffusion VLM quy mô 4B/8B (abstract không cho số benchmark cụ thể; số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng giải tích được: token i có độ quan trọng chéo modality `a_i` và thang học `tau_i`, mask kỳ vọng `m_i` lần cho lợi ích lõm `a_i(1-exp(-m_i/tau_i))`; ngân sách mask `B=rho·n` cố định, xác suất mask chặn ở 1. Đối đầu masking đều vs phân bổ tỉ lệ `score^gamma` chặn cap rồi phân bổ lại phần tràn (FoDi thu nhỏ) vs top-k vs bản cài đặt clip-mất-ngân-sách vs prior chỉ-biết-loại/nhiễu/lệch phân phối vs sàn trộn uniform `eps` vs oracle water-filling KKT biết cả `a_i` lẫn `tau_i` (trần mọi chính sách). Quần thể n=2.000, 10% token quan trọng (a lognormal trung vị 1), filler a≈0,02, trung bình 5 seed.

```python
from algo_playground import make_mask_population, allocate_mask_proportional, allocate_mask_uniform, mask_total_gain
pop = make_mask_population(seed=0)                       # 200/2.000 token quan trọng
b = 0.15 * len(pop)
mask_total_gain(pop, allocate_mask_uniform(len(pop), b))                       # 40,53
mask_total_gain(pop, allocate_mask_proportional(list(pop.importance), b, 1.0)) # 161,99
```

### Benchmark (tái lập: `python benchmarks/bench_focused_masking.py`)

- **Tập trung đáng giá nhất khi ngân sách chật và token quan trọng hiếm**: rho=0,15, gamma=1 — p=0,02/0,05/0,1/0,2/0,5/1,0 cho focused/uniform 2,87/3,60/3,99/3,79/2,43/1,46 lần, focused/oracle 0,979/0,991/0,995/0,963/0,918/0,826 (p lớn thì độ lớn a trong nhóm quan trọng mới là thứ oracle khai thác). Theo rho ở p=0,1: rho=0,01/0,03/0,05/0,1/0,15/0,3/0,5/0,8 cho tỉ lệ 11,23/9,29/7,82/5,49/3,99/2,23/1,52/1,13 — masking đều chỉ bắt kịp khi gần như mọi token đều được mask.
- **Gamma có tối ưu nội tại, top-k bão hòa**: rho=0,05 (100 mask cho 200 token quan trọng) gain theo gamma 0/0,5/1/2/3/5/10 = 14,08/63,01/110,03/121,60/**122,07**/121,81/121,01, top-k 119,39, oracle 122,52. Rho=0,15 (ngân sách vượt số token quan trọng, phần tràn cap lan xuống filler) đường cong phẳng 160,57 (gamma=1) → 161,30 (gamma=5), top-k 160,95, oracle 161,40 — gamma chỉ còn là núm tinh chỉnh.
- **Biết độ lớn a chỉ trả tiền khi ngân sách chật**: prior chỉ biết loại token (chia đều trong nhóm quan trọng) ở rho=0,05 được 86,99 thua rõ gamma=1 theo độ lớn 110,03; ở rho=0,15 lại 160,66 ngang/thắng gamma=1 (160,57) vì tỉ lệ theo a dồn quá tay vào token a lớn đã bão hòa — gamma chỉnh tay 1,5 mới lấy lại 160,92. Score prior giàu thông tin mà núm tập trung sai thì thua score nghèo.
- **Nhiễu prior gần như miễn phí, lệch phân phối thì không**: score = a·exp(sigma·z), sigma=0,5/1/2/4/6 cho gain 159,48/152,55/122,00/79,30/61,12 vẫn trên uniform 40,21 (nhiễu nhân giữ hạng tương đối của nhóm quan trọng). Nhưng hoán đổi điểm quan trọng↔filler một phần q: q=0,25/0,5/0,75/0,85/1 cho 125,98/88,63/53,56/**39,71**/17,68 — qua q≈0,85 prior tập trung tệ hơn masking đều.
- **Sàn bảo hiểm eps chỉ trả khi prior đã tệ hơn đều**: trộn (1−eps)·focused + eps·uniform — ở q=0 eps=0,1/0,3 tốn 160,57→152,70/134,72 (thuế thuần), ở q=0,75 (prior vẫn hơn đều) eps vẫn làm tệ đi 53,56→53,40/52,44, chỉ ở q=1 eps mới cứu 17,68→20,11/24,86 và eps=0,5 còn 29,46 vẫn dưới uniform. Bảo hiểm trộn đều không sửa được prior ngược; nó chỉ pha loãng cả hai phía.
- **Prior mù thang học tau tốn ít, filler quan trọng tốn nhiều**: tau lognormal độc lập sigma_tau=0,5/1/2 làm focused/oracle 0,991/0,986/0,977 (oracle khai thác token học nhanh). Ngược lại a_filler=0/0,02/0,1/0,2/0,5 làm focused/uniform 4,54/3,99/2,63/1,91/1,29 — giả định "phần lớn token không cần chéo modality" chính là toàn bộ lợi thế; filler càng có giá trị thật, tập trung càng ít đáng.
- **Qua epoch, tĩnh bão hòa, thích ứng theo phần dư chạm trần**: rho=0,15/epoch — epoch 1/2/5/10/20: uniform 40,21/74,82/152,31/224,26/274,29, static focused 160,57/221,10/259,24/268,21/277,25 (tỉ lệ 3,99×→1,01×), adaptive chấm lại theo phần dư a·exp(−cum/tau) 160,57/219,94/259,03/275,36/285,72 bằng oracle tích lũy 285,72 ở epoch 20. Adaptive thua static ở epoch 2–5 (tham lam theo phần dư lan quá sớm) rồi thắng từ epoch 10.
- **Lỗi cài đặt clip-mất-ngân-sách**: xác suất tỉ lệ score² chuẩn hóa rồi cắt ở 1 không phân bổ lại, rho=0,3: chỉ dùng 143,4/600 mask (mất 76% ngân sách vào cap), gain 145,06 vs 168,50 của bản cap-phân-bổ-lại. Chuẩn hóa xác suất mask mà không xử lý tràn cap là tự cắt ngân sách huấn luyện.

Giới hạn ghi rõ: đường cong học lõm dạng mũ, quần thể hai nhóm và score prior hoàn hảo/nhiễu/lệch đều là giả định mô hình — mô phỏng kiểm cơ chế phân bổ ngân sách mask, không tái lập huấn luyện VLM hay số benchmark của paper. Khẳng định rút ra có điều kiện theo giả định: giá trị của prior nằm ở ngân sách chật + token quan trọng hiếm + filler thật sự ít giá trị, và ba thứ giết nó là gamma sai, lệch phân phối, và bão hòa qua epoch nếu không chấm lại.

## v0.63.0 — Cập nhật residual trực giao cho looped transformer (mô phỏng OLT, arXiv:2612.24410)

Orthogonal Looped Transformer / OLT (arXiv:2612.24410v1, nộp 2026-12-15, https://arxiv.org/abs/2612.24410v1): looped transformer tái dùng cùng một lớp nhiều vòng để tăng độ sâu hiệu dụng nhưng mỗi vòng tốn suy luận; OLT ép cập nhật attention/MLP trực giao với hidden state (bỏ thành phần song song trước khi cộng residual) để mỗi vòng tạo hướng mới thay vì khuếch đại hướng cũ. Tác giả báo cùng ngân sách token huấn luyện perplexity thấp hơn ở 4 và 8 vòng trên bốn backbone 81M–330M, OLT 4 vòng ngang baseline 8 vòng với throughput giải mã +65–67% (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng cô lập cơ chế hình học của phép chiếu, không huấn luyện transformer: bốn chế độ cập nhật dùng chung mọi bài toán — `standard` (cộng nguyên delta), `orthogonal` (bỏ thành phần song song với h), `orthogonal_rescaled` (phần trực giao phóng lại bằng ||delta||), `parallel` (chỉ cộng thành phần song song, đối chứng ngược) — trên các bài toán có oracle chính xác: tích lũy thành phần mới bị nhiễm hướng cũ, sửa sai lý tưởng về đích, lớp ngẫu nhiên cố định lặp nhiều vòng, và gradient descent bậc hai.

```python
from algo_playground import novelty_task
novelty_task(components=8, beta=1.0, mode="orthogonal")["relative_error"]  # ~0 (khôi phục đúng từng thành phần)
novelty_task(components=8, beta=1.0, mode="standard")["coefficients"]      # [7.02, 3.51, ..., 1.0] lệch về thành phần sớm
```

### Benchmark (tái lập: `python benchmarks/bench_orthogonal_loop.py`)

- **Mặt lợi chính xác tuyệt đối khi thành phần song song là tự khuếch đại thuần**: mỗi vòng đề xuất delta = v_k + beta·h/||h|| (thành phần trực chuẩn mới cộng bản sao hướng hiện tại), đích là tổng đều K thành phần. Orthogonal khôi phục đúng từng v_k ở mọi beta (lỗi tương đối ~0 tại beta=0,5/1/2/4 và K=2..32) vì v_k trực giao span của h còn số hạng beta song song h bị chiếu xóa sạch. Standard lệch hệ số về thành phần sớm: beta=1, K=8 hệ số [7,02; 3,51; 2,42; 1,87; 1,53; 1,30; 1,13; 1,00], lỗi tương đối 2,389, cosine 0,796; beta=4 lỗi 9,850. Rescaled giữ hướng gần đúng (cosine 0,995 ở beta=1) nhưng mọi thành phần muộn bị phóng đúng sqrt(1+beta²)=1,41 lần nên lỗi độ lớn 0,387 — LayerNorm ở readout sẽ tha thứ lỗi này, readout nhạy chuẩn thì không.
- **Mặt hại cũng chính xác tuyệt đối: chuẩn không bao giờ giảm được**: ||h'||² = ||h||² + ||delta_perp||² từng vòng. Với cập nhật sửa sai lý tưởng delta = 0,5·(t−h) trong 32 vòng, orthogonal quay đúng hướng đích (góc cuối ~0°) nhưng lỗi còn sàn thuần độ lớn: đích bằng nửa chuẩn ban đầu ở góc 30° lỗi 0,519 (chuẩn cuối 1,02), đích gấp đôi lỗi 0,880; sửa thuần tỉ lệ (góc 0°) tiến bộ đúng bằng 0 ở cả hai chiều. Standard hội tụ hình học về 0 mọi ô. Bất kỳ việc gì cần thu nhỏ, quên, hay giảm biên độ dọc hướng hiện tại đều bất khả với phép chiếu thuần — model huấn luyện thật phải học cách né (đi vòng qua hướng khác), và cái né đó tốn vòng lặp.
- **Rescale cứu một phía, giết phía kia**: khớp lại chuẩn bước bằng ||delta|| giúp khi đích lớn hơn (góc 30°, tỉ lệ 2: lỗi 0,258 vs 0,880 orthogonal) nhưng phân kỳ khi đích nhỏ hơn (tỉ lệ 0,5: chuẩn 1 → 9,05, lỗi 8,560; góc 90° chuẩn 13,81) vì bước giữ nguyên độ lớn trong khi hướng quay xa dần khỏi đích. Hệ số phóng là 1/sin(theta): theta=30° phóng 2×, 10° phóng 5,76×, 5° phóng 11,47× — càng gần song song càng khuếch đại phần còn lại, kể cả nhiễu trong đó.
- **Lớp ngẫu nhiên cố định: đa dạng hướng tăng thật, nhưng lớp vẫn đề xuất song song ngày càng nhiều**: delta = tanh(W·LN(h)+b), d=64, TB 20 seed, gain=1, 16 vòng — tỉ lệ tham gia hướng bước (participation ratio) orthogonal 4,56 vs standard 1,60 (rescaled 6,38), cosine bước kề 0,767 vs 0,921, chuẩn cuối 11,52 vs 69,14. Nhưng cos(delta, h) của delta được đề xuất tăng theo vòng ở cả hai chế độ (−0,021 vòng 1 → 0,714 vòng 4 → 0,901/0,954 vòng 16 standard/orthogonal) nên năng lượng giữ lại sin²(theta) sụp 0,988 → 0,186/0,089: phép chiếu vứt phần song song đi chứ không dạy lớp ngừng đề xuất nó, và ở vòng 16 hơn 90% năng lượng cập nhật orthogonal bị vứt. Lợi thế độ sâu của OLT vì thế phải đến từ huấn luyện thích ứng với phép chiếu, không phải phép chiếu tự nó trên lớp đóng băng.
- **Luật tăng chuẩn đổi hẳn theo chế độ**: độ dốc log-log ||h|| theo số vòng 1–64: standard 1,077 (tuyến tính), orthogonal_rescaled 0,496 (căn bậc hai đúng Pythagoras khi chuẩn bước ~hằng), orthogonal 0,165 (dưới căn bậc hai vì retained sụp dần), parallel 0,771. Chuẩn cuối ở 64 vòng: 299,32 / 40,00 / 14,15 / 9,89.
- **Gradient descent bậc hai: sàn ở bước thận trọng, vùng tin cậy ở bước hung hăng**: d=32, 200 bước. eta=1/kappa: kappa=100 standard năng lượng 1,29e-02, orthogonal kẹt 53,33, rescaled 4,83. Nhưng eta=2/(1+kappa) (tối ưu standard) ở kappa=1000: standard 1,085e3 (tọa độ cứng dao động gần không tắt), orthogonal 2,847 — chặn chuẩn đóng vai trust region — còn rescaled phân kỳ 4,20e4. Cùng một phép chiếu là phanh hữu ích hay sàn lỗi tùy chế độ bước đi.

Giới hạn ghi rõ: delta ở đây hoặc lý tưởng hóa (novelty/target) hoặc lớp ngẫu nhiên đóng băng không huấn luyện; mô phỏng đo hình học của phép chiếu, không tái lập perplexity/throughput của paper. Khẳng định rút ra có điều kiện: phép chiếu mua đa dạng hướng và xóa tự khuếch đại với giá chuẩn đơn điệu không giảm và năng lượng đề xuất bị vứt tăng theo vòng — huấn luyện cùng phép chiếu (như OLT làm) là phần quyết định, không phải phép chiếu đứng một mình.


## v0.64.0 — Chèn cạnh thoát nhóm phân cực: greedy tối ưu một bước, mù thượng nguồn (mô phỏng arXiv:2612.26490)

Optimizing Expected Random-Walk Escape via Link Insertions (arXiv:2612.26490v1, nộp 2026-12-16, https://arxiv.org/abs/2612.26490v1): thêm cạnh để giảm tách biệt hai nhóm nút R/B vốn thuộc họ bài toán NP-hard theo mục tiêu hitting time; tác giả đổi mục tiêu sang xác suất kỳ vọng một bước của random walk chạm nhóm đối diện, chứng minh greedy tối ưu trong thời gian đa thức cho đồ thị có hướng/vô hướng và personalized PageRank, chất lượng ngang/vượt state-of-the-art dù tối ưu mục tiêu khác, nhanh hơn tới 4 bậc độ lớn (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng cô lập cơ chế toán học bằng oracle vét cạn trên đồ thị nhỏ, không chạy trên mạng thật: mục tiêu một bước có hướng (tách được theo nguồn, dạng đóng lợi ích biên), bản vô hướng (ghép cặp hai đầu mút), hitting time chính xác bằng giải hệ tuyến tính (kể cả vùng chết cho kỳ vọng vô hạn), và khối lượng personalized PageRank phía đối diện theo hệ số restart alpha.

```python
from algo_playground import greedy_escape, make_sbm
adj, groups = make_sbm(60, p_in=0.08, p_out=0.01, seed=7)
greedy_escape(adj, groups, budget=20).objective  # 0.1684, tối ưu chính xác
```

### Benchmark (tái lập: `python benchmarks/bench_walk_escape.py`)

- **Có hướng, greedy là tối ưu chính xác chứ không phải xấp xỉ**: nút nguồn u có d cạnh ra, c cạnh chéo; chèn k cạnh chéo cho xác suất thoát (c+k)/(d+k) — chỉ phụ thuộc số cạnh chèn *từ u*, đích cụ thể không quan trọng (test khẳng định đổi đích không đổi mục tiêu). Lợi ích biên (d-c)/((d+k)(d+k+1)) giảm dần nên bài toán là phân bổ ngân sách cho các dãy biên giảm dần, greedy chọn biên lớn nhất từng bước là tối ưu: khoảng cách tới oracle vét cạn đúng 0,0 trên 80 đồ thị nhỏ, và heap lười chạy n=2.000, ngân sách 250 trong 17,6 ms (escape 0,0836 → 0,1407) trong khi vét cạn phải chọn 250 trong ~10^6 ứng viên.
- **Nguồn tối ưu là nút bậc thấp, không phải hub**: SBM 60 nút/nhóm, p_out=0, ngân sách 20 — greedy 0,0583, ngẫu nhiên 0,0315, heuristic bậc cao 0,0187, bậc thấp 0,0583 (bằng đúng greedy vì c=0 mọi nút thì biên chỉ phụ thuộc bậc). Ở p_out=0,01/0,05 bậc thấp vẫn gần greedy (0,1651/0,4007 vs 0,1684/0,4034 ở b=20) còn bậc cao thua xa; bậc trung bình của nguồn được chọn ở b=60 là 3,17–5,49 vs 4,67–7,59 toàn đồ thị, tối đa 1–3 cạnh/nguồn — ngân sách rải mỏng lên nhiều nút yếu thay vì dồn vào hub, ngược trực giác "nối các đầu mối".
- **Vô hướng phá tính chính xác, nhưng chỉ vừa đủ để biết**: một cạnh chạm cả hai đầu mút nên lựa chọn hai phía ghép cặp nhau. Phản ví dụ cụ thể trong test: greedy 0,443750 vs oracle 0,445833 (thua 0,0021 ở b=3); nhưng trên 160 trường hợp SBM vô hướng ngẫu nhiên greedy không thua lần nào. Bảo đảm mất đi, thiệt hại thực nghiệm gần như không đo được ở quy mô này.
- **Mục tiêu một bước mù thượng nguồn — cái giá của việc đổi mục tiêu**: đồ thị dựng tay (chuỗi R dồn vào hub, một lá bậc 1 không ai trỏ tới, chưa có cầu), b=1: cạnh tối ưu một bước nối lá sang B (escape 0,0227) nhưng cả 12 nút nguồn vẫn hitting time vô hạn — kể cả lá, vì lá còn cạnh quay về vùng chết nên xác suất chạm đích chỉ 1/2. Cạnh tối ưu hitting nối hub sang B: escape chỉ 0,0041 (thấp hơn 5,5 lần, gần như vô hình với mục tiêu một bước) nhưng cứu toàn bộ thượng nguồn, hitting trung bình 32,9. Trên SBM nhỏ b=2, cạnh tối ưu một bước thua hitting tối ưu 19/30 seed (thua trung bình 1,42 bước khi cả hai hữu hạn); ngược lại cạnh tối ưu hitting thua escape tối ưu trung bình 0,0316. Greedy hitting thật (thử mọi ứng viên, giải hệ tuyến tính mỗi lần — đúng cái đắt mà bài toán gốc tránh) thua oracle 0/30.
- **PPR nội suy giữa hai mục tiêu theo alpha**: greedy PPR gần oracle (thua 0–1/20 seed ở b=3, khoảng cách lớn nhất 0,0001), nhưng cạnh tối ưu PPR tách dần khỏi cạnh tối ưu một bước khi alpha nhỏ: SBM 12/nhóm chưa có cạnh chéo, 5 cạnh — alpha=0,85 khối lượng phía đối diện greedy PPR 0,0473 vs cạnh một bước 0,0468 (gần như trùng), alpha=0,15 là 0,5389 vs 0,3747, alpha=0,05 là 0,6981 vs 0,4731. Restart càng hiếm, walk càng lang thang dài và vị trí cầu nối trong cấu trúc thượng nguồn càng quan trọng — đúng phần thông tin mục tiêu một bước vứt bỏ.
- **Lợi ích biên cạn dần theo ngân sách**: SBM p_out=0,01 escape 0,1193 (b=0) → 0,2262 (b=60) → 0,5228 (b=480), lợi ích mỗi cạnh giảm 0,00292 (10 cạnh đầu) → 0,00055 (240 cạnh cuối); conductance tăng 0,129 → 0,508 cùng lúc nhưng không phải thứ được tối ưu trực tiếp.

## v0.65.0 — Conformal prediction khi dữ liệu hiệu chuẩn bị lộ (mô phỏng arXiv:2612.27189)

Conformal Prediction Under Calibration Data Leakage in Language Models (arXiv:2612.27189v1, nộp 2026-12-16, https://arxiv.org/abs/2612.27189v1): split conformal chỉ đáng tin khi tập hiệu chuẩn exchangeable với test, nhưng ví dụ hiệu chuẩn từng xuất hiện lúc fine-tune sẽ có nonconformity score thấp bất thường vì model đã ghi nhớ, kéo ngưỡng quantile xuống và làm tập dự báo quá nhỏ trên dữ liệu thật. Tác giả báo qua 48 checkpoint: coverage danh nghĩa 90% giảm 90,0% (hiệu chuẩn dành riêng) xuống 59,1% (lộ toàn bộ, hai epoch), kích thước tập 2,28 → 0,98, 8,2% tập rỗng; lộ một nửa coverage còn 81,1% (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng cô lập cơ chế bằng classifier tổng hợp 4 lớp (logit lớp đúng mu + nhiễu, ghi nhớ cộng boost=0,65/epoch vào logit lớp đúng chỉ cho ví dụ hiệu chuẩn bị lộ, score LAC 1 − p_true) kèm hai oracle giải tích: sàn coverage khi ghi nhớ bão hòa và mô hình thang score F(s)=s^gamma có coverage dạng đóng hai chế độ.

```python
from algo_playground import coverage_floor, power_model_coverage
coverage_floor(0.5, 0.1)              # 0.8 — sàn khi lộ một nửa, ghi nhớ hoàn hảo
power_model_coverage(1.0, 0.6, 1.5, 0.1)  # 0.228 — lộ toàn bộ, co score 60%
```

### Benchmark (tái lập: `python benchmarks/bench_conformal_leakage.py`)

- **Lộ toàn bộ hai epoch tái hiện đúng thang số liệu paper**: coverage 0,893 → 0,573, kích thước tập 2,19 → 0,89, tập rỗng 0% → 14,5% (paper: 90,0% → 59,1%, 2,28 → 0,98, rỗng 8,2%). Lộ một nửa coverage 0,825 (paper 81,1%), lộ 25% còn 0,866, lộ 75% còn 0,740 — thiệt hại không tuyến tính theo tỉ lệ lộ vì quantile chỉ cần một phần khối score thấp đủ lớn để bị kéo.
- **Sàn bão hòa: ghi nhớ thêm không hại thêm khi đã lộ một phần**: nếu tỉ lệ lộ f < 1−alpha, coverage không xuống dưới ((1−alpha)−f)/(1−f) dù ghi nhớ hoàn hảo — lộ một nửa sàn đúng 0,80, mô phỏng epoch 3/5/10 đứng yên 0,784/0,782/0,782 (sai số hữu hạn mẫu quanh sàn), trong khi lộ toàn bộ sụp tiếp 0,360 → 0,072 → 0,000 và tập rỗng 53,7% → 92,1% → 100%. Hệ quả ngược: khi đã bão hòa, giảm epoch một chút không cứu được gì; phải giảm tỉ lệ lộ.
- **Mô hình thang hai chế độ**: coverage dạng đóng là max của chế độ chưa bão hòa (1−alpha)/((1−f)+f(1−m)^−gamma) và sàn bão hòa, khớp mô phỏng tới 0,004 trên mọi ô quét (f=0,5 mọi m đều 0,800 dạng đóng vs 0,804 mô phỏng; f=1, m=0,6 là 0,228 vs 0,226) và khớp nghiệm số CDF hỗn hợp tới 5e-16 trên lưới f×m×gamma. Chế độ bão hòa là chỗ trực giác "co score đều thì quantile co đều" sai: quantile vượt 1−m thì toàn bộ khối lộ đã nằm dưới nó.
- **Thêm dữ liệu hiệu chuẩn không sửa được thiên lệch**: n_cal 100 → 10.000 coverage trung bình đứng yên 0,602 → 0,575 trong khi độ lệch chuẩn co 0,056 → 0,009 — khoảng tin cậy thu hẹp quanh giá trị sai, trông càng "chắc chắn" càng nguy hiểm.
- **Thuốc chữa**: lọc oracle (bỏ đúng phần lộ) khôi phục 0,893; lọc theo điểm nghi ngờ thành viên p_true bỏ 50% ví dụ dễ nhất đạt 0,896, kích thước 2,21 gần như oracle — nhưng bỏ 75% thì coverage phình 0,948, tập 2,74 (cắt đuôi score thấp làm quantile phình, ví dụ sạch dễ bị bỏ oan). Sửa ngưỡng theo hệ số mô hình thang: biết đúng m khôi phục 0,909, ước lượng thấp m=0,2 thay vì 0,6 chỉ lên 0,323, ước lượng cao m=0,9 phình thành 1,000; riêng chế độ bão hòa sửa ngưỡng không nhạy với m (chỉ f quyết định) nên ước lượng sai vẫn đúng. Bổ sung dữ liệu tươi pha loãng rất chậm: lộ toàn bộ 1.000 ví dụ cần +4.000 tươi mới lên 0,882, +9.000 mới 0,890 — thay thế rẻ hơn bổ sung vì phần lộ không bao giờ rời khỏi hỗn hợp.
- **Giỏi lên thật không phá coverage, ghi nhớ mới phá**: cùng boost áp dụng cho cả hiệu chuẩn lẫn test (model giỏi thật) coverage giữ 0,893, tập co 2,19 → 0,98; boost chỉ phía hiệu chuẩn coverage sụp 0,573. Conformal bất biến dưới biến đổi đơn điệu hai phía (test khẳng định co mọi score cùng hệ số thì từng tập dự báo không đổi) — lộ dữ liệu là biến đổi một phía.
- **Mondrian che giấu sụp đổ theo lớp**: chỉ lớp 0 bị lộ, coverage biên 0,843 trông gần ổn nhưng lớp 0 còn 0,606 trong khi ba lớp sạch 0,913–0,931. Quét alpha: alpha càng lớn thiệt hại càng nặng (danh nghĩa 0,50 → coverage lộ 0,134, rỗng 84,9%; danh nghĩa 0,99 → 0,899) vì quantile thấp nằm sâu trong khối bị ghi nhớ. Độ khó mu không đổi coverage lộ (đúng 0,573 mọi mu 0,4–2,4, dịch logit triệt tiêu) chỉ đổi kích thước tập 3,27 → 1,01.

## v0.66.0 — Vách trễ điều khiển liên tục + Smith predictor (mô phỏng arXiv:2612.25689)

Surviving the Delay Cliff in Continuous Control RL (arXiv:2612.25689v1, nộp 2026-12-16, https://arxiv.org/abs/2612.25689v1): policy huấn luyện không trễ sụp khi hành động trễ vài bước; Smith predictor vòng hở cuộn trạng thái trễ bằng hành động đã xếp hàng, cộng mượt hành động chịu nhiễu/lệch mô hình, lọc innovation học được chỉ giúp hẹp. Tác giả báo PPO mất 91% return ở trễ 3–5 bước trên 5 benchmark MuJoCo; trễ 4 + nhiễu sigma=0,05 Smith mượt khớp IQM 0,750 so với 0,380 mượt nhẹ; lọc học được sigma=0,10 chỉ 0,719 → 0,724 (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng cô lập cơ chế bằng cây không ổn định x'' = 9,8x + u (con lắc ngược tuyến tính hóa, dt=0,05), policy LQR giải DARE bằng lặp giá trị (K = [21,509; 6,941], chi phí oracle không trễ 2,092 = x0'Px0), trễ quan sát d bước, kèm hệ vô hướng giải tích x_{t+1} = a·x_t − k·x_{t−d} với biên ổn định dạng đóng.

```python
from algo_playground import integrator_k_max, simulate_delay
integrator_k_max(4)                    # 0.347 — gain ổn định tối đa, bộ tích phân trễ 4
simulate_delay(4, "naive").cost        # 5900.3 — policy không trễ chạy nguyên xi
simulate_delay(4, "smith").cost        # 2.092 — bằng đúng oracle không trễ
```

### Benchmark (tái lập: `python benchmarks/bench_delay_cliff.py`)

- **Vách là vách, không phải dốc**: chi phí naive theo trễ d=0..8 là 2,092 / 2,183 / 2,713 / 7,373 rồi nhảy 5.900 ở d=4 (200 ms), sụp hẳn (|x|>5) từ d=5. Ba bước đầu chỉ tốn +4%/+30%/+252%, bước thứ tư tốn ×2.800 — đúng hình "delay cliff" paper mô tả, và nó đến từ pha chứ không từ độ lớn gain.
- **Smith neo lại khôi phục chính xác oracle**: cuộn x_{t−d} tới t bằng mô hình đúng + hành động đã áp dụng cho chi phí đúng 2,092 ở mọi d=0..12 (test khẳng định sai số <1e-9). Lệch mô hình a_hat/a = 0,5–1,5 vẫn sống, chi phí 3,884/2,447/2,162/2,092/2,146/2,294/2,627 — bất đối xứng nhẹ: đánh giá thấp độ không ổn định (a_hat<a) hại hơn đánh giá cao cùng tỉ lệ.
- **Smith vòng hở kinh điển bất ổn nội tại trên cây không ổn định**: trạng thái mô hình tự chạy song song + innovation trễ cũng bằng oracle khi mô hình hoàn hảo, và lọc innovation beta=0,1 là thuốc nhiễu thuần tốt nhất (sigma=0,1: 3,586 so với Smith neo lại thô 96,143) — nhưng lệch mô hình chỉ 5% hoặc nhiễu quá trình 0,05 là sụp 100% (chi phí ~230–255), vì xm tự phân kỳ hàm mũ và phép trừ innovation chỉ hủy được phần đã thấy cách đây d bước. Neo lại từ quan sát mỗi bước là chi tiết quyết định sống/chết, không phải chi tiết cài đặt.
- **Mượt và lọc đều có liều tối ưu, quá liều là chết**: sigma=0,1, mượt hành động lambda=2 cắt chi phí 96,143 → 35,320 và độ giật |Δu| hơn nửa, nhưng lambda=10 sụp 100% (mượt quá = thêm trễ pha). Lọc EMA quan sát beta=0,4 đạt 35,819, beta=0,2 sụp 100% cùng lý do. Lọc EMA còn hại khi nhiễu nằm ở quá trình chứ không ở cảm biến (beta=0,5: 10,298 so với không lọc 8,262) — nó làm chậm phản ứng với thay đổi thật.
- **Giảm gain cứu naive được một đoạn, rồi cửa sổ đóng hẳn**: gain tốt nhất co đều theo d (1,00 → 0,85 → 0,75 → 0,65 → 0,55 → 0,50 ở d=0..5, chi phí d=5 còn 3,538), d=6 đã 33,597, d≥7 không gain nào trong lưới cứu nổi (>199). Hệ vô hướng giải thích: bộ tích phân k_max(d) = 2·sin(pi/(4d+2)) co như pi/(2d+1) (khớp tìm nghiệm Durand–Kerner tới 1e-5), cây không ổn định a=1,2 cần thêm k>0,2 nên cửa sổ (0,200; 0,267) ở d=4 đóng hẳn từ d=5 — không tồn tại gain hằng nào ổn định, bắt buộc phải dự đoán.
- **Jitter và nhiễu quá trình là giới hạn còn lại của dự đoán**: jitter độ trễ ±1 bước chỉ tốn 2,092 → 2,393, ±2 sụp 30% (cuộn sai số bước = dự đoán sai trạng thái). Nhiễu quá trình cộng vào vận tốc: Smith 2,343/8,262/26,717 so với oracle 2,166/3,837/9,016 ở sigma 0,01/0,05/0,10 — dự đoán mù với cú đẩy trong d bước gần nhất nên chi phí tăng nhanh gấp ~3 lần oracle, phần này không bộ lọc nào lấy lại được vì thông tin chưa tới.

## v0.67.0 — Lấy mẫu trong không gian trọng số: biên khớp nhiệt độ, phân phối chung thì không (mô phỏng arXiv:2612.27227)

Sampling a Language Model by Perturbing Its Weights (arXiv:2612.27227, nộp 2026-12-16, https://arxiv.org/abs/2612.27227): thay vì cố định trọng số rồi lấy mẫu token theo nhiệt độ, cộng nhiễu Gaussian đẳng hướng có thang tương đối theo RMS từng tensor, rút một "model lân cận" rồi giải mã greedy top-1 suốt chuỗi; phân phối top-1 là tần suất mỗi token thắng trên quần thể model nhiễu. Tác giả báo phân phối top-1 khớp gần phân phối token ở một nhiệt độ tương ứng (nhiễu lớn khớp nhiệt độ cao hơn), JSD trung vị khớp tốt nhất 0,000–0,047 nat sau hiệu chỉnh thang nhiễu, pass@16 chênh token-space tối đa 1,62 điểm % ở ba benchmark code/toán trên OLMo-3-7B, Qwen3-8B hơn +3,54 điểm MBPP+ và +1,56 điểm LiveCodeBench nhưng kém −6,02 điểm MathArena, và nhiễu chỉ lớp chuẩn hóa (<0,01% tham số) khôi phục phần lớn biến thiên (số liệu tác giả công bố, chưa tự tái lập ở đây).

Mô phỏng cô lập cơ chế bằng LM đồ chơi tự hồi quy (vocab 16, ngữ cảnh token trước, embedding → MLP tanh → chuẩn hóa RMS có gain → logits, 928 tham số), kèm oracle dạng đóng cho nhiễu cộng thẳng vào logits: Gaussian iid cho P(top-1) cầu phương một chiều, Gumbel cho đúng softmax(z/T).

```python
from algo_playground import make_toy_lm, top1_distribution_mc, best_temperature
from algo_playground.weight_sampling import logits
import random
model = make_toy_lm(seed=7)
p = top1_distribution_mc(model, 3, 0.35, 3000, random.Random(1))
best_temperature(p, logits(model, 3))   # (0.663, 0.0061) — sigma=0,35 ~ nhiệt độ 0,66
```

### Benchmark (tái lập: `python benchmarks/bench_weight_sampling.py`)

- **Biên top-1 khớp nhiệt độ rất tốt, đúng tuyên bố paper**: sigma 0,02→0,8 cho P(top-1) 0,999→0,187, nhiệt độ tương đương T* tăng đều 0,051→1,961 (xấp xỉ T* ≈ 2·sigma ở vùng giữa), JSD khớp nhất chỉ 0,0000–0,0094 nat. Nhìn một vị trí thì hai cách lấy mẫu gần như không phân biệt được.
- **Nhưng đuôi khác họ**: xác suất lật một khoảng cách logit gap bằng Phi(−gap/(s·√2)) — siêu hàm mũ — so với tỉ lệ softmax exp(−gap/T) hàm mũ. Ở s=0,5, gap=3: Gaussian lật 1,1e-05, softmax T=1 cho 4,98e-02, chênh ~4.500 lần. Nhiệt độ khớp ở token á quân sẽ thổi phồng xác suất token kém xa; khớp biên là khớp ở vùng đầu phân phối, không phải toàn bộ.
- **Phân phối chung của cả chuỗi không khớp ở bất kỳ nhiệt độ nào**: vocab 6, chuỗi dài 4 liệt kê đủ, JSD biên tại T*=0,728 chỉ 0,0012 nhưng JSD chung 0,3649 (trần ln2=0,6931), quét mọi T tốt nhất vẫn 0,3255. Lý do cấu trúc: một model nhiễu cố định chỉ sinh được 177/1.296 chuỗi có xác suất dương — chuỗi là hàm xác định của model, nên lấy mẫu trọng số là lấy mẫu *chế độ mạch lạc*, không phải lấy mẫu chuỗi. Hệ quả đo được: chuỗi greedy (mode) được giữ nguyên vẹn 19,5% ở sigma=0,35 so với 0,39% của lấy mẫu token tại nhiệt độ tương đương (pass@16: 0,969 so với 0,061), mode á quân 15,4% so với 2,28% — và chuỗi không mạch lạc thì 0/4.000 mẫu trọng số chạm tới. Đây là mặt hai lưỡi của kết quả pass@k trong paper: thắng khi đáp án đúng là một mode mạch lạc, thua khi cần khám phá ngoài các mode.
- **Cố định model là toàn bộ cơ chế**: rút nhiễu lại từng token cho kết quả gần như lấy mẫu token (400/400 chuỗi khác nhau, I(X0;X12)=0,157 so với token 0,174), trong khi model cố định chỉ 144 chuỗi khác nhau/400, I(X0;X12)=0,675, 93,8% chuỗi rơi vào chu kỳ ≤4 (ngữ cảnh hữu hạn nên greedy của một model cố định cuối cùng tuần hoàn — bản thu nhỏ của hiện tượng lặp khi greedy). Entropy biên vị trí 12 gần nhau (1,919 so với 2,220) che giấu tương quan dài hạn chênh gấp ~4 lần.
- **Gain chuẩn hóa gánh phần lớn biến thiên, đúng hướng paper**: nhiễu chỉ gain (24/928 = 2,6% tham số ở bản đồ chơi, paper <0,01% ở model thật) tại sigma=0,2 cho entropy 0,438 so với 0,764 nhiễu toàn bộ, T* 0,208 so với 0,388 — hơn nửa hiệu ứng từ 1/39 số tham số, vì gain nhân trực tiếp vào mọi chiều hidden trước đầu ra. Ngược lại tensor RMS nhỏ (b, c) nhiễu riêng cho entropy đúng 0: thang tương đối theo RMS "tắt tiếng" chúng. Đổi sang thang tuyệt đối chung tại sigma=0,1 làm phân phối nóng hơn hẳn (entropy 0,941 so với 0,573, T* 0,461 so với 0,280) — lựa chọn thang nhiễu là một núm nhiệt độ ẩn.

## v0.68.0 — Ước lượng tài nguyên lượng tử ba mức estimate/analyze/track (mô phỏng PennyLane 2.0)

PennyLane 2.0 open beta (Xanadu, blog chính thức 2026-12-16, https://www.pennylane.ai/blog/2026/12/pennylane2-release-2.0.0b1): framework lượng tử viết lại cho FTQC với ba mức hồ sơ tài nguyên — `qp.estimate` ước lượng qua phân tích đường phân rã không thay cổng thật, `qp.analyze` trên biểu diễn đã biên dịch, `qp.track` đếm chính xác lúc chạy. Hãng báo ước lượng workload 101 qubit ~2 giây trên laptop (483.484 CNOT, 258.849 RZ, 2.093 T), ép một đường phân rã khác tăng đúng 30.240 CNOT, estimate nhanh hơn analyze ~6 lần (số liệu hãng công bố, chưa tự tái lập ở đây).

Mô phỏng cô lập cơ chế bằng đồ thị phân rã toán tử đồ chơi (toffoli/adder/mcx nhiều đường phân rã, ancilla sạch từng rule) với oracle vét cạn mọi tổ hợp rule, và hỏi mỗi mức nói dối ở đâu.

```python
from algo_playground import make_demo_registry, estimate_resources, pareto_frontier
reg = make_demo_registry()
est = estimate_resources(reg, "workload", {"T": 10, "CNOT": 1, "H": 0.1, "RZ": 5})
est.counts   # {'RZ': 200, 'H': 446, 'CNOT': 1188, 'T': 712}
len(pareto_frontier(reg, "workload"))   # 32 điểm Pareto
```

### Benchmark (tái lập: `python benchmarks/bench_resource_estimate.py`)

- **Estimate tuyến tính, analyze hàm mũ — nhờ chia sẻ subcircuit**: chuỗi op_i gọi op_{i-1} hai lần, estimate DP thăm đúng depth+1 op (26 op ở depth 25, ~0,1 ms) trong khi analyze mở rộng đầy đủ 67.108.863 node. Khoảng cách không nằm ở thuật toán đếm mà ở biểu diễn: DAG có memo so với cây mở rộng. Ép một đường phân rã khác cho chênh lệch chính xác như hãng báo: ép toffoli sang rule nhẹ-CNOT đổi T 712→1.926 (+1.214) lấy CNOT 1.188→664 (−524) trên workload đồ chơi.
- **Đếm cổng là vector Pareto, vô hướng hóa có điểm mù**: workload có 32 điểm Pareto (T 712–2.136, CNOT 654–1.188); trọng số w_T lật lựa chọn tại các ngưỡng sắc (w_T ≤ 0,2 chọn rule nhẹ-CNOT T=1.926/CNOT=664, w_T ≥ 3 chọn standard T=712/CNOT=1.188). Điểm Pareto non-convex dựng tay (T=40, CNOT=70) không là tối ưu của *bất kỳ* trọng số nào — estimate theo một trọng số duy nhất không bao giờ báo nó — nhưng là điểm duy nhất khả thi dưới trần cứng T ≤ 40 và CNOT ≤ 70. Frontier tính theo vị trí gọi (hai lần gọi cùng op phân rã khác nhau) trội hơn lựa chọn toàn cục một-rule-mỗi-op; tối ưu vô hướng thì hai ngữ nghĩa trùng nhau.
- **Bỏ qua ngân sách ancilla làm estimate lạc quan tới 2,3 lần**: rule rẻ đòi ancilla sạch (adder lookahead giữ 6, thang mcx tích lũy 7). Ngân sách 7→4→2→0 đẩy chi phí 9.353→11.686→13.980→21.522 theo bậc thang rule rơi rụng, không trơn. Song song cộng ancilla thật (4× mcx8 song song cần 28) trong khi giả định tuần tự lấy max (7) — estimate đúng cổng vẫn sai qubit.
- **Estimate danh nghĩa là một phân vị, không phải cam kết**: chương trình adder + vòng repeat-until-success p=0,1 (kỳ vọng 10 vòng) + nhánh hiếm 5% đắt: estimate 1.144, track 4.000 mẫu mean 1.176 nhưng p50 chỉ 745, p95 6.594 (5,8× estimate), P(track > estimate) = 0,233, P(> 2×) = 0,067, worst-case vô hạn vì đuôi hình học (P(vòng > 20) = 0,122, phân vị 99% = 44 vòng so kỳ vọng 10). Báo một con số estimate là giấu cả phân phối.
- **Đếm thô đếm thừa khi cổng kề hủy nhau**: peephole track rút dãy H,H lặp 1.000→0, RZ(0,01)×1.000 cùng qubit →1 cổng, T×1.000→0, trong khi dãy ngẫu nhiên 5 loại/4 qubit chỉ 1.000→911. Mức đếm thừa phụ thuộc cấu trúc chương trình, không sửa bằng hệ số chung được.
- **Ngân sách lỗi rotation bị estimate ngây thơ thiếu ~3n·log2(n) cổng T**: n rotation chia ngân sách lỗi tổng 1e-6 thì mỗi cái phải tổng hợp tới 1e-6/n; naive nhân n × T(1e-6) thiếu 14,3% ở n=10, 25% ở n=100, 40% ở n=10.000 (600.000 so 1.000.000 T). Lỗi tổng là ràng buộc toàn cục mà estimate từng toán tử không thấy.

## v0.69.0 — Tổng hình chữ nhật 2D: sáu cấu trúc, sáu giả định

Bài toán: cộng delta tại một điểm, hỏi tổng trong hình chữ nhật đóng. Sáu cấu trúc cùng đúng nhưng đặt cược vào sáu giả định khác nhau — brute force (dữ liệu nhỏ), prefix sum (không có update), Fenwick 2D (lưới đặc vừa bộ nhớ), sqrt decomposition (block vừa tay), quadtree thưa (điểm cụm lại), BIT nén tọa độ (tập điểm biết trước), và CDQ divide & conquer offline (toàn bộ dãy thao tác biết trước, thứ tự bộ phận 3 chiều thời gian/x/y).

```python
from algo_playground import Fenwick2D, QuadTree2D, cdq_rectangle_queries
fw = Fenwick2D(512, 512); fw.add(10, 20, 5); fw.rect_sum(0, 0, 100, 100)  # 5
qt = QuadTree2D(0, 0, 10**9, 10**9)   # miền khổng lồ, node chỉ dọc đường tới điểm
cdq_rectangle_queries([("add", 1, 1, 4), ("query", 0, 0, 9, 9)])  # [4]
```

### Benchmark (tái lập: `python benchmarks/bench_range2d.py`)

- **Prefix sum query O(1) mua bằng update O(W·H)**: lưới 512×512, query chạm đúng 4 ô so với 36 ô của Fenwick, nhưng update tại (0,0) chạm 262.144 ô, tại (511,511) chỉ 1 ô — chi phí phụ thuộc vị trí, trung bình ~W·H/4 = 65.536 ô, xóa sạch lợi thế query của ~2.048 query. Trên lưới 256 trộn đọc/ghi, prefix thua Fenwick ngay cả khi 99% là query (402.265 vs 124.536 ô chạm trên 2.000 op; quadtree lúc này còn thắng cả Fenwick, 96.936, vì query lớn dừng ở node cao), và ở 50% query thì thua ~189 lần. "Query nhanh nhất" trong bảng so sánh tĩnh là thảm họa đầu tiên khi workload có ghi.
- **Block sqrt tối ưu theo ô chạm khác theo đồng hồ**: hình chữ nhật tối đa 256 trên lưới 256, ô chạm ít nhất ở block=4 (1,80 triệu) nhưng thời gian nhanh nhất ở block=16 (0,42 s vs 0,72 s) — chi phí Python cho mỗi block lặp không được đếm trong ô chạm. Hình nhỏ (tối đa 16) thì block nhỏ thắng cả hai thước đo; không có hằng số block vũ trụ, nó phụ thuộc kích thước hình và chi phí vòng lặp của ngôn ngữ.
- **Quadtree cược vào cụm**: 5.000 điểm cụm 4 tâm chỉ cần 2.005 node, query giữa miền thăm 21 node; cùng 5.000 điểm rải đều cần 73.001 node (36 lần) và query thăm 757 node. Query toàn miền luôn thăm đúng 1 node (dừng ở gốc) bất kể phân phối — lợi thế biến mất đúng ở phân phối "đẹp" nhất, không phải xấu nhất.
- **Cùng diện tích, khác chu vi, khác chi phí**: vuông 256×256 thăm 37 node, dải 1024×64 cùng diện tích thăm 245 node (6,6 lần) — chi phí quadtree đi theo chu vi biên cắt qua node, không theo diện tích. Query một điểm thăm 33 node, gần bằng query vuông lớn.
- **Nén tọa độ đổi bộ nhớ lấy điều kiện biết trước**: 10.000 điểm trên miền 10^9×10^9 lưu 71.728 mục (7,17/điểm, O(P log P)) thay vì 10^18 ô đặc, query 15 ô; nhưng điểm ngoài tập khai báo lúc build bị từ chối thẳng — chèn điểm mới là rebuild.
- **CDQ offline chỉ thắng nơi cấu trúc đặc không dựng nổi**: lưới 512 vừa bộ nhớ, CDQ chậm hơn Fenwick online ~3 lần ở 32.000 op (~1,0 s vs ~0,34 s) dù cùng độ phức tạp log² — hằng số chia-để-trị và việc tách mỗi query thành 4 prefix. Ở tọa độ 10^9, CDQ ~0,18 s thắng brute ~0,40 s (quét 4,50 triệu điểm) và là lựa chọn duy nhất trong nhóm không cần biết trước tập điểm; cái giá là không trả lời được query nào trước khi thấy hết tương lai.

## v0.70.0 — Ngoại suy logits thất bại FLEx: dấu tối ưu lật theo tỉ lệ tránh-lặp/neo-họ (mô phỏng arXiv:2612.21487)

Paper *Thanks for Failing* (2026-12-14) đối đầu hai nguyên thủy sinh mẫu lúc kiểm thử: independent (đa dạng, không học từ thất bại) và sequential (học từ thất bại nhưng kẹt trong lối sai), rồi ngoại suy hiệu logits của chúng — tác giả báo solve@8 +3,3 điểm % so independent, +11,5 so sequential. Abstract không nêu dấu/hệ số ngoại suy, nên ở đây quét hệ số **có dấu** trên bài toán đồ chơi có oracle chính xác: 1 cách đúng, họ bẫy 3 cách sai hấp dẫn cùng họ suy luận, 4 cách trung tính. Logits tuần tự dịch bởi hai lực đối nghịch — tránh lặp (`-avoid` cho cách đã thử) và neo họ (`+anchor` cho mọi cách cùng họ với thất bại, bão hòa ở cap). `z(alpha) = z + alpha·shift`: alpha=0 independent, alpha=1 sequential, alpha âm ngoại suy ngược hướng tuần tự, alpha>1 khuếch đại hướng tuần tự. solve@k/đa dạng/lặp/bẫy tính đúng bằng DP bitmask trên tập thất bại.

```python
from algo_playground import make_flex_problems, flex_average_metrics, flex_best_alpha
problems = make_flex_problems(48)
flex_average_metrics(problems, -0.75)["solve"]   # 0.4225, thắng independent 0.4148
flex_best_alpha(problems, [x/4 for x in range(-12, 17)])  # (-0.75, {...})
```

### Benchmark (tái lập: `python benchmarks/bench_flex_decoding.py`)

- **Chế độ neo họ đáng kể tái lập đúng thứ hạng paper**: avoid=1,0 anchor=0,5 cho independent solve@8 0,4148 > sequential 0,3922, và ngoại suy ngược alpha=-0,75 đạt 0,4225 (+0,8 điểm % so independent, +3,0 so sequential). Nội suy alpha=0,5 (trung bình logits) nằm giữa hai nguyên thủy 0,4036 — trung bình hai cái dở không ra cái hay, phải đi *qua* independent về phía ngược sequential.
- **Thắng không nhờ đa dạng**: alpha=-0,75 có ít đáp án khác nhau hơn independent (unique 3,36 vs 3,60) và lặp lại nhiều hơn (2,92 vs 2,70), nhưng ít lần thử rơi vào họ bẫy hơn (4,34 vs 4,54). Đối chứng independent chỉnh nhiệt độ T=0,718 để khớp đúng unique 3,36 chỉ đạt solve 0,3253 — hướng dịch chuyển mang thông tin thật (đẩy khỏi họ đã thất bại), không phải chỉ là núm đa dạng. Sequential thì đa dạng nhất (3,82) mà solve thấp nhất trong ba: đa dạng trong họ bẫy là đa dạng vô ích.
- **Dấu tối ưu lật theo tỉ lệ avoid/anchor**: avoid=3,0/anchor=0,6 thì sequential đã 0,6562 và khuếch đại alpha=+4 chạm 0,9944; avoid=0 (chỉ neo họ) sequential sụp 0,2838 còn alpha=-3 vọt 0,8015. Cùng một công thức ngoại suy, dấu đúng phụ thuộc lực nào trong shift đang chiếm ưu thế — hệ số FLEx chỉnh trên một mô hình/benchmark không có lý do gì giữ nguyên dấu khi tỉ lệ này đổi.
- **Họ bẫy càng đông, ngoại suy ngược càng đáng**: bẫy 1 thành viên sequential thắng independent (0,6210 vs 0,5522, best alpha=+4) vì neo họ không còn ai để neo; bẫy 5 thành viên sequential sụp 0,2719, best alpha=-1,75 cứu lên 0,3992. Bẫy yếu (mu=0,2) best alpha=0 — không có gì để ngoại suy. Bão hòa neo họ là van an toàn của sequential: cap=1 sequential 0,4592 thắng independent, cap≥2 thua; cap càng lớn alpha tối ưu càng âm.
- **Lợi ích là cửa sổ ngân sách giữa**: flex−ind = 0 ở budget=1, +0,0008 ở 2, +0,0046 ở 4, +0,0077 ở 8, +0,0026 ở 16 và **âm** -0,0060 ở 32 — ngân sách đủ lớn thì independent tự mò ra, còn sequential cuối cùng vượt lên (0,8005) vì tránh lặp tích lũy. Giữ nhiều thất bại hơn giúp flex- (m=1→4: 0,4240→0,4292) và cũng giúp sequential hồi phục một phần (0,3880→0,3981 ở m=8) nhưng không bao giờ bắt kịp independent ở ngân sách 8. Trần cấm-thử-lại hoàn hảo ở budget=4 là 0,3837, cách xa mọi alpha (0,2576 tốt nhất) — khoảng trống lớn nhất không nằm ở hệ số ngoại suy mà ở việc shift chỉ là xấp xỉ thô của "đừng thử lại".

## v0.71.0 — Gốc Dinkelbach trực tuyến cho F1/Jaccard: hệ số bước phải khớp độ cong (mô phỏng arXiv:2612.26310)

Paper (2026-12-16) xét dự đoán tuần tự không sửa lại được, chấm bằng metric toàn cục trên confusion matrix (F1/Jaccard — linear-fractional, không phân rã theo mẫu), và theo dõi trực tuyến tham số gốc Dinkelbach để quyết định, regret ~n^-1/2 sai khác log (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng: dòng (p_t, y_t) với p_t = P(y=1) đã biết, phân phối p là hỗn hợp Beta rời rạc hóa nên mọi đại lượng quần thể tính chính xác. Lý thuyết: F1 tối ưu lambda* là nghiệm của h(lambda) = E[max(0, 2p-lambda)] - lambda*E[p] = 0, ngưỡng tối ưu tau* = lambda*/2 (Jaccard cho cùng quyết định vì J*/(1+J*) = F1*/2). Bản trực tuyến duy trì lambda_t bằng Robbins-Monro trên g_t = max(0, 2p_t-lambda_t) - lambda_t*y_t, O(1) bộ nhớ; đối chứng oracle quần thể, ngưỡng 0,5, plug-in lưu lịch sử giải lại gốc, pilot chỉnh ngưỡng rồi đóng băng.

```python
from algo_playground import beta_mixture_dist, dinkelbach_root, DinkelbachRoot, run_score_stream
rare = beta_mixture_dist([(0.97, 1, 30), (0.03, 4, 2)])
dinkelbach_root(rare)                       # 0.4927 = F1*, ngưỡng tối ưu 0.2463
run_score_stream(DinkelbachRoot(c=4.0), [(rare, 20000)], seed=0)["f1"]  # ~0.499, ngang oracle
```

### Benchmark (tái lập: `python benchmarks/bench_dinkelbach.py`)

- **Ngưỡng 0,5 thua nặng khi dương hiếm hoặc khối lượng dồn gần ngưỡng**: pi=0,051 F1* 0,4927 (tau* 0,246) vs F1@0,5 0,4708; pi=0,015 F1* 0,2957 vs 0,2601; chế độ đỉnh gần ngưỡng pi=0,127 F1* 0,3899 vs F1@0,5 chỉ 0,1705 (thua cả dự đoán tất cả 0,2258). Cân bằng pi=0,284 khoảng cách chỉ 0,7378 vs 0,7295.
- **Trực tuyến O(1) bộ nhớ ngang oracle và plug-in**: dòng hiếm n=20.000, oracle 0,4998, Dinkelbach c=4/c=12 đều 0,4993, plug-in toàn bộ 0,4994, cửa sổ 1000 0,4990, cố định 0,5 là 0,4774. F1 phẳng quanh tối ưu nên chênh lệch quyết định nhỏ — cái giá nằm ở regret tích lũy và độ trễ thích ứng, không ở F1 cuối.
- **Độ cong quyết định hệ số bước**: h'(lambda*) = -(pred* + pi) đúng hệt, ở chế độ hiếm chỉ -0,0811 nên c tối ưu ~12,3: |lambda-lambda*| ở n=20.000 là 0,0210 (c=1), 0,0255 (c=2), 0,0087 (c=20), 0,0132 (c=40). c nhỏ hơn 1/(2|h'|) thì sai số lambda giảm chậm hơn 1/sqrt(t) (số mũ c|h'|); nhưng regret kỳ vọng tích lũy c=1 lại nhỏ nhất (0,63 ở n=20k vs c=12 là 2,25, plug-in 0,85, cố định 0,5 là 438,4 tuyến tính) vì c lớn trả giá quá độ đầu dòng — tối ưu cho lambda cuối và tối ưu cho regret tích lũy là hai c khác nhau.
- **Pilot đóng băng quá khớp**: chỉnh ngưỡng trên m=500 mẫu (~26 dương) rồi đóng băng cho F1 0,4731, thua cả ngưỡng 0,5 (0,4774); m=200 sụp 0,4355, m=5.000 mới 0,4929 vẫn dưới trực tuyến. Ngưỡng nhìn lại trên ít dương là ước lượng tệ nhất trong các cách đã thử.
- **Lệch hiệu chuẩn: dùng y cứu, dùng score thì sụp cùng plug-in**: q=sqrt(p) (thổi phồng) Dinkelbach dùng y đạt 0,4274, bản dùng q như xác suất 0,2212, plug-in 0,2211 (oracle 0,4927); q=p^2 (nén) dùng y 0,4889, dùng q 0,4600, plug-in 0,4503. Số hạng lambda*y_t nhắm đúng tỉ lệ dương thật bất kể score méo thế nào; mọi cách tin score là xác suất đều thừa hưởng nguyên độ méo.
- **Dịch chuyển giữa dòng**: lambda* nhảy 0,493 -> 0,808, F1 nửa sau bước hằng 0,01 đạt 0,8079, cửa sổ 1000 0,8077, plug-in toàn bộ 0,8069, Dinkelbach 1/t 0,8063, pilot đóng băng 0,7833 — quên có kiểm soát thắng nhớ toàn bộ, nhưng khoảng cách nhỏ vì F1 phẳng.
- **Khởi tạo lambda0 gần như không quan trọng** (n=5.000: 0,4971/0,4997/0,5001 cho lambda0 0,05/0,5/0,95 — khởi tạo cao còn hơi thắng vì ngưỡng thấp sớm bắt dương hiếm); chế độ đỉnh gần ngưỡng Dinkelbach 0,3905 sát oracle 0,3908 trong khi 0,5 sụp 0,1750.

Giới hạn: p được giả định đã biết (score hiệu chuẩn) ở chế độ chính; nhãn lộ ngay sau dự đoán (full feedback); phân phối p hỗn hợp Beta đồ chơi, chưa có đặc trưng x hay mô hình học p từ dữ liệu.

## v0.72.0 — Cơ sở trực giao học được cho nén activation: PCA là yên ngựa (mô phỏng arXiv:2612.25732)

Paper (2026-12-16) nén mạnh activation/gradient giữa các pipeline stage trong GRPO băng thông thấp bằng cách học cơ sở trực giao tập trung năng lượng vào tọa độ độ chính xác cao rồi tinh chỉnh để bảo toàn dự đoán token tiếp theo; tác giả báo nén payload 11,46x, nhóm reward giàu thông tin gấp 9 lần cơ sở gốc và MATH-500 avg@8 62,4% so với 21,2% cơ sở gốc, 63,0% không nén (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng: activation dị hướng ẩn ``x = Q_act z`` (phổ suy giảm hình học), đầu dự đoán tuyến tính có độ nhạy ``S = W^T W`` dị hướng theo cơ sở riêng ``Q_head`` (trùng/lệch/độc lập với ``Q_act``), lượng tử hóa Lloyd–Max từng tọa độ dưới hồ sơ bit cố định kiểu phần cứng (22 bit/vector d=16, nén 11,6x so fp16: profile [4,4,4,3,3,2,1,1,0,...]), méo logits giải tích ``sum_i d(b_i)·var_i·sens_i`` đối chiếu KL softmax/top-1 trên mẫu. Cơ sở học bằng gradient descent trên đa tạp trực giao, nhiều khởi tạo; đối chứng identity/random/Hadamard/PCA/head-PCA và phân bổ bit linh hoạt từng cơ sở.

```python
from algo_playground import make_rotation_scene, make_bit_profile, learn_rotation_multistart, rotation_analytic_fixed
sc = make_rotation_scene()                 # Q_head độc lập Q_act
prof = make_bit_profile(16, 22)            # [4,4,4,3,3,2,1,1,0,...], nén 11,6x
q, inits = learn_rotation_multistart(sc, 22)
rotation_analytic_fixed(q, sc, prof)                # 0,2297 so identity 4,2713, PCA 0,5599
```

### Benchmark (tái lập: `python benchmarks/bench_learned_rotation.py`)

- **Hồ sơ cố định, đầu độc lập**: méo logits giải tích identity 4,2713, random 3,5292, Hadamard 4,4927, PCA 0,5599, head-PCA 0,3148, learned 0,2297 (thắng identity 18,6 lần, PCA 2,4 lần); KL softmax 0,1425 -> 0,0085, trùng argmax 0,588 -> 0,887. Nhưng MSE activation của learned là 6,545 so PCA 0,863 — cơ sở tối ưu logits hy sinh MSE gần 8 lần, và learned_mse quay về đúng PCA (méo logits 0,5599): hai mục tiêu là hai bài toán khác nhau, báo cáo MSE activation sẽ xếp hạng ngược.
- **PCA là điểm dừng yên ngựa khi hai cơ sở trùng nhau**: align=same, học từ PCA đứng yên tuyệt đối (gradient bằng 0, 0,7772) trong khi học từ identity trộn hướng tập trung tích var·sens vào ít tọa độ nhiều bit và đạt 0,6397; partial learned 0,6228 (PCA 0,7549), indep 0,2297. Khởi tạo tại nghiệm của bài toán MSE là khởi tạo tệ cho bài toán logits — cần đa khởi tạo/nhiễu. Ngoại lệ same+sens_reverse (độ nhạy dồn về đuôi activation): PCA đã tối ưu 0,0338, learned không cải thiện được, identity sụp 4,8041.
- **Phân bổ bit linh hoạt thu hẹp lợi thế rotation**: cho từng cơ sở tự phân bổ 22 bit tối ưu thì identity 4,2713 -> 2,8012, PCA 0,5599 -> 0,4926, learned giữ nguyên 0,2297 (hồ sơ của nó đã tối ưu cho chính nó). Tỉ lệ identity/learned co từ 18,6 xuống 12,2 lần — một phần "lợi ích rotation" thực ra là lợi ích của việc được chọn tọa độ nào đáng bit, và hồ sơ phần cứng cố định là nơi rotation kiếm tiền thật.
- **Ngân sách**: learned thắng mọi cơ sở ở mọi mức nén (16 bit/16x: 0,4403 so PCA 0,9419; 64 bit/4x: 0,0170 so PCA 0,0312, identity 0,3686) nhưng khoảng cách tương đối với head-PCA co lại khi bit dồi dào.
- **Dị hướng quyết định**: activation gần đẳng hướng (decay 0,85) nhưng đầu dị hướng mạnh (sens_decay 0,3) learned 0,124 thắng PCA 2,194 tới 17,7 lần — năng lượng không tập trung được thì tập trung độ nhạy. Ngược lại decay 0,4/sens 0,5 học từ head kẹt local optimum 0,200 thua PCA 0,151: đa khởi tạo không phải trang trí.
- **Hiệu chuẩn rẻ, lệch phân phối đắt dần**: học trên Sigma ước lượng từ n=50 mẫu đã đạt 0,2343 so 0,2297 của Sigma thật (n=5.000 vẫn 0,2353, local optimum chi phối sai số ước lượng); xoay cơ sở activation thật đi 0,15/0,3/0,6 rad đẩy learned 0,2297 -> 0,2507/0,3207/0,5149, ở 0,6 gần chạm PCA của phân phối mới 0,5335 — cơ sở học được là tài sản của phân phối đã hiệu chuẩn.
- **Pipeline**: lượng tử hóa lặp cùng một cơ sở là idempotent tuyệt đối (MSE 6,5219 ở 1, 2, 4, 8 stage — điểm đã nằm trên lưới lượng tử), luân phiên cơ sở identity mỗi stage tích lũy 6,5219 -> 10,9142 (2 stage) -> 12,7724 (8 stage). Cú sốc outlier 5% (biên độ 8 sigma) đẩy KL learned 0,0085 -> 0,0457, PCA 0,0195 -> 0,0951: thứ hạng giữ nguyên nhưng khoảng cách tuyệt đối phình.

Giới hạn: đầu dự đoán tuyến tính, activation Gaussian (trừ phần spike), méo giải tích giả định lỗi lượng tử không tương quan (mẫu kiểm chứng lệch dưới ~25%), chưa mô phỏng gradient/GRPO thật hay chi phí truyền cơ sở Q giữa các stage.

## v0.73.0 — Coupled weight decay trong Adam làm quên catastrophic (mô phỏng arXiv:2612.24452)

Paper (nộp 2026-12-15) chỉ ra weight decay cộng vào gradient trước chuẩn hóa Adam (coupled, kiểu L2 trong loss) khiến tham số gradient-im lặng — hàng output task cũ — bị kéo về 0 với tốc độ do learning rate quyết định chứ không phải lambda; tác giả báo Split CIFAR-100 coupled thấp hơn AdamW 4,2 điểm (replay)/15,9 điểm (LwF), ViT đóng băng accuracy 95,4% -> 17,0% khôi phục khi hồi hàng output, half-life đo/dự đoán median 1,00 (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng tách cơ chế: tham số vô hướng im lặng (trạng thái tươi/mang theo, quét lambda/lr/w0/beta/eps/nhiễu gradient), cân bằng toàn phương, và đầu phân loại tuyến tính 10 lớp học 5 lớp cũ rồi 5 lớp mới (softmax mask/không mask, replay, reset/giữ trạng thái, đóng băng grad=None). Giai đoạn 1 dùng AdamW chung cho mọi nhánh để điểm xuất phát giống hệt; khác biệt duy nhất là cách decay ở giai đoạn 2.

```python
from algo_playground.coupled_decay import simulate_silent, half_life, continual_experiment, make_scene
half_life(simulate_silent(1.0, 2000, weight_decay=0.0001))  # 584
half_life(simulate_silent(1.0, 2000, weight_decay=10.0))    # 584 — lambda không quan trọng
r = continual_experiment(make_scene(), mode="coupled")     # old_acc 0,000, new_acc 1,000
```

### Benchmark (tái lập: `python benchmarks/bench_coupled_decay.py`, ~9 giây)

- **Bất biến theo lambda ở trạng thái tươi**: lr=1e-3, w0=1, lambda quét 1e-4 -> 10 (5 bậc độ lớn) quỹ đạo coupled trùng nhau tới 4 chữ số thập phân, half-life đúng 584 bước mọi lambda; AdamW half-life 6.931.472 -> 69 bước tỉ lệ nghịch lambda, tại lambda=0,01 là 69.315 bước (gấp 119 lần coupled). Giảm lambda để "decay nhẹ hơn" là vô ích với coupled — núm vặn thật là lr: half-life tỉ lệ |w0|/lr (w0 0,1 -> 5: 55 -> 2.834 bước; half*lr ~0,55-0,58), trong khi AdamW half-life không phụ thuộc w0.
- **Beta2 hãm đuôi**: beta2=0,9 bước giữ đúng lr*sign, half 501, w1000=0,0033 (tuyến tính tới 0); beta2=0,999 half 584 nhưng w1000 còn 0,2577 — v nhớ gradient quá khứ lớn hơn nên bước nhỏ dần, đuôi dài. Xóa nửa đầu nhanh, xóa sạch thì chậm.
- **Khiên và khuếch đại trạng thái — nơi lambda thật sự quan trọng**: v mang theo thang gradient G so với lambda*w=0,01: G=0,3 half-life 4.888 bước, G=0,1 là 3.022, G=0,01 là 653, G=0 (v lịch sử nhỏ hơn (lambda*w)^2) half chỉ 83 bước, bước đầu vượt lr. Cùng G=0,1 quét lambda: lambda*w/G = 0,01 -> w1000=0,9871 (khiên chặn), =1 -> 0,3258, =5 -> 0,0409. Lambda là ngưỡng phá khiên, không phải tốc độ suy giảm.
- **Eps và nhiễu**: bất biến theo lambda chỉ vỡ khi lambda*|w| ~ eps (w0=0,01, lambda*w=1e-4, eps=1e-3: w100=0,003652 so 0,000029 ở eps=1e-8). Nhiễu gradient lại bảo vệ: sigma=0,01 (=lambda*w) w200=0,8645 so 0,8085 không nhiễu, sigma=0,1 là 0,9781; dự đoán trôi lr*lambda*w/sqrt(sigma^2+(lambda*w)^2) khớp Monte Carlo trong 0,01.
- **Cân bằng toàn phương**: a=1, w*=1, lambda=0,1 coupled hội tụ đúng điểm co 0,9091 (gradient tổng bằng 0, đứng yên tuyệt đối), AdamW dừng 0,9794 dao động biên độ 0,0014 quanh đó — bước chuẩn hóa không triệt tiêu tại cực tiểu nên AdamW không có điểm cố định co tương tự.
- **Continual learning**: học lớp cũ old_acc=1,000 (chuẩn hàng cũ 6,975), học lớp mới 1.000 bước lr=0,003 mask softmax: coupled lambda=0,01 old_acc sụp 0,000 (chuẩn hàng 0,299), decoupled giữ 1,000 (6,773), none 1,000. Lambda=0,001 coupled còn giữ 1,000 (khiên v chặn, chuẩn 3,902), lambda=0,1 chuẩn còn 0,038 và old-only cũng vỡ 0,902. Không mask softmax old_acc=0,316 (gradient softmax nạp v tạo khiên một phần, chuẩn 1,166). Replay 5% cứu old_acc 0,704, 20% về 1,000. Reset trạng thái optimizer khi chuyển task quên *chậm* hơn giữ state (old_acc 0,162 so 0,000, chuẩn 0,940 so 0,299) vì cuối giai đoạn 1 gradient đã nhỏ, v mang theo khuếch đại bước coupled vượt lr.
- **Hướng sống lâu hơn độ lớn**: coupled 600 bước old_acc 0,540 nhưng old-only (chỉ so trong lớp cũ) vẫn 1,000, tới 1.000 bước old 0,000/old-only 1,000 — hàng cũ không mất hướng, chỉ mất chuẩn so với hàng mới. Học lại lớp cũ sau quên tới old>=0,95 chỉ cần ~100 bước (old 0,994, new giữ 1,000): quên do decay là quên rẻ để sửa nếu còn dữ liệu, đắt nếu không.

Giới hạn: đầu phân loại tuyến tính trên prototype tổng hợp, một mẫu/bước, chưa mô phỏng backbone dùng chung (gradient task mới chạm đặc trưng cũ), weight decay theo nhóm tham số, hay lịch lr thật của paper gốc.

## Chạy test

```bash
python -m unittest discover -s tests -v   # 1.144 test unittest + 22 test pytest-style ở tests/test_focused_masking.py (chạy thêm bằng pytest) = 1.166 test: 1.100 ca tìm chuỗi + 300 trace cache đối chiếu oracle, Belady là trần trên 200 trace, sketch/W-TinyLFU, cấu trúc xác suất đối chiếu set/Counter thật, đường ngắn nhất đối chiếu Bellman–Ford/Dijkstra trên 750 đồ thị ngẫu nhiên, sắp xếp đối chiếu sorted() trên 9 phân phối + 300 mảng ngẫu nhiên, MST đối chiếu oracle brute-force trên 300 đồ thị ngẫu nhiên, LIRS kiểm bất biến stack/Q sau mọi truy cập ở 7 dung lượng × 3 tỉ lệ LIR, ordered map (skip list/treap) đối chiếu oracle dict+sorted trên 3.000 thao tác ngẫu nhiên mỗi cấu trúc, truy vấn đoạn (Fenwick/segment tree/sparse table/sqrt decomposition) đối chiếu oracle list trên hàng nghìn thao tác ngẫu nhiên, kết nối động offline (DSU rollback + parity) đối chiếu oracle BFS/tô màu trên 60 dòng sự kiện ngẫu nhiên, cây đoạn bền vững + chairman tree đối chiếu oracle list-copy/sorted(slice) với phiên bản rẽ nhánh, Link-Cut Tree đối chiếu oracle adjacency+BFS trên 30 rừng × 400 thao tác trộn + LCA gốc cố định, B-tree đối chiếu oracle dict+sorted (chèn/xóa trộn, bulk-load mọi kích thước nhỏ ở 5 bậc) kèm validate() bất biến, Euler Tour Tree đối chiếu oracle adjacency+BFS trên 30 rừng × 400 thao tác trộn kèm validate() tour kín, LIRS chặn stack kiểm bất biến metadata O(capacity) sau mọi truy cập ở 7 dung lượng × 5 giới hạn + ca scan/đổi pha, B-tree Fenwick trong node kiểm validate() sau từng thao tác ở t=2..256 + rank/select toàn bộ vị trí ở t=64/256, RootedLinkCutTree virtual children đối chiếu oracle rừng có gốc trên 30 rừng × 400 thao tác + churn min/max trên star hub, suffix automaton/suffix array đối chiếu brute-force mọi chuỗi con trên 300 text bảng chữ cái nhỏ + LCS 200 cặp, BWT/FM-index đối chiếu brute-force trên 300 text × occ/sa step ngẫu nhiên + roundtrip BWT 200 text + bảng chữ cái >255 ký tự, r-index đối chiếu brute-force trên 300 text + mọi chuỗi con của text lặp + kiểm kích thước theo r chứ không theo n, Fibonacci heap đối chiếu oracle dict trên 30 × 400 thao tác trộn (push/decrease/pop/delete/meld) + validate() bất biến bậc log_phi và cây con ≥ F_{d+2} sau từng thao tác + Dijkstra decrease-key đối chiếu Bellman–Ford, pairing heap (two-pass/multipass) đối chiếu oracle dict trên 2 × 30 × 400 thao tác trộn + hình dạng sao/chuỗi khi chèn sắp xếp + Dijkstra đối chiếu Fibonacci heap, echo đa agent kiểm bất biến khử trùng khi nhân bản báo cáo + paraphrase/va chạm fingerprint + mô phỏng hidden-profile naive sụp/dedup thắng theo số agent, CSD roundtrip/không kề nhau/tối thiểu digit đối chiếu brute-force mọi biểu diễn signed-digit + λ=0 bằng int8, đơn điệu digit–MSE theo λ, độ nhạy cột bảo vệ cột quan trọng, giải mã suy đoán kiểm phân phối đầu ra bằng liệt kê giải tích (= đúng p với mọi q) + token/vòng khớp lý thuyết alpha + greedy chính xác bằng oracle rollout + FLy rollback/lệch vĩnh viễn/cổng entropy dựng tay và hướng trade-off theo W, chunk hành động thích ứng kiểm số lần gọi chính xác khi không nhiễu + gió ngang dựng tay (fixed-16 sụp, thích ứng qua) + ngưỡng cực trị thoái hóa đúng fixed/oracle + nhiễu đo tốn lần gọi còn tín hiệu báo thiếu tốn thành công, bộ nhớ phân tầng SpillKV kiểm trần GPU O(1) theo độ dài dòng + awareness hoàn hảo bằng oracle toàn văn + cập nhật lặng lẽ thua slot tóm tắt thành stale + tóm tắt lớn biến miss thành stale, bộ nhớ liên kết Delta-Softmax kiểm ghi đè chính xác trên khóa trực giao + additive triệt tiêu + twin gộp/tách theo τ, sparse attention Canopy kiểm bound chứa mọi điểm thật + chứng nhận epsilon không bao giờ bị vi phạm + needle flat bỏ sót + thứ tự cụm thắng xáo trộn, bộ nhớ nguyên tắc DiME kiểm nguyên tắc đúng/sai dưới đầu độc hệ thống + cổng hỗ trợ/margin + fallback bỏ đói bằng chứng + chuyển giao họ mới/bề mặt át gợi ý/trôi cần decay, exactly-once kiểm từng ô crash đơn (task × cửa sổ) cho checkpoint/ledger redo/skip/idempotent + bất biến exactly-once dưới crash ngẫu nhiên + checkpoint theo lô nới cửa sổ trùng + đếm ghi bền, suy luận tăng dần kiểm đầu ra khớp oracle chạy-lại từng bit + công thức bước/bộ nhớ checkpoint + edit/rollback/fork phát lại đúng hậu tố (thưa thêm ≤k-1) + sai số cache cũ phân rã khi mô hình co, tồn tại khi mô hình giãn + k* checkpoint tối ưu đối chiếu brute-force + dòng thao tác edit/rollback ngẫu nhiên giữ chính xác, định tuyến MoE kiểm oracle là trần + sức chứa không bao giờ vượt + quality đơn điệu theo capacity factor + expert-choice cân bằng chính xác cùng ngân sách nhưng bỏ đói/trùng lặp + shared expert là sàn quality không đổi tải + bias cân bằng giảm imb không rớt token, lr=0 đóng băng, lr quá lớn dao động, bias cũ thành thiên vị sau dịch chuyển chủ đề, cắt token thị giác/HotSwap kiểm oracle là trần ở cùng ngân sách hot + không trôi không nhiễu static bằng oracle + ước lượng perfect bằng oracle + bẫy cold dựng tay (stale mất đáp án, perfect/refresh/probe cứu) + sàn chi phí kv=1/6 và budget_for_cost không khả thi dưới sàn + gamma đơn điệu theo recall đáp án, heavy-hitter Tally kiểm bảo đảm 1/(M+1) không vi phạm trên mọi decay/slot + ước lượng MG bị chặn sai số total/(M+1) + horizon dạng đóng đối chiếu nghiệm brute-force và thời điểm bị đẩy ra thật không sớm hơn bảo đảm + ghi đè thắng trung bình trên fact cập nhật + decay khớp horizon đánh giá thắng decay lệch, Compute-Commit-Retrieve kiểm hybrid hoàn hảo ở 256 binding trong khi recurrent sụp + KV thô không commit gần đoán mò + hoán đổi recurrent lật 0 đáp án còn hoán đổi KV lật hết + trọng số readout recurrent làm rò đáp án + sửa commit 2 token khôi phục, echo sao chép phá sửa cục bộ, sửa token tên vô ích + dây chuyền sửa cục bộ để hạ nguồn stale + commit mọi token pha loãng margin + commit yếu co margin tuyến tính, mã hóa vị trí vật rắn RigidPE kiểm hợp thành/nghịch đảo SE(3) + mã hóa phân tích bằng oracle theo cặp + bất biến hệ quy chiếu toàn cục chính xác trong khi PE tuyệt đối 3D vỡ và QK-norm phá bất biến + rotation-only mù tịnh tiến/giữ chuẩn + chuẩn phình tuyến tính theo khoảng cách gốc và sai số float32 lớn dần + hệ số tỉ lệ đổi chuẩn lấy độ nhạy tịnh tiến + RoPE 2D aliasing cùng (u,v) khác camera + nhiễu tư thế truyền tuyến tính vào điểm, xếp hạng tiến độ RoboPRM kiểm gradient regression/ranking đối chiếu finite-difference + regression toàn cục mù alignment (trọng số ~0) trong khi local/combined thắng regret và tránh ứng viên trượt + rank_weight=0 combined bằng đúng global + K=1 regret 0 mọi scorer + quality vô ích thì local không còn lợi thế + vòng kín combined tới đích nhanh hơn global và ít trượt hơn, peer Hydra kiểm lease độ trễ 0 không trùng lặp + peer giống hệt K=4 bằng K=1 + bound oracle là trần + kiểm chứng chọn lọc/TTL cứu hang, ma sát capstan kiểm Euler–Eytelwein từng vòng nhân + vùng chết exp(2M) + thứ tự đoạn cùng tổng khác profile + độ sâu trượt từng phần log(tỉ lệ)/2 + hysteresis cùng đầu mút khác profile + creep dạng đóng đối chiếu ngược + xác suất giữ/phân vị mu nghịch đảo nhau, false merge tham chiếu kiểm speaker store là oracle 1,000 + phrase store gộp mọi quan hệ purity 0 + nêu tên không gộp nhưng hỏi tương đối mù + consistency tách khi mâu thuẫn/gộp im lặng khi trùng tình cờ + require_match đổi purity lấy phân mảnh + cập nhật thật trông như mâu thuẫn + recency cần metadata speaker + provenance sửa khớp ground truth còn không nhật ký sửa không được + accuracy sụp theo số speaker và bị pool nhỏ thổi phồng + dạng đóng chuỗi lồng/trùng tình cờ, Hogwild Hartigan k-means kiểm delta dạng đóng đối chiếu brute-force mọi nước chuyển đơn lẻ + ca tay Lloyd kẹt/Hartigan thoát + chứng chỉ tối ưu cục bộ Hartigan (mọi delta đơn lẻ >= 0) + batch=1 bằng đúng Hartigan tuần tự + batch lớn SSE tăng được còn guarded đơn điệu từng batch + NMI hoàn hảo/hoán vị/độc lập, sparse attention CubeSA kiểm k=số key bằng full attention mọi cách chọn + cube cỡ 1/query giống hệt nhau bằng per-query + danh sách dùng chung giống hệt trong cube + kế toán loads/pairs/indexer + needle bị mean pha loãng/max cứu dựng tay + block lấy nguyên block + mass đơn điệu theo k và per-query là trần ở cùng k + cùng loads cube thắng khi query giống nhau + adaptive ngưỡng vô cực bằng cube cố định/ngưỡng âm tách tới per-query + cơ sở PCA trực chuẩn và đủ rank bảo toàn tích vô hướng + indexer low-rank mất mass nhưng k lớn đệm + heterogeneity làm dùng chung sụp, tóm tắt chunk Facet kiểm gradient/Hessian/Jacobian đầu ra đối chiếu finite-difference + bracket tiếp tuyến/độ cong chứa log-mass thật ở mọi khoảng cách và bề rộng co bậc hai + bound lỗi output không bao giờ bị vi phạm + chunk một key chính xác khắp nơi + zero-anchor là tóm tắt đều + hybrid ngân sách đầy đủ bằng exact, ngân sách 0 bằng summary, tol cực trị lái số chunk exact + tóm tắt thắng prune ở cùng ngân sách + setup khấu hao theo block query, khám phá kiểm toán Audited Discovery kiểm BH step-up dựng tay + BH toàn null FDR đúng q + p audit của claim null vẫn đều dưới peeking + claim sai/đúng tự báo cáo khớp dạng đóng + audit giữ FDR khi peek 10 lần trong khi self/BH khám phá sụp + audit gấp đôi phát hiện đúng của BH khám phá nhưng dưới trần gộp toàn dữ liệu + ngưỡng claim/tỉ lệ chia tối ưu ở giữa + winner's curse claim null hồi về 0 trên holdout, pool orchestration MORL kiểm advantage GRPO chuẩn hóa/nhóm chết bằng 0 + advantage thành công đơn độc sqrt(G-1) + xác suất nhóm chết dạng đóng đối chiếu mô phỏng + kỹ năng một orchestration bị chặn đúng cap và orchestration quá khó không học được gì + rollout-matched mọi bộ phân bổ + greedy theo reward kẹt cap đơn giản, ducb hồi sinh orchestration bị bỏ rơi, mục tiêu tín hiệu thắng mục tiêu reward và chia đều + số đếm phai hình học mà trung bình không đổi + pool gap oracle cũng không qua được + DP là trần trên oracle tham lam và mọi bộ phân bổ, lịch tối ưu leo bậc đơn điệu + sự cố drift làm tụt kỹ năng + nhóm lớn ít chết hơn ở cùng rollout + prompt dị thể giảm nhóm chết của uniform, shadow key Penumbra kiểm khoảng điểm chứa điểm thật mọi số bit/seed + bề rộng co đơn điệu theo bit + norm sai số chính xác + norm lưu thiếu phá chứa/chứng nhận nói dối + độ lỏng Cauchy–Schwarz tăng theo dim + bound tile chứa mọi key + chứng nhận không bao giờ vi phạm mọi tau/bit + oracle là sàn, penumbra thắng tile + tau=1 thoái hóa dense + shadow top-k vi phạm tau thật + độ tản cụm giết tile không giết shadow + needle thẳng hàng query được shadow tìm thấy + outlier phá scale chung toàn tensor nhưng chứng nhận vẫn đúng + kế toán lưu trữ bit/key, hợp nhất expert RL kiểm dạng toàn phương drift + phân rã số hạng chéo đúng hệt + expert giống hệt tỉ số đúng K, rời nhau tỉ số 1, rho=0 cộng tính/rho=1 siêu cộng + dạng đóng tỉ số khớp đo + share nhạy khuếch đại sau cộng + retention average khối rời đúng 1-(1-1/K)^2 + TIES cắt/bầu dấu dựng tay + DARE drop=0 bằng average, E[drift] dạng đóng khớp Monte Carlo, thuế phương sai tăng theo drop + revert xóa đúng tọa độ chọn, m=0 bằng sum, drift đơn điệu theo m + độ nhạy thuần gần oracle còn điểm tham cắn kỹ năng, magnitude mù Fisher, ngẫu nhiên vô ích + reversion thắng uniform cùng L2 + Fisher nhiễu làm thoái hóa + revert nửa tập nhạy tăng retention + kỹ năng trên tọa độ nhạy reversion vẫn bảo vệ, prior thích ứng ADAPT-M kiểm KL dạng đóng đối chiếu Monte Carlo log-ratio + họ thích ứng không bao giờ thua fixed mọi tau/phong cách + khoảng cách fixed−mean_only đúng 0,5·L·tau^2 + thông tin phong cách bị chặn ln2/đơn điệu/bão hòa trong khi KL Gaussian vẫn tăng + phân rã KL hạng xấp xỉ không âm + cắm trung bình rơi giữa hai mode (0,000, bán kính lớn hơn ||v|| thì 1,000) + thành công mode chỉ định dạng đóng chi-square không trung tâm khớp Monte Carlo + nhiễu quan sát giết lợi thế thích ứng + prior học ridge tiến về oracle diag, nhiều demo tốt KL nhưng giết cắm-trung-bình, sai số trung bình dọc hướng phong cách + co trung bình tối ưu alpha* + phương sai tối ưu thành công nhỏ hơn tối ưu KL, gán danh tính multicut kiểm mục tiêu dựng tay + exact toàn dương/toàn âm/tam giác frustration + exact là trần mọi heuristic + local search không tệ hơn khởi tạo và là tối ưu cục bộ theo di chuyển đơn lẻ + single linkage bắc cầu qua cạnh cầu còn average/complete/exact không + vách bias tại tổng tín hiệu + song sinh cần kênh hình học + cặp không quan sát bằng 0 + mask lạc đứng riêng + CC sụp trong khi average sống + local từ CC kẹt dưới bias + số Bell, cổng admission DP-Prefix kiểm ngưỡng/xác suất admit dạng đóng đối chiếu Monte Carlo + tỉ lệ dataset kề nhau bị chặn e^epsilon + isolated không hit chéo user còn shared có + k-anonymity admit đúng user distinct thứ k, prefix riêng không bao giờ admit + prefix chưa admit không bao giờ trong cache + epsilon cực trị + admission dính sau eviction + đếm query bị thổi phồng còn distinct/clip đóng góp chặn + hit đơn điệu theo dung lượng + cổng thắng cache nhỏ thua cache lớn + kẻ tấn công shared lợi thế 1, k-anonymity/isolated 0, eviction xóa kênh, admission tại probe không rò, Sybil qua ngưỡng k lợi thế nhảy 1, ReTree ghép nhánh anh em (baseline luôn exact, ghép nối thêm sau bonus không sửa tiền tố, sensitivity=0/cổng khớp ngữ cảnh exact tuyệt đối, token ≤ budget+1 kể cả ghép không giới hạn, cổng xác suất/tần suất hai cực, lịch sử path prior cập nhật đúng số lần ghép, EOS guard không token sau EOS, draft hoàn hảo chain chấp nhận hết, knot LUT AKQ+UWE kiểm chi phí đoạn tổng tiền tố đối chiếu brute-force + DP là trần từng mục tiêu và khớp vét cạn lưới nhỏ + ba mục tiêu xung đột + greedy lồng nhau đơn điệu + density alpha=0 bằng uniform, alpha=1/5 thắng uniform/greedy ở k nhỏ + độ cong đỉnh tại bump + knot đúng điểm gãy + UWE thắng ở nhà thua khi lệch phân phối, sàn beta nhỏ mua bảo hiểm rẻ + knot thích ứng trả byte chỉ số + phân bổ hai trục tôn ngân sách ô và thắng chia đều, light-cone Monte Carlo kiểm nón chỉ chạm bóng bán kính l từng lớp + merge overwrite chính xác tuyệt đối khi khoảng cách >2L và sai ngay tại =2L mọi L + delta-merge cứu mạng tuyến tính không cứu phi tuyến + số hạng chéo readout đúng kappa·d1·d2 + chấp nhận tuần tự phân phối dừng bằng Boltzmann liệt kê còn độc lập lệch theo kappa + joint batch không ergodic + ba cách chạy cùng quỹ đạo + kế toán work/depth và trần batch n/(2L+1) + nới spacing tích lũy lỗi cache, refresh chỉ sửa một phần, spline Kalman kiểm chuyển trạng thái Taylor semigroup + hiệp phương sai Wiener Chapman–Kolmogorov + Kalman bằng oracle Fraction trên thiết kế đều/dồn cụm/k=1/quan sát thiếu/trọng số + phương trình chuẩn mất nghiệm và Cholesky gãy trên thiết kế dồn cụm, cân bằng đường chéo không cứu + trần kappa khuếch tán của dạng covariance + giới hạn sigma2 lớn nội suy/sigma2 nhỏ về đa thức null-space, masking tập trung FoDi kiểm ngân sách bảo toàn + cap mọi chính sách + gamma=0 bằng đều, eps hai cực + oracle là trần mọi chính sách và KKT lợi ích biên nội bộ bằng nhau, oracle khớp vét cạn lưới nhỏ + lợi ích lõm theo ngân sách + quần thể đồng nhất mọi chính sách trùng nhau + gamma nội tại thắng top-k ngân sách chật + clip-lose mất ngân sách + nhiễu sigma=0 chính xác, lệch q hai cực qua uniform + sàn eps chỉ trả khi prior tệ hơn đều + prior chỉ-loại chỉ thua khi ngân sách chật + lợi ích theo nhóm cộng đúng tổng + epoch tĩnh bão hòa uniform bắt kịp, adaptive thắng muộn và oracle tích lũy là trần + bất biến hoán vị, cập nhật residual trực giao OLT kiểm Pythagoras từng vòng + delta song song bị xóa sạch kể cả rescale + retained đúng sin^2(theta) + novelty khôi phục đúng từng thành phần mọi beta trong khi standard lệch hệ số về thành phần sớm, rescaled phóng đều sqrt(1+beta^2) + target reaching standard hội tụ hình học chính xác còn orthogonal sàn lỗi độ lớn/hướng hội tụ/thuần tỉ lệ không tiến bộ, rescaled phân kỳ khi đích nhỏ hơn + quadratic descent dạng đóng standard, orthogonal sàn ở eta thận trọng nhưng thắng ở eta hung hăng kappa lớn + lớp ngẫu nhiên orthogonal đa dạng hướng hơn/chuẩn tăng chậm hơn và căn chỉnh cos(delta,h) tự tăng theo vòng, chèn cạnh thoát nhóm kiểm lợi ích biên dạng đóng đối chiếu tính lại + biên giảm dần từng nguồn + đích không quan trọng + greedy có hướng bằng oracle vét cạn mọi ngân sách, vô hướng phản ví dụ greedy thua oracle + bậc thấp bằng greedy khi chưa có cạnh chéo + hitting time đường thẳng/hình học dạng đóng, vùng chết vô hạn lan thượng nguồn, cạnh tối ưu một bước để thượng nguồn vô hạn còn cầu hub cứu tất cả + PPR alpha=1 khối lượng 0, alpha nhỏ khối lượng tăng, không cạnh chéo khối lượng 0, greedy PPR gần oracle, conformal leakage kiểm hạng quantile/coverage kỳ vọng hữu hạn mẫu chính xác + sàn bão hòa ((1-alpha)-f)/(1-f) + mô hình thang dạng đóng hai chế độ đối chiếu nghiệm số CDF hỗn hợp và mô phỏng + bất biến co score hai phía + lộ không ghi nhớ vô hại, giỏi lên thật giữ coverage, lộ một nửa chạm sàn + lọc oracle/membership quá tay phình coverage + sửa ngưỡng đúng/sai m và không nhạy m khi bão hòa + bổ sung tươi đơn điệu nhưng chậm + n_cal lớn không sửa thiên lệch + Mondrian biên che lớp lộ, vách trễ/Smith predictor kiểm DARE phần dư + chi phí oracle bằng x0'Px0 + d=0 mọi mode bằng nhau, Smith neo lại bằng oracle mọi d, naive vách tại d=4, giảm gain cứu tới d=6 rồi cửa sổ đóng, gain tối ưu co đơn điệu, lệch mô hình sống, Smith vòng hở sụp dưới lệch/nhiễu quá trình, innovation thắng nhiễu thuần, mượt cắt chi phí/độ giật nhưng lambda lớn sụp, EMA hình U và hại dưới nhiễu quá trình, jitter ±1 sống ±2 sụp, k_max dạng đóng đối chiếu Durand–Kerner + tiệm cận pi/(2d+1) + cửa sổ cây không ổn định đóng hẳn, ước lượng tài nguyên lượng tử kiểm DP estimate bằng oracle vét cạn mọi tổ hợp rule trên registry ngẫu nhiên + analyze tái tạo đúng đếm estimate + chuỗi chia sẻ phình 2^21 node so 21 op DP + ép đường phân rã chênh lệch chính xác + frontier Pareto bằng oracle liệt kê theo vị trí gọi và trội lựa chọn toàn cục + điểm non-convex không trọng số nào chạm tới nhưng duy nhất khả thi dưới trần cứng + ngân sách ancilla bậc thang đơn điệu/bằng oracle vét cạn có ancilla/không khả thi báo lỗi + ancilla song song cộng dồn so tuần tự lấy max + chương trình tất định estimate bằng track, rẽ nhánh estimate là kỳ vọng track, RUS dạng đóng đuôi/phân vị đối chiếu Monte Carlo + peephole hủy/gộp dây chuyền T·T→S·S→Z và cổng chen giữa chặn hủy + ngân sách lỗi rotation thiếu ~3n·log2(n), tổng hình chữ nhật 2D kiểm mọi cấu trúc đối chiếu brute-force trên dãy op ngẫu nhiên + tọa độ âm/khổng lồ + biên đóng/ô đơn/hình ngược bị từ chối + prefix query đúng 4 ô/update góc phần tư + Fenwick log² + sqrt block cực trị và block giữa thắng hai cực + quadtree query toàn miền thăm 1 node/cụm ít node hơn đều/miền 10^9 node O(depth) + nén tọa độ bộ nhớ P log P và từ chối điểm chưa khai báo + CDQ khớp brute/online kể cả query trước mọi add, ngoại suy logits thất bại FLEx kiểm alpha=0/1 thoái hóa đúng independent/sequential + neo họ bão hòa ở cap + solve@1 bằng xác suất lần đầu mọi alpha + đơn điệu ngân sách + tránh-lặp thuần sequential/khuếch đại thắng, neo-họ thuần ngoại suy ngược thắng + chế độ mặc định đúng thứ hạng paper (independent > sequential, alpha âm thắng cả hai dù ít đa dạng hơn) + dấu tối ưu lật theo tỉ lệ avoid/anchor + cấm-thử-lại là trần budget nhỏ + nhiệt độ vô cực bằng dạng đóng đều + đối chứng khớp đa dạng bằng nhiệt độ không khớp solve + họ bẫy một thành viên sequential thắng + giữ 0 thất bại bằng independent, giữ hết khớp DP chính xác, cơ sở trực giao học được kiểm trực chuẩn mọi cơ sở + phổ scene/W^T W=S chính xác + méo Lloyd–Max khớp giá trị đã biết và tâm 1 bit bằng sqrt(2/pi) + phân bổ bit tham lam bằng brute-force trên lưới nhỏ + hồ sơ bit/tỉ lệ nén + tập trung năng lượng PCA là max + đẳng hướng mọi cơ sở bằng nhau + hoán vị độ quan trọng giảm dần + bit cao gần lossless + sens_reverse cấp bit cho đuôi + learned trực chuẩn/thắng identity 5 lần/KL và top-1 + giải tích khớp MSE logits mẫu + hy sinh MSE + phân bổ linh hoạt thu hẹp khoảng cách + lịch sử học đơn điệu + PCA yên ngựa khi align=same + PCA tối ưu cho mục tiêu MSE + lệch phân phối hại đơn điệu + Sigma thực nghiệm hội tụ + pipeline cùng cơ sở idempotent tuyệt đối, coupled weight decay kiểm bước đầu dạng đóng + bất biến lambda 5 bậc độ lớn + AdamW dạng đóng/half-life nghịch lambda + half-life tỉ lệ w0/lr + beta2 hãm đuôi + khiên/khuếch đại v lịch sử + vùng eps vỡ bất biến + trôi nhiễu khớp xấp xỉ moment + cân bằng toàn phương coupled chính xác/AdamW dao động + continual coupled quên/AdamW nhớ, hướng sống lâu hơn chuẩn, ngưỡng lambda phá khiên, không mask bảo vệ một phần, replay cứu, giữ state quên nhanh hơn reset, hàng đóng băng grad=None không đổi)
``

## Lộ trình

- [x] Sắp xếp: introsort (Bentley–McIlroy), radix sort, timsort thu nhỏ — benchmark 8 phân phối — v0.6.0
- [x] Đồ thị: Dijkstra/A*/hai chiều/0-1 BFS/Bellman–Ford kèm số đỉnh mở — v0.5.0; Fibonacci heap — v0.24.0
- [x] Cache phân tầng (FIFO/LRU/LFU/CLOCK/SIEVE/Belady) mô phỏng nạp weight SSD→RAM→VRAM — v0.2.0
- [x] Admission policy chống loop (W-TinyLFU + Count-Min Sketch) — v0.3.0, loop 0% → 79,25%
- [x] Tự chỉnh tỉ lệ window (hill-climbing như Caffeine) — v0.7.0, burst 38,94% → 65,81%, đổi pha thắng mọi tỉ lệ cố định
- [x] ARC (ghost list B1/B2, tự chỉnh p) đối đầu W-TinyLFU — v0.8.0, ARC mù loop 0% vs 79,25%
- [x] LIRS (IRR + stack ghost, tỉ lệ LIR/HIR cố định) đối đầu ARC/W-TinyLFU — v0.10.0, chữa mù loop 0% → 78,62% nhưng thua burst/Zipf và stack phình 20k mục ở scan
- [x] Cây khung nhỏ nhất Kruskal/Prim/Borůvka + Union-Find — v0.9.0, Kruskal thắng mọi mật độ ở Python nhờ sắp xếp C + dừng sớm
- [x] Ordered map skip list (span) + treap (split/merge, rank/select) đối đầu bisect list — v0.11.0, bisect list thắng ở n=30k nhờ memmove C
- [x] Truy vấn đoạn Fenwick/segment tree lazy/sparse table/sqrt decomposition đối đầu slice C — v0.12.0, slice thắng đoạn ngắn, sqrt thắng segment tree ở CPython
- [x] Cấu trúc xác suất: Bloom filter, HyperLogLog, Count Sketch kèm sai số đo thật — v0.4.0 (Count–Min Sketch ở v0.3.0)
- [x] Kết nối động offline DSU rollback + parity + segment tree trên trục thời gian — v0.13.0, thắng dựng-lại-mỗi-truy-vấn 5,4–61,2× tùy tuổi thọ cạnh
- [x] Cây đoạn bền vững (phiên bản rẽ nhánh, merge/diff cắt tỉa subtree chung) + chairman tree kth trong đoạn con — v0.14.0, diff lệch 1 sửa 0,01 ms vs quét 5,81 ms, kth nhanh ~250× sorted(slice) nhưng build đắt
- [x] B-tree ordered map (tách node chủ động, mượn/gộp khi xóa, bulk-load O(n), rank/select bằng count cây con) — v0.16.0, t=256 cao 2 chạm 2,00 node/lookup ở n=200k, bulk-load nhanh 7× và nửa số node so chèn dần, nhưng rank thua treap vì quét count tuyến tính trong Python
- [x] Euler Tour Tree rừng động (link/cut/reroot, aggregate thành phần qua implicit treap) — v0.17.0, rewire thắng BFS 7,1×, truy vấn tổng phẳng theo n, nhưng link ~48 µs và không có truy vấn đường/LCA
- [x] LIRS chặn stack (metadata O(capacity), LIR mồ côi) — v0.18.0, chặn 4x capacity giữ nguyên hit-rate 6/7 trace, metadata scan 20.266 → 574; chặn 1x sụp đổi pha 68,18% → 30,98%
- [x] B-tree rank/select bằng Fenwick trong node — v0.19.0, rank t=64 105,5 → 36,7 ms thắng treap 63,1, select t=256 598,5 → 33,6 ms; giá phía ghi +17–54% churn tùy t
- [x] Link-Cut Tree rừng động online (link/cut/reroot/path aggregate/LCA, preferred path + splay) — v0.15.0, rewire cây khung thắng BFS 7,2×, truy vấn phẳng theo n, nhưng thua leo parent ~94× trên cây tĩnh cân bằng và thua BFS 1,4× ở rừng thưa
- [x] Aggregate cây con LCT bằng virtual children (rừng gốc cố định, bỏ evert, min/max heap xóa lười) — v0.20.0, giao nhau với DFS ở cây con ~100–250 đỉnh, rewire thắng ~223×, nhưng cây tĩnh Fenwick/Euler thắng ~34×
- [x] Suffix automaton + suffix array/LCP (đếm occurrence chồng lấn, chuỗi con phân biệt, lặp/chung dài nhất, kth substring) — v0.21.0, SAM dựng nhanh hơn SA 2–13× và sụp xuống n+1 state trên text lặp, truy vấn thắng `in` C sau ~1.500–5.000 pattern

- [x] BWT + FM-index (backward search, Occ checkpoint, SA lấy mẫu, không giữ text) — v0.22.0, index 124–168 KiB vs SA+LCP+text 830 KiB ở n=50k, BWT Fibonacci word 12 run vs DNA ngẫu nhiên 37.346 run, nhưng đếm occurrence thua SAM 5–10×
- [x] r-index (RLBWT, mẫu SA ở biên run, toehold backward search, liệt kê bằng hàm phi) — v0.23.0, index O(r) không tham số: Fibonacci 1,7 KiB nhỏ hơn FM 75× và locate nhanh 7–30×, nhưng văn bản/DNA (r/n 42–75%) to hơn FM 4,5–10×, hòa vốn quanh r/n ≈ 7% trong Python

- [x] Fibonacci heap (root list lười, consolidate khi extract-min, cắt dây chuyền marked) đối đầu heapq/indexed binary — v0.24.0, thua push/pop ~12× và Dijkstra cả thưa lẫn dày, chỉ thắng khi decrease-key ngập lụt (≥~20 lần/node) và phần lớn nhờ decrease trên gốc chưa consolidate (cuts=0)
- [x] Pairing heap two-pass/multipass (một phép link, không bậc/marked) đối đầu Fibonacci/heapq/indexed binary — v0.25.0, thắng Fibonacci 1,3–2,7× ở mọi kịch bản kể cả decrease ngập lụt (chỉ 2,3% decrease phải cắt), vượt heapq từ ~5 decrease/node, nhưng heapq vẫn thắng push/pop ~7× và Dijkstra cả thưa lẫn dày

- [x] Echo bằng chứng đa agent (fingerprint khử trùng vs naive/sqrt/cap, hidden-profile) — v0.26.0, naive 34,8% → 1,9% khi tăng 1 → 25 agent còn dedup → 99,9%; paraphrase qua mặt fingerprint, chỉ origin bắt được
- [x] Lượng tử hóa ngân sách digit CSD (mô phỏng arXiv:2612.20748, phạt λ·digit + độ nhạy cột) — v0.27.0, λ=3 giảm 26,1% digit int8 (relMSE 0,017% → 0,140%), biết độ nhạy cột dominate phạt đều
- [x] Giải mã suy đoán chính xác vs nới lỏng FLy (rollback cửa sổ W, cổng entropy) — v0.28.0, gamma tối ưu co theo alpha và đoán dài draft tệ chậm hơn tự hồi quy; FLy W=4 +34% token/vòng ở 6,56% token lệch argmax
- [x] Độ dài chunk hành động thích ứng (mô phỏng WM-Horizon, tín hiệu lệch dừng chunk sớm) — v0.29.0, storm adaptive t=0,15 đạt 99,8% ở 6,96 lần gọi vs fixed-16 sụp 77,2%; nhiễu đo fail-safe, tín hiệu báo thiếu mới nguy hiểm

- [x] Bộ nhớ ngữ cảnh phân tầng L0/L1/L2/L3 (mô phỏng SpillKV, awareness fetch L3) — v0.30.0, GPU chặn 3.584 token khi dòng dài 16× nhưng fetch/truy vấn 0,16 → 0,85; awareness 0,9 kéo recall cũ/hiếm lên ~90%, tóm tắt lớn hơn biến miss thành stale

- [x] Bộ nhớ liên kết kích thước cố định (mô phỏng Delta-Softmax, additive/decay/delta/delta_sharp + slot đối chứng) — v0.31.0, additive không ghi đè được (55,7%) nhưng giữ persistent tốt nhất (92,6%), delta đảo hồ sơ, lũ filler phá delta dưới additive
- [x] Sparse attention có chứng nhận bound (mô phỏng Canopy, cây chunk ball+hộp, budget vs certified epsilon) — v0.32.0, chunk thuần thì flat chấm tâm ngang canopy, chứng nhận bỏ ≤3% phải xét 85,1% key, xáo trộn key heuristic sụp im lặng còn certified thoái hóa thành dense
- [x] Bộ nhớ nguyên tắc tự chưng cất (mô phỏng DiME, log thô kNN vs bảng nguyên tắc có cổng/decay) — v0.33.0, chuyển giao họ mới 0,810 với 20 mục vs log thô 2.400 mục + 2,74M khoảng cách; đầu độc 45% nguyên tắc sai lan dưới cả log thô, trôi nguyên tắc bắt buộc decay, cổng xung đột decay/fallback
- [x] Exactly-once side effect (naive/checkpoint theo lô/sổ intent + khóa idempotency, tiêm crash 3 cửa sổ) — v0.34.0, ledger+redo trùng hệt checkpoint ở gấp đôi ghi bền, skip đổi trùng lấy mất, exactly-once chỉ khi sink tự khử trùng; checkpoint lô 50 giảm ghi 200 → 4 nhưng trùng 3,6 → 761
- [x] Suy luận tăng dần có quản lý trạng thái (mô phỏng InferGen, full chạy lại vs tăng dần vs checkpoint thưa cho edit/rollback/fork) — v0.35.0, append rẻ (n+1)/2 lần nhưng sửa đầu chuỗi tốn bằng chạy lại toàn bộ, replay/nhánh ≈ k/2 đổi bộ nhớ n/k, k* thường <1 nên checkpoint dày là tối ưu; quên vô hiệu hóa: mô hình co sai số phân rã tới 0,0, mô hình giãn sai ~5 vĩnh viễn
- [x] Định tuyến MoE (token-choice sức chứa vs expert-choice vs bias cân bằng aux-loss-free, shared expert) — v0.36.0, expert-choice cân bằng chính xác nhưng bỏ đói 13,3% token dưới Zipf (q=0,822), bias cân bằng imb ~1,11 không rớt token ở q=0,928, k=1 sức chứa chặt xếp hạng đảo ngược, bias cũ thành thiên vị khi phân phối dịch chuyển và lr quá lớn dao động
- [x] Cache expert MoE ngoài bộ nhớ nhanh (LRU/FIFO/LFU/aging/ghim tĩnh/Belady + prefetch oracle/Markov/phổ biến, buffer riêng vs vào cache, batch hợp expert) — v0.37.0, xếp hạng chính sách đảo theo trace (Zipf LFU thắng, locality LRU thắng), ghim profile sụp 0,701 → 0,396 khi xoay hạng, từ chối nạp vượt trần Belady trên loop, prefetch không giảm loads chỉ dời stall và cần buffer ≥ budget×lookahead, prefetch vào cache chính tự đầu độc, batch trung gian thrash tệ hơn không batch

- [x] Cắt token thị giác vs token cold kích hoạt lại (mô phỏng HotSwap-VLM, ước lượng stale/group/blend, probe/refresh chống bẫy cold, sàn chi phí đường KV) — v0.38.0, không trôi hotswap ngang static ở chi phí gấp 2,4 lần, trôi mạnh static 0,260 vs hotswap/group 0,532 (oracle 0,623) ở 5% hot; recall token đáp án static 0,000, stale vẫn bẫy cold ở 1% hot, blend γ=0,8 cứu 0,428; cùng tổng chi phí hòa vốn kv≈0,02–0,05, kv=1/6 sàn 21,9% và thua static
- [x] Heavy-hitter streaming attention (mô phỏng Tally, weighted Misra–Gries + forward decay + refresh, bảo đảm 1/(M+1), horizon dạng đóng) — v0.39.0, bảo đảm 0 vi phạm và gần chặt (bị đẩy thật 1,00–1,02× horizon), đổi pha top_salience sụp 0,411→0,271 còn tally 0,580→0,530 (64 slot), decay tối ưu khớp horizon câu hỏi, trung bình giá trị stale 15,2% vs ghi đè 0%
- [x] Compute-Commit-Retrieve hybrid recurrent+KV (mô phỏng arXiv:2612.23920, can thiệp hoán đổi recurrent/KV, sửa fact ghi đè commit, echo sao chép, binding dây chuyền) — v0.40.0, recurrent thuần sụp 1,000→0,382 khi binding 4→256 còn hybrid giữ 1,000, không commit hybrid 0,109; hoán đổi recurrent lật 0,000 đáp án, hoán đổi KV lật hết, trọng số readout 1,0 rò 64,1%; sửa commit 2 token khôi phục 100% nhưng 2 echo phá hẳn sửa cục bộ và dây chuyền để hạ nguồn đúng 0,000

- [x] Cắt thành phần đàn hồi (mô phỏng BanDiT, một thứ tự lồng nhau cho mọi mức sparsity + adapter affine theo mức + đổi ngân sách giữa chừng) — v0.41.0, proxy Jacobian một lượt ngang/thắng leave-one-out 48 lượt ở cắt 60% (MSE 0,00814 vs 0,00975), độ lớn trọng số thua 1,9× và tới 9,2× khi bão hòa tăng; adapter affine giảm MSE 19–28% ở sparsity cao còn bias thuần vô ích; ngân sách tăng dần thắng hằng số cùng compute, đặc đầu thua ~3×; loại bỏ tham lam gần oracle vét cạn nhưng tốn ~136 lượt/ngữ cảnh
- [x] Mã hóa vị trí vật rắn SE(3) (mô phỏng RigidPE, phân tích biểu diễn thuần nhất + hệ số tỉ lệ độ dài) — v0.42.0, bất biến hệ quy chiếu chính xác 1,1e-14 và mã hóa O(N·d) thay bias O(N²), RoPE 2D aliasing hoàn toàn giữa hai camera, nhưng chuẩn vector phình tuyến tính theo khoảng cách gốc (float32 sai số +4.500× ở 1.000 m) và QK-norm phá bất biến

- [x] Xếp hạng tiến độ robot (mô phỏng RoboPRM, regression toàn cục vs preference cục bộ cùng lịch sử vs combined) — v0.43.0, global pair 0,626/regret 0,116/trượt 22,3% vì trọng số alignment ~0, local 0,848/0,020, combined 0,889/0,009 thắng cả hồi quy utility oracle; quality vô ích thì global thắng, nhiễu alignment sigma≥1 làm combined sụp, vòng kín global thành công 29,7% vs combined 100%

- [x] Peer nghiên cứu qua bảng tin chung (mô phỏng Hydra, independent/board/claim-lease/kiểm chứng chọn lọc, cận oracle fractional-knapsack) — v0.44.0, ngân sách cố định independent K=8 sụp 113,79 → 77,25 còn lease tăng nhờ đa dạng kỹ năng (sigma=0 thì K=4 bằng đúng K=1), độ trễ bảng 0,5 đưa lease về gần board, kiểm chứng chọn lọc mảnh giá trị cao thắng từ error=0,1 còn kiểm chứng toàn bộ là thuế, TTL ngắn chỉ đáng khi peer treo hẳn, peer đắt ngồi ngoài 131,07 → 148,71 đổi makespan 8,50 → 40,08

- [x] Ma sát capstan Euler–Eytelwein (mô phỏng MuJoCo 4.2, vùng chết exp(2M), trượt từng phần/hysteresis, creep mu tĩnh→động, độ tin cậy mu lognormal) — v0.45.0, mỗi vòng ×3,51 ở mu=0,2, giảm tải một nửa chỉ viết lại 14% tiếp xúc, thiết kế theo mu trung vị giữ 50% vs 6,52 vòng cho 95%

- [x] False merge tham chiếu phụ thuộc ngữ cảnh (mô phỏng arXiv:2612.25673, khóa cụm từ/speaker/named-only/consistency/recency/provenance) — v0.46.0, phrase store purity 0 accuracy 0,375 swap 0,625 ở 4 speaker, nêu tên cứu ghi không cứu đọc tương đối, consistency require_match purity 0,733 nhưng 49 khóa/16 thực thể và accuracy không đổi, chỉ nhật ký provenance sửa được chính xác

- [x] Hogwild Hartigan k-means (mô phỏng arXiv:2612.24756, Lloyd vs Hartigan vs Hogwild mini-batch + guarded tự thêm) — v0.47.0, Hartigan trực tiếp NMI 0,983 vs Lloyd 0,936 ở d=64 nhưng polish sau Lloyd chỉ cứu ~0,1% SSE, batch 16 rounds 2.000→177 ở +1,9% SSE, batch 600 dao động chu trình 1/3 seed, guarded xóa dao động mà không cứu chất lượng (+2,84% cả hai)
- [x] Sparse attention dùng chung danh sách key (mô phỏng CubeSA, arXiv:2612.25814, per-query/block/cube mean-max-logsumexp/adaptive theo phương sai + indexer PCA low-rank) — v0.48.0, cùng k dùng chung thua (mass 0,438 vs 0,607) nhưng cùng loads thắng nhờ k gấp 8 (0,847, err 0,177 vs 0,631) trả bằng pairs; block thua mọi trục (0,226); mean pha loãng needle 0,742 vs max 0,851/1,000; indexer rank 8 sụp per-query 0,311 còn cube k lớn đệm 0,634

- [x] Tóm tắt chunk bị bỏ qua bằng Taylor bậc hai (mô phỏng Facet, arXiv:2612.23927, bracket chứng nhận + hybrid theo bound) — v0.49.0, tóm tắt thắng prune ~300× ở r=4/16 (0,0007 vs 0,2148) nhưng Hessian đầy đủ đắt hơn exact ở dim 16/chunk 32/Q=32 (12.928 vs 12.288 ops), tangent/diag rẻ hơn exact 2,4–2,6× gần cùng lỗi đầu ra, bound chứng nhận lỏng ~1.354× nên chỉ đáng để xếp hạng chứ không để dừng

- [x] Khám phá có kiểm toán độc lập (mô phỏng Audited Discovery, arXiv:2612.23740, đăng ký claim + BH trên holdout vs tự báo cáo/BH khám phá/Bonferroni/BH toàn holdout/trần gộp toàn dữ liệu, peeking tries lần thử) — v0.50.0, tự báo cáo FDR 0,390 (0,876 khi pi1=0,01), audit 16,4 phát hiện đúng gấp đôi BH khám phá 8,1 ở FDR 0,018 nhưng dưới trần gộp 30,5, peek 10 lần phá self (0,782) và BH khám phá (0,432) còn audit giữ 0,035 chỉ mất power do pha loãng pool claim, chia dữ liệu tối ưu f=0,3–0,5 và dưới f=0,3 bỏ lọc claim lại thắng

- [x] Huấn luyện trên pool orchestration (mô phỏng MORL/D-MORL, arXiv:2612.24687, bandit reward vs tín hiệu học, Discounted-UCB hồi sinh, oracle DP) — v0.51.0, greedy/ucb/gamma=1 kẹt skill 0,380–0,394 đúng cap đơn giản, ducb 0,685, uniform 0,761 nhưng 40,8% nhóm chết, sig_ducb 0,864 với 4,8% nhóm chết, oracle 0,990; pool gap oracle cũng chỉ 0,398, pool bridge sig_ducb thua uniform 0,404 vs 0,673 vì thang khám phá không khớp tín hiệu cầu nối

- [x] Chứng nhận sparse attention bằng shadow key (mô phỏng Penumbra, arXiv:2612.23910, khoảng điểm từng key vs bound chunk, oracle sàn) — v0.52.0, tau=0,90 penumbra4 exact 26,2% vs tile 66,4% vs oracle 16,6%, độ tản cụm giết tile 38,3%→93,4% còn shadow đứng ~25%, độ lỏng Cauchy–Schwarz trung vị 8,5x ở dim 32, shadow top-k không chứng nhận vi phạm tau lặng lẽ, norm lưu thiếu làm chứng nhận nói dối, outlier phá scale chung 20,1%→93,0%

- [x] Hợp nhất expert RL (mô phỏng Merging RL Experts, arXiv:2612.24751, drift Fisher siêu cộng tính + selective reversion theo độ nhạy/điểm tham/magnitude/oracle, TIES/DARE đối chứng, cùng L2) — v0.53.0, tỉ số siêu cộng 1,694 ở K=4 (dạng đóng 1,725; rho=0 là 1,029, K=8 là 2,531), revert 24 tọa độ nhạy cắt drift 70% (1,625→0,485) retention 0,912→0,960, cùng L2 uniform drift gấp 3,0×, điểm tham f·delta² drift sâu hơn nhưng retention sụp 0,753, TIES mạnh bất ngờ 0,607/0,971, DARE drop 0,9 retention âm vì thuế phương sai

- [x] Prior latent thích ứng theo quan sát (mô phỏng ADAPT-M, arXiv:2612.25728, phân rã KL thông tin phong cách + giá xấp xỉ Gaussian, prior fixed/var-only/mean-only/diag/learned/shrunk, lấy mẫu vs cắm trung bình) — v0.54.0, KL fixed 5,430 vs diag 2,512 thành công 0,106 vs 0,457, I phong cách bão hòa ln2 còn KL Gaussian tăng tiếp, cắm trung bình hoàn hảo 0,000 nhưng prior học 20 demo cắm được 0,844 nhờ sai số dọc phong cách và 10.000 demo về 0,001, phương sai tối ưu thành công ~0,2× tối ưu KL

- [x] Gán danh tính đa góc nhìn = Minimum Cost Multicut (mô phỏng arXiv:2612.23742, affinity hai kênh ngoại hình/hình học, ngưỡng CC vs gộp single/average/complete vs local search vs oracle vét cạn phân hoạch) — v0.55.0, CC sụp bắc cầu F1 0,283 ở noise 1,0 còn average 1,000; bias hệ thống là núm vặn số cụm với vách |bias| = tổng tín hiệu 3,2 (qua vách oracle exact cũng gộp hết F1 0,186), complete linkage miễn nhiễm bias dương nhưng vỡ vụn mọi trục khác, local search từ CC kẹt cụm gộp thừa còn từ đơn lẻ sạch, song sinh ngoại hình cần geo_weight ≥ 2, thiếu cạnh p=0,1 mọi bộ giải hội tụ 0,177

- [x] Chia sẻ prefix cache có cổng admission nhiễu (mô phỏng DP-Prefix arXiv:2612.23651, isolated/shared/k-anonymity/noisy sparse-histogram thu nhỏ, kẻ tấn công suy luận thành viên) — v0.56.0, shared hit 0,638 lợi thế tấn công 0,995, noisy epsilon=2 hit 0,602 ngang k=5 ở lợi thế 0, epsilon=8 hit 0,628 nhưng lợi thế 0,140; cổng thắng shared ở cache ≤64 nhờ chống ô nhiễm prefix riêng, thua ở cache 512 (0,648 vs 0,983) vì không phục vụ hit riêng tư; k-anonymity vỡ sắc dưới Sybil (3 Sybil lợi thế 0, 4 Sybil 1,000), đếm query bị một user thổi phồng còn distinct/clip chặn, eviction tự xóa kênh thời gian

- [x] Khôi phục nhánh anh em speculative decoding dạng cây (mô phỏng ReTree arXiv:2612.26034, ghép cây con đã chấm tại mismatch + cổng xác suất/khớp ngữ cảnh/tần suất path prior + stop-token guard) — v0.57.0, ngân sách 16 token/vòng 3,093→3,448 (+11,5%) nhưng exactness 0,835 khi target nhạy ngữ cảnh, cổng tần suất lấy lại 0,937 với token chính xác hơn cổng xác suất, sensitivity=0 ghép lossless tuyệt đối, ngân sách 64 ghép không giới hạn token 7,165 exactness sụp 0,470

- [x] Giá của việc hỏi lại (mô phỏng The Price of Asking Again arXiv:2612.26901, MDP khó chịu tích lũy/hồi phục + detector mơ hồ, static/myopic/optimal value iteration + premium tương lai + lock-out mức chịu đựng chưa biết) — v0.58.0, static trong 0,01% tối ưu ở 57,8% lưới 192 ô nhưng âm ở 27,6% ô (decay=0/detector yếu ghim trần khó chịu, thưởng −1,900/bước), decay ≥2 hoặc slope=0 static bằng tối ưu chính xác, premium hình bướu đỉnh a=4 tụt ở trần, greedy prior bi quan lock-out mất trắng 241,14 còn Thompson gỡ 95–98% oracle với giá một câu hỏi thăm dò

- [x] Đặt knot LUT thích ứng theo độ cong + lỗi trọng số truy vấn (mô phỏng AKQ+UWE arXiv:2612.26217, bước đều/mật độ (w|f''|²)^alpha/greedy chèn dần/DP tối ưu đúng từng mục tiêu UWE/plain/minimax + sàn trọng số chống lệch phân phối + phân bổ hai trục) — v0.59.0, k=17 UWE uniform 1,488e-03 vs density alpha=1/5 7,408e-05 vs trần DP 4,061e-05 (36,6×), alpha tối ưu đúng lý thuyết 1/5 và alpha=0,8 tệ hơn uniform, ba mục tiêu xung đột (minimax max 0,0236 nhưng UWE 4,7× trần; dung sai 0,01 uniform cần 218 knot vs minimax 29), UWE mua 2,29× khi truy vấn tập trung nhưng sụp khi phân phối dời (sàn beta=0,05 trả +8,5% ở nhà cắt 40% thiệt hại lệch), byte chỉ số ăn tuyên bố nén (giá trị 1B chỉ −15% thay vì −57,5% số knot), kink tỉ lệ uniform/DP tới 247×, phân bổ hai trục thắng chia đều 3,5×

- [x] Light-Cone Monte Carlo: chỉnh sửa cục bộ song song trên cache truyền thông điệp (mô phỏng arXiv:2612.26150, nón bán kính L + ngưỡng giao thoa 2L + merge overwrite/delta + readout phi tuyến bắt chấp nhận tuần tự + kế toán work/depth) — v0.60.0, merge chính xác tuyệt đối (lỗi 0,0) khi khoảng cách >2L và sai ngay tại =2L, delta-merge chỉ cứu mạng tuyến tính, số hạng chéo readout đúng kappa·d1·d2 khiến chấp nhận độc lập lệch phân phối dừng TV 0,013→0,79 theo kappa trong khi tuần tự O(1)/chỉnh sửa giữ TV ~1e-16, batching mua depth không mua work (trần tăng tốc = batch tối đa n/(2L+1)=192× ở n=960 L=2, P=1 chỉ 1,0×), nới spacing 5→2 depth 300→120 nhưng meanE tự báo -22,49 vs thật -16,58 và refresh không khôi phục đúng quỹ đạo
- [x] Masking tập trung theo prior cho diffusion VLM (mô phỏng FoDi arXiv:2612.27166, phân bổ score^gamma cap-phân-bổ-lại vs đều/top-k/clip-lose/prior nhiễu-lệch/sàn eps/oracle KKT) — v0.62.0, focused/uniform 11,23× ở rho=0,01 còn 1,13× ở rho=0,8, gamma tối ưu nội tại 3 thắng top-k khi ngân sách chật, prior chỉ-loại ngang gamma=1 ở rho=0,15, nhiễu sigma=4 vẫn gấp đôi uniform còn lệch q≥0,85 thua đều, sàn eps là thuế thuần tới khi prior tệ hơn đều, static bão hòa 3,99×→1,01× qua 20 epoch còn adaptive chạm oracle tích lũy, clip không phân bổ lại mất 76% ngân sách
- [x] Cập nhật residual trực giao cho looped transformer (mô phỏng OLT arXiv:2612.24410, chiếu bỏ thành phần song song vs standard/rescaled/parallel) — v0.63.0, novelty khôi phục đúng tuyệt đối mọi beta trong khi standard lệch hệ số 7,02→1,00, nhưng chuẩn không bao giờ giảm nên target nhỏ hơn bị sàn lỗi và thuần tỉ lệ tiến bộ 0, rescaled phân kỳ phía đích nhỏ (chuẩn 1→9,05), lớp đóng băng cos(delta,h) tự tăng −0,02→0,95 retained sụp còn 0,089 ở vòng 16, độ dốc tăng chuẩn 1,08/0,50/0,17 standard/rescaled/orthogonal

- [x] Chèn cạnh thoát nhóm phân cực (mô phỏng arXiv:2612.26490, greedy một bước vs oracle vét cạn/hitting time/PPR) — v0.64.0, có hướng greedy tối ưu chính xác (khoảng cách oracle 0,0, n=2.000 b=250 trong 17,6 ms) và nguồn tối ưu là nút bậc thấp chứ không phải hub (bậc cao 0,0187 vs greedy 0,0583), vô hướng ghép cặp hai đầu mút phá bảo đảm nhưng thua tối đa 0,0021 ở phản ví dụ và 0/160 ca ngẫu nhiên, cạnh tối ưu một bước để cả 12 nút thượng nguồn hitting vô hạn trong khi cầu hub cứu tất cả, PPR alpha nhỏ tách khỏi mục tiêu một bước (0,698 vs 0,473 ở alpha=0,05)

- [x] Conformal prediction khi dữ liệu hiệu chuẩn bị lộ (mô phỏng arXiv:2612.27189, ghi nhớ boost logit lớp đúng phía hiệu chuẩn + sàn bão hòa + mô hình thang hai chế độ + lọc membership/oracle, sửa ngưỡng, bổ sung tươi, Mondrian) — v0.65.0, lộ toàn bộ hai epoch coverage 0,893→0,573 tập 2,19→0,89 rỗng 14,5% đúng thang paper, lộ một nửa bão hòa sàn 0,80 bất kể epoch, n_cal 100→10.000 chỉ co sd quanh coverage sai, lọc membership bỏ 50% gần oracle nhưng bỏ 75% phình 0,948, bổ sung +9.000 tươi mới 0,890, giỏi lên thật giữ 0,893 còn Mondrian biên 0,843 che lớp lộ 0,606

- [x] Ước lượng tài nguyên lượng tử ba mức estimate/analyze/track (mô phỏng PennyLane 2.0, đồ thị phân rã + DP vô hướng hóa vs frontier Pareto vs ngân sách ancilla vs track RUS/rẽ nhánh/peephole) — v0.68.0, estimate thăm 26 op so analyze mở 67.108.863 node ở depth 25, frontier workload 32 điểm và điểm non-convex T=40/CNOT=70 mù mọi trọng số nhưng duy nhất khả thi dưới trần cứng, ngân sách ancilla 7→0 đẩy chi phí 9.353→21.522 (2,3×), ancilla song song 28 so giả định tuần tự 7, estimate danh nghĩa nằm ở phân vị ~77 của track (p95 gấp 5,8×, worst-case vô hạn), đếm thô thừa tới 100% khi cổng kề hủy nhau, ngân sách lỗi rotation thiếu 40% T ở n=10.000
- [x] Gốc Dinkelbach trực tuyến cho F1/Jaccard (mô phỏng arXiv:2612.26310, Robbins-Monro O(1) bộ nhớ vs oracle quần thể/plug-in/pilot đóng băng + lệch hiệu chuẩn + dịch chuyển) — v0.71.0, ngưỡng tối ưu = F1*/2 và h'(lambda*) = -(pred+pi) nên c tối ưu ~12 khi dương hiếm, trực tuyến ngang oracle 0,4993/0,4998, pilot 500 đóng băng 0,4731 thua cả ngưỡng 0,5, lệch hiệu chuẩn q=sqrt(p) bản dùng y 0,4274 còn plug-in sụp 0,2211

- [x] Cơ sở trực giao học được cho nén activation (mô phỏng arXiv:2612.25732, hồ sơ bit cố định 22 bit/11,6x vs phân bổ linh hoạt, học đa tạp đa khởi tạo vs identity/random/Hadamard/PCA/head-PCA + hiệu chuẩn/lệch phân phối/pipeline/outlier) — v0.72.0, learned méo logits 0,2297 thắng identity 18,6 lần và PCA 2,4 lần nhưng MSE tệ hơn PCA gần 8 lần, PCA là yên ngựa khi hai cơ sở trùng nhau (học từ PCA kẹt 0,7772, từ identity 0,6397), phân bổ bit linh hoạt co tỉ lệ identity/learned 18,6 -> 12,2, hiệu chuẩn n=50 đã đủ còn lệch 0,6 rad xóa gần hết lợi thế, lượng tử hóa lặp cùng cơ sở idempotent tuyệt đối

- [x] Coupled weight decay trong Adam (mô phỏng arXiv:2612.24452, tham số im lặng trạng thái tươi/mang theo + khiên v + eps/nhiễu + cân bằng toàn phương + continual learning mask/replay/reset) — v0.73.0, half-life coupled 584 bước không đổi khi lambda quét 1e-4 -> 10 trong khi AdamW lambda=0,01 là 69.315 bước, khiên G=0,3 kéo half-life lên 4.888 còn v lịch sử nhỏ rút xuống 83, continual coupled old_acc 1,000 -> 0,000 (old-only vẫn 1,000, mất chuẩn không mất hướng) còn AdamW giữ 1,000, replay 20% cứu về 1,000, giữ trạng thái optimizer quên nhanh hơn reset

## v0.74.0 — Zero entropy speculative decoding: cách biểu diễn bit quyết định tốc độ (mô phỏng arXiv:2612.25280)

Paper (nộp 2026-12-15) cố định trước các bit ngẫu nhiên sampling của target model nên rollout thành xác định theo bit, draft tree xây có điều kiện trên chính các bit đó; biến thể monotone MZE chỉ đòi token chốt có xác suất target ít nhất token target sẽ rút tại cùng prefix/randomness. Tác giả báo ZE throughput 1,15x DFlash-2, MZE end-to-end 1,32x trên 2.111 prompt/10 benchmark, accuracy trong 1% giải mã chính xác (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng: target Markov categorical vocab 24-32, draft là target cộng nhiễu Gaussian sigma trên logit; một bước tính dạng đóng (chồng lấp khoảng CDF, phân phối chốt MZE tích phân trên điểm gãy CDF, phân phối đầu ra speculative thường), sinh chuỗi 4.000 token đối chiếu oracle giải mã tuần tự cùng bit.

```python
from algo_playground.zero_entropy import make_pair, cdf_overlap, mze_step, make_scene, generate
p, q = make_pair(sigma=0.3, seed=0)
cdf_overlap(p, q)          # xác suất draft điều kiện trên u trùng token target
mze_step(p, q).accept_prob # chấp nhận monotone, cao hơn hẳn trùng khớp
r = generate(make_scene(sigma=0.3, seed=7), 0, [0.42] * 100, mode="ze")  # trùng oracle tuyệt đối
```

### Benchmark (tái lập: `python benchmarks/bench_zero_entropy.py`, ~10 giây)

- **Entropy sampling là phần lớn của trượt draft**: draft không điều kiện trên bit trùng token target chỉ 0,110 ngay cả khi q = p hoàn hảo (sigma=0, H(p)=2,764) và gần như không đổi theo sigma (0,105-0,110) — nó trượt vì tung đồng xu khác, không phải vì mô hình sai. Điều kiện trên bit cố định, sigma=0 trùng 1,000 tuyệt đối. Entropy target càng cao lợi thế càng lớn: thang logit 0,3 (H=3,423) ZE/không-điều-kiện = 13,2x, thang 3,5 (H=0,919) chỉ còn 1,5x.
- **Cách biểu diễn bit quyết định mất bao nhiêu so với trần**: trần ghép cặp tối đa 1-TV(p,q) cũng là xác suất chấp nhận speculative thường. Inverse-CDF theo thứ tự vocab chỉ đạt 0,570 so trần 0,878 tại sigma=0,3 (0,336 so 0,638 tại sigma=1,0); sắp xếp khoảng theo xác suất draft còn tệ hơn (0,440/0,195 — thứ tự "đẹp" theo q phá vỡ tương quan vị trí khoảng giữa p và q). Gumbel-max với vector nhiễu chung đạt 0,834/0,564, sát trần. Cố định bit gỡ entropy, nhưng ghép cặp CDF ngây thơ trả lại phần lớn lợi thế; biểu diễn randomness là một quyết định thiết kế, không phải chi tiết cài đặt.
- **Vài bit đã đủ**: draft chỉ biết u trong bin 2^-b: b=0 (greedy) trùng 0,179, b=3 đạt 0,428 (89% của bit chính xác 0,481), b=5 đạt 0,470 (98%), b>=6 bão hòa quanh 0,480-0,484, thỉnh thoảng nhỉnh hơn bit chính xác nhờ đề xuất chồng-lấp-bin có tính phòng hộ. Phòng hộ tường minh theo tau cũng vậy: sigma=1,2 tau=0,02 nâng trùng 0,289 -> 0,300, nhưng sigma=0 phòng hộ phá vỡ hoàn hảo 1,000 -> 0,861 (tau=0,02) -> 0,557 (tau=0,1). Phòng hộ chỉ trả khi draft thật sự sai.
- **MZE mua chấp nhận bằng lệch phân phối**: một bước sigma=0,3 chấp nhận monotone 0,783 so trùng khớp 0,570, sigma=1,2 là 0,637 so 0,302 — chấp nhận giảm chậm hơn trùng khớp nhiều khi draft tệ đi. Giá đo chính xác: TV phân phối chốt so p là 0,152 -> 0,277, entropy co 2,764 -> 2,356 -> 1,949, đổi lại E[log p] tăng -2,764 -> -2,500 -> -2,304 (token chốt "tốt" hơn trung bình nhưng đa dạng kém hơn — đúng đánh đổi accuracy/diversity mà bảo đảm monotone không nói tới).
- **Sinh chuỗi**: ZE trùng oracle tuyệt đối mọi sigma/gamma (kể cả draft không điều kiện và greedy — đúng chuỗi, chỉ chậm: 1,13 và 1,26 token/vòng tại sigma=0 so 5,000 của ZE gamma=4). Nhưng ZE thứ tự vocab chậm hơn speculative thường ở cùng sigma (2,417 so 4,012 token/vòng tại sigma=0,3; 1,488 so 2,407 tại sigma=1,0) vì ghép cặp CDF thua ghép cặp tối đa — đúng phân phối mà speculative thường giữ được rẻ hơn đúng chuỗi. MZE đạt 3,422/2,582 token/vòng, gần speculative thường, nhưng lệch oracle 716/4.000 (18%) và 1.200/4.000 (30%) token, bất đẳng thức monotone không vi phạm lần nào. Bit lệch một nhịp (draft điều kiện trên u vị trí kế) sụp về mức không điều kiện — đồng bộ bit là điều kiện tiên quyết, không phải tối ưu.
- **Gamma bão hòa theo công thức**: token/vòng đo khớp (1-beta^(gamma+1))/(1-beta) với beta trùng một bước (gamma 1/2/4/8/16: 1,553/1,847/2,098/2,210/2,223 tại sigma=0,4) — draft dài hơn gamma=8 gần như không mua thêm gì khi beta ~0,56.

Giới hạn: draft ở đây là target cộng nhiễu, không phải model học điều kiện trên bit như paper (draft học có thể tiến gần ghép cặp tối đa hơn CDF ngây thơ); chuỗi Markov một token ngữ cảnh; chi phí draft tree/verify song song không mô hình hóa, chỉ đếm vòng verify. 20 test mới: chồng lấp dạng đóng đối chiếu Monte Carlo, trần 1-TV mọi thứ tự, q=p điều kiện trùng 1/không điều kiện sum p^2, Gumbel gần trần, bits 0=greedy/bits lớn=overlap, phòng hộ hai chiều, MZE phân phối chính xác đối chiếu MC + TV/entropy/Elogp, phân phối speculative thường bằng p dạng đóng, ZE/uncond/greedy trùng oracle tuyệt đối, MZE bất đẳng thức không vi phạm, công thức token/vòng, bit lệch nhịp sụp về không điều kiện. Tổng 1.186 test pass (1.164 unittest + 22 pytest-style).


## v0.75.0 — Sinkhorn lệch kích thước: Gauss-Seidel theo khối thắng, minibatch ngẫu nhiên thua (mô phỏng arXiv:2612.24791)

Paper (Lee, Wang, Kawaguchi, Nitanda, nộp 2026-12-15) xét entropic optimal transport khi cỡ hỗ trợ nguồn m và đích n chênh lệch lớn: mỗi vòng Sinkhorn đầy đủ tốn O(mn) nên prohibitive, semi-stochastic Sinkhorn (SSS) đạt O(min(m, n)·b) mỗi vòng với b là cỡ minibatch, cùng bảo đảm tổng độ phức tạp như Sinkhorn, và gần nghiệm tối ưu đọc được như bản Gauss-Seidel của Sinkhorn (nhận định tác giả công bố trong abstract, chưa tự tái lập thuật toán chính xác của paper). Bản mô phỏng dựng ba biến thể cùng họ trên điểm 2D quanh 5 tâm cụm, C là khoảng cách bình phương, đếm *đánh giá kernel* thay vì vòng: full Sinkhorn (mn/vòng, tổng cột tích lũy cùng lượt quét), khối Gauss-Seidel xác định (cập nhật chính xác f của một khối b hàng, duy trì tổng cột chính xác bằng delta của khối, cập nhật g ngay; bn/bước cộng một lượt quét khởi tạo mn), và SSS minibatch ngây thơ (chuẩn hóa chính xác hàng mẫu, ước lượng tổng cột không chệch hệ số m/b, bước g giảm chấn eta).

```python
from algo_playground.sinkhorn_sss import make_problem, full_sinkhorn, block_sinkhorn, sss_sinkhorn
p = make_problem(1000, 20, eps=0.05, seed=0)
full_sinkhorn(p, tol=1e-6).kernel_evals        # 660000
block_sinkhorn(p, block=50, tol=1e-6).kernel_evals  # ~391000, gồm khởi tạo
sss_sinkhorn(p, batch=50, eta=0.2, max_steps=2000).history[-1][1]  # lỗi biên ~0,23
```

### Benchmark (tái lập: `python benchmarks/bench_sinkhorn_sss.py`, ~17 giây)

- **Khối cyclic thắng full, nhưng chỉ khi tol đủ chặt**: m=1000, n=20, eps=0,05, evals tới lỗi biên 0,1/0,01/0,001/1e-4/1e-6 là full 60k/180k/300k/420k/660k so block50 cyclic 61k/121k/186k/251k/386k — thua ở tol 0,1 vì lượt quét khởi tạo mn=20k chiếm hết lợi thế, thắng 1,49x ở 0,01 và 1,71x ở 1e-6. Cập nhật g sau mỗi khối (20 lần/epoch thay vì 1) là toàn bộ cơ chế thắng: cùng lượng kernel mỗi epoch, thông tin cột tươi hơn.
- **Khối càng nhỏ càng tốt, bão hòa sớm**: tol 1e-6, block 5/10/25/50/100/200/500/1000 tốn 370k/370k/381k/391k/402k/432k/530k/680k evals (block=1000 đúng bằng full cộng lượt khởi tạo 20k — kiểm chứng kế toán). Dưới block=25 không mua thêm gì đáng kể nhưng số bước phình 721 -> 3.501, chi phí vòng lặp Python thật sẽ ăn mất phần thắng tiệm cận.
- **Ngẫu nhiên hóa thứ tự khối làm mất sạch lợi thế**: block50 random tốn 781k-791k evals (3 seed), tệ hơn cả full 660k, gấp đôi cyclic 386k. Hàng được thăm không đều nên một số hàng stale lâu trong khi hàng khác cập nhật thừa — tính ngẫu nhiên ở đây không mua khám phá nào, chỉ mua phương sai độ tươi. Đây là mặt trái của trực giác "stochastic = rẻ": rẻ mỗi bước không đồng nghĩa rẻ tới nghiệm.
- **Lợi thế lớn khi eps nhỏ, biến mất khi eps lớn**: tỉ lệ full/block50 là 1,80x (eps=0,02), 1,69x (0,05), 1,52x (0,1), 1,06x (0,2). Eps lớn hội tụ trong vài vòng nên lượt khởi tạo mn không khấu hao nổi. Ngược lại cân bằng m=n=200 vẫn thắng 1,73x (3,40M so 1,96M, block10) và biên skew thắng 1,75x (840k so 481k) — Gauss-Seidel không cần lệch kích thước mới có ích, lệch chỉ làm bước rẻ hơn tương đối.
- **SSS minibatch ước lượng tổng cột thất bại toàn diện**: b=50 eta=1,0 lỗi biên cuối 3,53 sau 2M evals; eta=0,2 còn 0,23; eta=0,05 còn 0,067; b=200 eta=0,1 tốn 8M evals vẫn lỗi 0,034 (min 0,022) — trong khi block50 cyclic đạt 1e-6 bằng 386k. Ước lượng không chệch (test Monte Carlo xác nhận) nhưng phương sai lớn khi eps nhỏ làm P tập trung, cộng f của hàng không được mẫu stale dần khi g trôi: sàn lỗi do eta, giảm eta thì chậm tuyến tính. Bỏ hệ số importance m/b thì phân kỳ hẳn (lỗi 1e219, g trôi +log(m/b) mỗi bước). Lấy mẫu theo khối lượng biên cứu một phần ca skew (lỗi cuối 1,79 -> 0,365) nhưng không đổi kết cục. Bài học: thứ làm bước rẻ dùng được là duy trì tổng cột *chính xác* bằng delta, không phải ước lượng nó — và cái giá là lượt quét khởi tạo mn cộng trạng thái O(n).
- **Kiểm tra dừng có thể đắt hơn thuật toán**: một bước block50 là 1.000 evals, kiểm tra lỗi biên đầy đủ là 20.000 (20x một bước, bằng cả epoch); kiểm tra mỗi epoch nhân đôi tổng chi phí. Số evals trong benchmark đo lỗi bằng oracle không tính phí — triển khai thật phải kiểm tra thưa, dùng biên cột (khớp tuyệt đối theo cấu trúc, lỗi cuối 3,7e-15) cộng mẫu hàng để ước lượng, hoặc chấp nhận chạy cố định số epoch. Hàm đối ngẫu của block tăng đơn điệu từng bước (-0,476020 -> -0,438037) nên là tín hiệu dừng rẻ hơn nếu chỉ cần cận dưới.

Giới hạn: không tái lập thuật toán SSS chính xác của paper (chỉ abstract công khai), biến thể minibatch ở đây là bản ngây thơ tự dựng để đối chứng — kết quả âm của nó không bác bỏ SSS của tác giả, nó chỉ cho thấy ước lượng tổng cột ngây thơ + f stale không đủ. Chi phí đếm theo evals kernel, chưa tính hằng số vòng lặp Python theo bước. 22 test mới: dạng đóng 1x1, eps lớn P = a·b^T, đối ngẫu = nguyên thủy tại nghiệm, đối ngẫu yếu mọi thế, bất biến dịch chi phí/hoán vị hàng, block=m trùng một vòng full, biên cột khớp tuyệt đối từng bước + tổng cột duy trì khớp tính lại, đối ngẫu đơn điệu, kế toán evals ba biến thể, cyclic thắng full và random, ước lượng không chệch đều/theo khối lượng, bỏ importance phân kỳ, eta=1 dao động. Tổng 1.208 test pass (1.186 unittest + 22 pytest-style).


## v0.76.0 — Học Best-of-k từ một bit: offset prompt giết tín hiệu một-bit, hai-bit chỉ mất tỉ lệ hòa (mô phỏng arXiv:2612.26595)

Paper "Alignment Modulo Prompt Baselines" (nộp 2026-12-16) chỉ ra Best-of-k chỉ cần chất lượng tương đối trong cùng prompt nên bất biến offset điểm theo prompt; ghép response có nhãn 1 bit với mẫu không nhãn từ policy tham chiếu đóng băng, xáo trộn thứ tự — reward khác nhau thì biết response tốt hơn, hòa thì như đồng xu công bằng không cờ báo; học selector score-difference logistic, chọn Copeland round-robin giới hạn slate k0≤k chống overoptimization. Tác giả báo độ phức tạp mẫu worst-case tăng từ Õ(d/ε) (hai nhãn/prompt) lên Θ̃(d/ε²) (một bit). Bản mô phỏng dựng bài toán Gaussian có oracle dạng đóng, không tái lập thuật toán chính xác của paper: prompt offset c~N(0,sigma_c²), response x~N(0,I_d), reward r=w·x+c, bit y=1[r>0], selector theta·x chọn argmax trong k mẫu nên chất lượng tương đối E[w·x_chọn]=cos(theta,w)·E[max k N(0,1)] — offset triệt tiêu đúng như paper nói. Năm bộ học cùng ngân sách prompt: real_pair (hai nhãn reward thật, hồi quy hiệu), two_bit (hai bit, chỉ giữ cặp khác bit), one_bit (một bit ghép mẫu không nhãn, bit tuyên bố thắng), tie_coin (hai bit nhưng hòa thành đồng xu không cờ), absolute (logistic tuyệt đối y~theta·x+b ngây thơ).

```python
from algo_playground.best_of_k import make_scene, evaluate, expected_max_normal, tie_probability
scene = make_scene(sigma_c=3.0)
expected_max_normal(16)          # 1.7660 — trần chất lượng Best-of-16
tie_probability(3.0)             # 0.8564 — 85,6% cặp hai bit hòa
evaluate(scene, 1600, "one_bit") # shortfall ~0,110 so oracle
evaluate(scene, 1600, "two_bit") # shortfall ~0,011
```

### Benchmark (tái lập: `python benchmarks/bench_best_of_k.py`, ~53 giây)

- **Offset prompt là toàn bộ câu chuyện**: n=2000, shortfall BoK k=16 theo sigma_c=0/1/3/10 là two_bit 0,0033/0,0026/0,0120/0,0279 so one_bit 0,0078/0,0181/0,0779/0,6259 và tie_coin 0,0072/0,0103/0,0456/1,0321. Hai-bit không bao giờ nhận nhãn preference sai (cặp khác bit thì thứ tự w·x suy ra chính xác bất kể offset — test kiểm chứng từng cặp), nó chỉ trả giá bằng tỉ lệ hòa dạng đóng P(hòa)=1-arccos(rho)/pi với rho=sigma_c²/(1+sigma_c²): 50% ở sigma_c=0, 85,6% ở 3, 95,5% ở 10. Một-bit và tie-coin thì nhãn tuyên bố thắng bị offset làm nhiễu thật sự, tín hiệu sụp khi sigma_c lớn — đúng tinh thần chi phí ε^-2 của paper: thông tin mỗi prompt teo theo độ lớn baseline chưa biết.
- **Kết quả âm: logistic tuyệt đối ngây thơ thắng one-bit ở mọi sigma_c** (0,0000/0,0034/0,0191/0,3795). Trong đồ chơi Gaussian, P(y=1|x)=Phi(w·x/sqrt(1+sigma_c²)) là probit cùng hướng w nên bỏ qua cấu trúc prompt chỉ mất hệ số thang, không mất hướng; ghép cặp một-bit chỉ thắng tie_coin ở sigma_c=10 (0,626 so 1,032). Bài học: lợi thế của xây dựng modulo-baseline cần baseline tương quan với đặc trưng prompt/response hoặc reward phi tuyến mới lộ — đồ chơi tuyến tính Gaussian là trường hợp absolute không bị phạt, và ghi rõ vậy thay vì chọn setup cho one-bit thắng.
- **Độ phức tạp mẫu**: sigma_c=3, shortfall n=100/400/1600/6400 là two_bit 0,176/0,047/0,011/0,003 (giảm ~4x mỗi lần n gấp 4, tức ~1/n như kỳ vọng shortfall tỉ lệ góc²), one_bit 1,189/0,488/0,110/0,034 — cùng độ dốc nhưng hằng số tệ hơn ~10x ở n lớn và tệ hơn nhiều ở n nhỏ (cos chỉ ~0,33 ở n=100). real_pair không nhiễu reward khôi phục hướng chính xác tuyệt đối (hiệu reward triệt tiêu offset và bằng w·hiệu x) — trần thông tin của hai nhãn thật.
- **Chiều và nhiễu nhãn**: d=2/8/32 tại n=1600, one_bit shortfall 0,013/0,110/0,414 so two_bit 0,004/0,011/0,081 — chi phí chiều đánh one-bit nặng hơn. Lật bit 10% làm two_bit tệ 5,3x (0,011->0,060, nhãn preference sai phá tính chính xác tuyệt đối) nhưng one_bit lại hơi tốt lên (0,110->0,091, nhiễu đóng vai co rút); lật 30% mọi phương pháp sụp (two_bit 0,284, one_bit 0,669).
- **Overoptimization và Copeland**: selector thừa cân beta đặc trưng hack (chất lượng thật phạt quadratically khi u·x>1): beta=2 chất lượng k=4/16/64/256 là 0,311/0,455/0,277/-0,003 — Best-of-k quay đầu âm khi k lớn, trong khi beta=0 tăng đơn điệu 1,007->2,801 gần trần dạng đóng. Copeland round-robin lấy mẫu từng cặp cứu một phần ở k=256 (-0,079 argmax -> 0,033) nhờ nhiễu so sánh hồi quy cực trị, nhưng giới hạn slate k0=8/4 không giúp nhất quán (-0,037/-0,020) vì slate lọc bằng chính điểm đã hack — slate chỉ giới hạn được thứ selector chưa xếp hạng cao, không sửa được xếp hạng sai ở đỉnh.

Giới hạn: đồ chơi tuyến tính Gaussian, không tái lập thuật toán/độ phức tạp chính xác của paper; xây dựng one_bit ở đây là bản đơn giản hóa (bit tuyên bố thắng mẫu không nhãn) nên kết quả âm so absolute là về đồ chơi này, không bác bỏ paper. 26 test mới: E[max] dạng đóng/giá trị biết/đơn điệu lõm, tỉ lệ hòa dạng đóng đối chiếu Monte Carlo, chất lượng BoK dạng đóng đối chiếu MC + trực giao=0, bất biến offset, real_pair chính xác/nhiễu, nhãn two_bit không bao giờ sai + đếm cặp khớp tỉ lệ hòa, offset khổng lồ giết one_bit không giết two_bit, lật nhãn, Copeland tôn slate/cường tín hiệu=argmax, overoptimization quay đầu theo k, pass-rate oracle>ngẫu nhiên=0,5. Tổng 1.234 test pass (1.212 unittest + 22 pytest-style).



## v0.77.0 — Draft the Gap: draft head nghe draw của sampler, thắng paired mà thua phân phối (mô phỏng arXiv:2612.26392)

Tái sử dụng ước lượng sạch khi tăng tốc diffusion thiếu phản ứng của denoiser với chính draw nhiễu sampler đã tiêm; Draft Head của paper học tổ hợp tuyến tính có trọng số của các ước lượng sạch đã cache, dùng draw của sampler làm đầu vào. Tác giả báo conditional energy distance giảm 42,9% so draw độc lập (DDPM), thắng head không-draw 122/128 tiền tố lớp chưa thấy (DiT-XL/2), và nhấn mạnh paired error một mình không đủ chứng minh cải thiện phân phối. Bản mô phỏng dựng đồ chơi 1D có oracle dạng đóng, không tái lập kiến trúc/huấn luyện của paper: dữ liệu là hỗn hợp hai Gaussian ±m (m=0, s0=1 thoái hóa Gaussian đơn), denoiser tối ưu E[x0|x] tính chính xác bằng posterior; một bước sampler cache h=D(x_prev, sigma_prev), tiêm draw z mà sampler tự biết, x_next=h+sigma_next·z, đích y=D(x_next, sigma_next). Sáu bộ dự đoán không gọi thêm denoiser: reuse (lấy nguyên h), no_draw (hồi quy [1,h]), draft ([1,h,z]), draft_old (thêm h_old hai bước trước), draft_quad (thêm h·z, z²−1), draft_tanh ([1,u,tanh(u)] với u=x_next); đối chứng draft+indep cho draft draw độc lập thay draw thật. Đo paired MSE, tỉ lệ phương sai, energy distance 1D chính xác qua CDF và energy có điều kiện theo bin phân vị của h.

```python
from algo_playground.draft_gap import Scene, evaluate
evaluate(Scene(), "no_draw").mse   # 0,2968 — head mù trước draw
evaluate(Scene(), "draft").mse     # 0,0853 — nghe draw thật
evaluate(Scene(), "draft", indep_draw=True).mse  # 0,4874 — draw độc lập
evaluate(Scene(0.0, 1.0), "draft").mse           # ~0 — Gaussian dạng đóng
```

### Benchmark (tái lập: `python benchmarks/bench_draft_gap.py`, ~5 giây)

- **Gaussian đơn là oracle sạch**: y=(h+sigma_next·z)/(1+sigma_next²) tuyến tính chính xác nên draft khôi phục tuyệt đối (MSE ~0, hệ số học được [0, 0,671, 0,470] khớp dạng đóng), còn MSE dạng đóng reuse/no_draw/indep là 0,2748/0,2207/0,4414 — indep đúng 2× no_draw vì dư sigma_next(z−z')/(1+sigma_next²) gấp đôi phương sai dư của head không-draw. Hệ số h tối ưu của no_draw trùng hệ số h của draft: head không-draw không sai thang, nó chỉ thiếu đúng số hạng draw.
- **Hỗn hợp hai mode (m=1,5, sigma_prev=1, sigma_next=0,7)**: paired MSE reuse 0,3033, no_draw 0,2968, draft 0,0853 (giảm 71% so no_draw), draft+indep vọt 0,4874 — tệ hơn cả reuse, đúng cơ chế paper mô tả: lợi thế nằm ở việc nghe *chính* draw đã tiêm, không phải ở thêm một đầu vào nhiễu bất kỳ. Thêm h_old (hệ số học được 0,004) hay đặc trưng bậc hai không mua thêm gì (0,0853/0,0852): trong đồ chơi này h đã là thống kê đủ của quá khứ, thông tin thiếu duy nhất là z.
- **Kết quả âm trung tâm — thắng paired, thua phân phối vô điều kiện**: energy distance draft 0,0233 thua reuse 0,0019 tới 12× và thua no_draw 0,0096, dù paired MSE thắng 3,5×. Tổ hợp tuyến tính của h và z lấp thung lũng giữa hai mode (đầu ra khuếch tán Gaussian quanh vùng dữ liệu không có), trong khi h của reuse giữ nguyên hình hai mode. Nhưng energy có điều kiện theo 8 bin của h thì draft thắng rõ: 0,0672 so reuse 0,1385 và no_draw 0,1477. Đây là phiên bản đo được của cảnh báo trong paper: chọn thước đo quyết định kết luận, và thước đo vô điều kiện thưởng cho việc giữ hình dạng biên kể cả khi sai từng mẫu.
- **Energy có điều kiện theo h mù trước draw độc lập**: condE draft 0,0672 so draft+indep 0,0682 gần như bằng nhau, vì z độc lập với h nên phân phối pred|h giống hệt dù draw thật hay độc lập — chỉ paired MSE (0,0853 so 0,4874) mới phân biệt được cơ chế. Ai báo cáo cải thiện conditional energy so draw độc lập phải điều kiện hóa trên thứ chứa thông tin về draw, hoặc draw của họ không độc lập với tiền tố; trong đồ chơi này hai thước đo trả lời hai câu hỏi khác nhau và cần cả hai.
- **Độ mịn điều kiện lật thứ hạng reuse**: condE theo 2/4/8/16 bin của h là reuse 0,0083/0,0677/0,1385/0,1958 so draft 0,0405/0,0578/0,0672/0,0729 — điều kiện thô (chỉ dấu của h) reuse thắng vì hình hai mode trong mỗi nửa vẫn đúng, điều kiện càng mịn càng lộ việc reuse không phản ứng với draw. Số bin là một núm vặn kết luận nữa.
- **Gap càng lớn draft càng đáng**: sigma_next=0,1/0,3/0,7/1,2/2,0 tỉ lệ MSE draft/no_draw là 0,032/0,194/0,287/0,156/0,051; reuse sụp theo gap (0,0095→1,2833) trong khi draft MSE đỉnh ở sigma_next=1,2 (0,0950) rồi giảm vì denoiser ở nhiễu lớn tự co về 0. Độ tách mode: m=0,5 draft đã gần chính xác (0,0004), m=1,5 là điểm khó nhất cho head tuyến tính (0,0853), m=2,5 dễ lại một phần (0,0632) vì mode tách hẳn thì dấu của u quyết định gần hết.
- **Sửa phân phối chỉ đúng khi dư đúng hình**: đẳng thức Var(y)=Var(pred)+MSE dư (OLS có intercept, test kiểm chứng chính xác) buộc bộ dự đoán paired-tối ưu hẹp hơn đích. Gaussian no_draw cộng nhiễu dư khôi phục phân phối gần tuyệt đối (energy 0,0187→0,0002) với giá paired MSE gấp đôi (0,2175→0,4414). Nhưng draft hỗn hợp cộng nhiễu dư hại cả hai (MSE 0,0853→0,1724, energy 0,0233→0,0304) vì lỗi của nó là hình dạng đã quá khuếch tán chứ không phải thiếu phương sai; phóng thang khớp phương sai chỉ cứu nhẹ energy (0,0217) với giá paired nhỏ (0,0863). Head tanh [1,u,tanh(u)] cứu cả hai mặt (MSE 0,0071, energy 0,0033, condE 0,0073) — nhưng phải ghi rõ giới hạn đồ chơi: denoiser hỗn hợp hai thành phần có dạng chính xác a·u+b·tanh(c·u) (test kiểm chứng), nên head tanh ở đây gần như oracle có sẵn dạng hàm đúng; bài học chuyển giao được chỉ là "head phải giữ được phi tuyến hình dạng", không phải "tanh là đáp án".
- **Chi phí huấn luyện khấu hao nhanh**: draft MSE theo n_train=20/50/200/1000/4000/20000 là 0,1336/0,1009/0,0873/0,0860/0,0853/0,0853 — 200 quỹ đạo đã lấy gần hết lợi ích vì chỉ có 3 hệ số; huấn luyện 4.000 lần gọi hòa vốn sau 4.000 quỹ đạo ở 1 gap/quỹ đạo, 400 quỹ đạo ở 10 gap/quỹ đạo. Head tuyến tính rẻ huấn luyện là một phần của lập luận paper, và ở đây nó đúng.

Giới hạn: đồ chơi 1D một bước, x_next=h+sigma_next·z là bước sampler rút gọn không phải lịch trình diffusion đầy đủ, không tái lập kiến trúc Draft Head/huấn luyện của paper; head tanh gần-oracle do dạng hàm denoiser hỗn hợp. 28 test mới: denoiser Gaussian dạng đóng/đối xứng/sigma→0/dạng a·u+b·tanh(c·u), hệ số draft chính xác khôi phục y tuyệt đối, MSE dạng đóng reuse/no_draw/indep đối chiếu Monte Carlo, indep=2×no_draw, draft thắng paired + indep giết lợi thế, h_old/quad không thêm thông tin, tanh giữ mode, thắng paired thua energy vô điều kiện, condE mù trước draw độc lập, energy distance khớp brute-force, đẳng thức co phương sai, phóng thang/stochastic hai chiều, bin mịn phạt reuse, khấu hao. Tổng 1.262 test pass (1.240 unittest + 22 pytest-style).


## v0.78.0 — Blurring diffusion: sampler tổ tiên hụt phương sai dạng đóng, thêm bước không cứu (mô phỏng arXiv:2612.25401)

Trong blurring diffusion, sampler tổ tiên thay ảnh sạch bằng kỳ vọng hậu nghiệm của denoiser rồi cộng nhiễu tươi; paper chỉ ra denoiser hoàn hảo vẫn hụt phương sai, phần hụt mỗi tần số DCT là dạng đóng W_i(t)=P_i·sigma_t²/(alpha²P_i+sigma_t²), cộng c_i²W_i vào phương sai bước thì chuyển đổi ngược chính xác mọi lưới thời gian, 0 gọi mạng/huấn luyện/tham số thêm, ngoài mô hình là cận trên (nhận định tác giả, chưa tái lập trên ảnh thật). Bản mô phỏng dựng đồ chơi phổ 32 tần số độc lập có oracle dạng đóng, không tái lập kiến trúc của paper: X_i~N(0,P_i), P_i=1/(1+(i/4)²), Y_t=a_i(t)X_i+sigma_t·Z với a_i(t)=exp(-t(i/6)²) (tần số cao mờ trước), sigma_t=0,4t; denoiser hoàn hảo g=aP/(a²P+sigma²), phương sai hậu nghiệm W=P·sigma²/(a²P+sigma²), W/P=1/(1+SNR). Truyền phương sai giải tích qua lưới bất kỳ, đối chiếu Monte Carlo, phá giả thiết bằng phổ sai/denoiser co rút/mode tương quan/prior hỗn hợp.

```python
from algo_playground.blur_variance import Scene, total_deficit, uniform_grid
total_deficit(Scene(), uniform_grid(10))                 # 3,1976 — hụt 50,9%
total_deficit(Scene(), uniform_grid(10), correction=1.0) # ~0 — sửa a²W chính xác
total_deficit(Scene(), uniform_grid(400))                # 3,1754 — thêm bước không cứu
```

### Benchmark (tái lập: `python benchmarks/bench_blur_variance.py`, ~6 giây)

- **Thâm hụt là cấu trúc, không phải lỗi rời rạc hóa**: tổng phương sai thật 6,2780; sampler ngây thơ hụt 3,0006 (47,8%) ở N=1, 2,9153 ở N=2, 3,1976 (50,9%) ở N=10, 3,3308 (53,1%) ở N=20 và 3,1754 (50,6%) ở N=400 — thêm bước không những không cứu mà còn hụt hơn một bước ở lưới trung gian, vì mỗi bước lại cắm kỳ vọng hậu nghiệm và vứt W của bước đó (đệ quy dạng đóng D_s=a_s²W_t+(a_s·g_t)²D_t, test khớp truyền phương sai tới 1e-12). Lưới dồn bước gần t=0 giúp một phần (N=10, p=3 hụt 2,7927 so p=0,5 là 3,5797) nhưng không xóa được. Bản sửa cộng a_s²W_t hụt ~1e-16 trên mọi lưới thử (N=1..100, lưới lũy thừa, lưới bất quy tắc) đúng như paper khẳng định trong mô hình Gaussian độc lập; hệ số sửa tuyến tính tuyệt đối: correction=c để lại đúng (1-c) phần hụt.
- **Thâm hụt nằm ở tần số thấp-trung, không phải nơi mờ nhất**: theo dải tần số N=10, hụt 1,3815 (i=0-3), 0,8140 (4-7), 0,6068 (8-15), 0,3954 (16-31). Tần số cao a(1)~0 nên W/P=1,000 (mất hết thông tin) nhưng P nhỏ nên đóng góp tuyệt đối ít; tần số 0 không bị mờ (a=1) vẫn W/P=0,138 vì nhiễu sigma. Không nhiễu (sigma_max=0) thì hụt đúng 0: mờ thuần túy khả nghịch, thủ phạm là nhiễu cộng cắm kỳ vọng.
- **Điểm khởi đầu sai thì sửa không xóa ngay**: bắt đầu từ nhiễu thuần (thiếu a_T²P của biên thật) bản sửa còn hụt 2,4819 ở N=1, 1,4676 ở N=5, 0,2357 ở N=20, 0,0086 ở N=50 — tính chính xác của paper giả thiết biên đầu đúng, và lưới mịn ở đây mới có ích (khác hẳn thâm hụt cấu trúc ở trên).
- **W sai thì nhẹ, gain sai thì bị khuếch đại phản hồi**: chỉ hạng tử sửa dùng phổ sai P_hat=cP (gain vẫn đúng) hụt +1,1950/+0,6082/+0,1976 ở c=0,25/0,5/0,8 và thừa -0,1994/-0,6265/-1,2805 ở c=1,25/2/4 — đơn điệu, bị chặn. Nhưng denoiser cũng dùng phổ sai (gain sai theo) thì c=0,5 hụt +3,0259 và c=2 thừa -4,6873, gấp ~5-7 lần, vì gain sai nhân vào trạng thái mỗi bước và tự khuếch đại. Denoiser co rút kappa=0,9 (quá mượt) hụt +3,8121 dù đã sửa; kappa=1,02 thừa -1,5508, kappa=1,05 thừa -4,8268 — phóng đại nhẹ còn nguy hiểm hơn co rút vì vòng phản hồi (a_s·kappa·g)²>1 ở một số tần số. eta<1 (bớt nhiễu tươi kiểu DDIM) phá tính chính xác: eta=0,5 hụt +1,6111, eta=0 hụt +2,1482.
- **Giá paired của phân phối đúng**: Monte Carlo N=5, phương sai tổng ngây thơ 3,2309 so sửa 6,2466 (thật 6,2780), nhưng paired MSE/tần số so X thật là 0,1482 so 0,2431 — mẫu đúng phân phối xa từng mẫu thật hơn ước lượng trung bình, đúng cảnh báo paired-vs-phân phối của v0.77.0 nhìn từ phía ngược lại.
- **Ngoài mô hình, sửa đường chéo/hằng số chỉ khớp moment**: hai mode tương quan rho=0,9 (a1=0,9, a2=0,3, sigma=0,4) hiệp phương sai hậu nghiệm ngoài đường chéo 0,1256 (tương quan hậu nghiệm 0,61) mà sửa độc lập từng mode bỏ sót hoàn toàn dù khớp phương sai biên; rho=0,5 bỏ sót 0,0571. Prior hỗn hợp ±1,5: W(y) biến thiên 0,8633 tại y=0 (giữa hai mode) xuống 0,1416 tại y=2, E[W]=0,1940, sd(W)=0,1395; sửa hằng số E[W] khớp phương sai biên chính xác (2,5000) nhưng kurtosis 1,484 so thật 1,380 và Wasserstein-1 0,0643 — khớp một moment không phải khớp phân phối, và sửa đúng phải là W(y) theo quan sát.

Giới hạn: đồ chơi phổ Gaussian độc lập một chiều mỗi tần số, lịch mờ/nhiễu tự chọn, không tái lập kiến trúc/huấn luyện/ảnh thật của paper; nhận định "cận trên ngoài mô hình" của tác giả ở đây chỉ kiểm chứng được ở dạng sửa đường chéo/hằng số khớp moment biên. 23 test mới: W/P=1/(1+SNR), phân rã phương sai, không nhiễu không hụt, mờ hết W=P, một bước hụt=sum W, sửa chính xác mọi lưới, thêm bước không cứu, đệ quy thâm hụt, tuyến tính hệ số sửa, lưới lũy thừa, khởi đầu nhiễu thuần, eta phá chính xác, Monte Carlo khớp giải tích, giá paired, W sai nhẹ/gain sai khuếch đại, shrink hai chiều, rho=0 đường chéo, sửa đường chéo hụt hiệp phương sai, W(y) hỗn hợp, sửa hằng số khớp var không khớp hình, luật phương sai toàn phần, Wasserstein dương. Tổng 1.285 test pass (1.263 unittest + 22 pytest-style).

## v0.79.0 — TideCache: quay lại pha RoPE cho KV cache khi chèn/xóa token (mô phỏng arXiv:2612.26137)

Cache KV chuẩn giả thiết append-only: key đã cache mang pha rotary (RoPE) của vị trí tuyệt đối lúc ghi, nên chèn/xóa token giữa chuỗi (diffusion LM, infilling, iterative editing) làm pha của mọi token phía sau thành sai. TideCache sửa vị trí chính xác bằng cách quay lại pha từng key cache tới chỉ số mới, cộng sửa nội dung làm mới biểu diễn trôi do ngữ cảnh hai chiều thay đổi, không huấn luyện; tác giả báo cắt FLOPs sinh tối đa 8,5x trong vòng 1,2 điểm so tính lại toàn bộ ở code infilling, giảm FLOPs pha chỉnh sửa 3,5–4,2x giá tối đa 1,1 điểm ở iterative editing (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng dựng attention một đầu RoPE dim 32 (base 10.000), biểu diễn h_i = x_i + gamma·mean ngữ cảnh hai chiều bán kính R, chuỗi 64 token, sửa bằng chèn/xóa tại p; so stale (cache nguyên trạng), rephase (chỉ quay lại pha), rephase+refresh một phần token, và oracle tính lại toàn bộ.

```python
from algo_playground.tide_cache import Scene, apply_edit, make_insert
sc = Scene(gamma=0.5)
e = make_insert(sc, 32, 4)
apply_edit(sc, e, "stale")["out_rms"]    # 0,0988
apply_edit(sc, e, "rephase")["out_rms"]  # 0,0109 — sàn trôi nội dung
apply_edit(sc, e, "rephase", refresh_frac=0.15)["out_rms"]  # ~1e-16
```

### Benchmark (tái lập: `python benchmarks/bench_tide_cache.py`, ~20 giây)

- **Sửa vị trí là đẳng thức, không phải xấp xỉ**: hợp thành R_{p+Δ}·R_p^T khớp quay trực tiếp tới 1e-12 (test), nên khi nội dung tiền-RoPE cố định (gamma=0) rephase khôi phục output chính xác tuyệt đối (~1e-16) với mọi độ chèn m=1..12 và cả xóa token, trong khi stale sai out 0,044 (m=1) tới 0,083–0,089 (m≥3). Chi phí quay 2d/token so chiếu lại 3d²/token: chèn 4 token giữa chuỗi 64 rẻ hơn tính lại toàn bộ 14,6x FLOPs trong mô hình đếm này (m=1: 39,0x; m=12: 6,0x, token mới vẫn phải chiếu). Lỗi còn lại sau rephase thuần là trôi nội dung, đúng phân rã paper mô tả.
- **Lỗi stale không đơn điệu theo độ dịch — aliasing 2π**: lỗi pha từng cặp là dạng đóng 2|sin(Δθ_j/2)|·|k_j| (test khớp số học). Cặp tần số cao nhất θ=1 đỉnh tại Δ=3 (|sin|=0,997, lỗi 1,995) và hõm tại Δ=6 (0,141, lỗi 0,282) vì 6 rad gần 2π; tổng hợp nhiều cặp làm hõm mờ đi ở mức output (stale m=6 là 0,085 so m=3 là 0,083) nhưng từng cặp thì sắc. Base RoPE lớn co mọi θ nên stale nhẹ hơn (key_rms m=4: base 500 là 0,524, 10.000 là 0,426, 500.000 là 0,356) — đổi lại độ phân biệt vị trí tương đối cũng co theo, cache "đỡ sai" vì vị trí vốn ít được mã hóa hơn.
- **Trôi nội dung có hỗ trợ hữu hạn, refresh đúng chỗ là chính xác**: với ngữ cảnh bán kính R=4, trôi chỉ chạm đúng 2R=8 token quanh điểm sửa ở cả hai phía (test: ngoài [p−R, p+m+R) trôi đúng 0,0; token trước điểm sửa cũng trôi vì ngữ cảnh hai chiều nhìn thấy token mới). Sàn rephase gamma=0,5 là out 0,0109 (gamma 0,25/1/2: 0,0052/0,0247/0,0651, gần tuyến tính), xóa 4 token sàn 0,0167. Refresh xếp theo độ trôi thật: f=0,05 còn 0,00921, f=0,10 còn 0,00433, f=0,15 chính xác tuyệt đối ở FLOPs rẻ hơn full 4,64x; xếp theo gần điểm sửa (không cần biết trôi) f=0,10 là 0,00765, f=0,20 chính xác; refresh ngẫu nhiên f=0,20 vẫn 0,01260 — gần như không cứu, vì 8 token trôi nằm gọn một chỗ. Nhưng nếu ngữ cảnh toàn cục (R=64, mọi token trôi) refresh 25% theo trôi chỉ kéo 0,0113 xuống 0,0084: tính cục bộ của trôi là điều kiện để sửa nội dung chọn lọc có tác dụng, và R=16 đã ở giữa (0,0123 → 0,0063).
- **Vị trí sửa quyết định thiệt hại stale**: sửa tại p=0 stale out 0,1519, p=16 là 0,1291, p=32 là 0,0988, p=48 là 0,0759, append cuối chuỗi p=64 stale = rephase = 0,0060 (không token nào dịch, chỉ còn trôi) — đúng lý do cache append-only của LM tự hồi quy không gặp vấn đề này. V không mang RoPE nên lỗi V của stale bằng hệt rephase (0,0320) trong khi key stale 0,4554 so rephase 0,0375: toàn bộ lợi thế rephase nằm ở key.
- **Rephase tại chỗ trên cache lượng tử hóa tích lũy lỗi thảm**: float thuần quay 200 lần lỗi 6,9e-15, nhưng cache lưu key lượng tử 8-bit và ghi lại bản lượng tử sau mỗi lần quay thì lỗi 0,0096 (1 lần) → 0,0473 (10) → 0,2172 (50) → 0,7442 (200), vì mỗi lần quay trộn tọa độ rồi làm tròn lại; giữ master float và lượng tử hóa từ master theo tổng độ dịch thì lỗi đứng ~0,013 mọi số lần. Hệ quả thực tế cho iterative editing nhiều vòng: rephase phải áp lên bản gốc độ chính xác cao (hoặc lưu key tiền-RoPE rồi quay khi dùng), không quay đi quay lại trên bản đã nén.
- **Ước lượng độ dịch sai thì rephase vô ích hoặc hại**: Δ thật=1, Δ_hat=0 hoặc 2 cho key_rms đúng bằng stale 0,1670 (sai một vị trí theo either hướng), Δ_hat=−1 vọt 0,3055 tệ hơn không sửa — rephase chỉ tốt khi biết chính xác Δ, may là Δ là thứ duy nhất hệ thống biết chắc khi tự chèn/xóa.

Giới hạn: attention một đầu, biểu diễn trôi tuyến tính theo trung bình ngữ cảnh cục bộ tự chọn, không tái lập kiến trúc/huấn luyện/số liệu infilling của paper; mô hình FLOPs chỉ đếm chiếu QKV so quay pha, chưa gồm MLP/attention. 25 test mới: theta chuẩn/dim lẻ bị từ chối, hợp thành quay 1e-12, Δ=0 đồng nhất, bảo toàn chuẩn, lỗi pha dạng đóng, aliasing đỉnh/hõm, bất biến vị trí tương đối, rephase chính xác gamma=0 (chèn/xóa), stale sai, append chính xác, sửa đầu chuỗi tệ nhất, V không pha, sàn trôi theo gamma, Δ_hat sai hai chiều, full=oracle, rephase rẻ hơn full >10x, hỗ trợ trôi hữu hạn đúng 2R, refresh trôi chạm chính xác, drift<near<random, ngữ cảnh toàn cục phá refresh, rephase lặp float/lượng tử/master. Tổng 1.310 test pass (1.288 unittest + 22 pytest-style).


## v0.80.0 — IQP Born machine đã huấn luyện thì lấy mẫu cổ điển được (mô phỏng arXiv:2612.25784)

Mạch IQP H^n D H^n |0> với pha Phi(s) = sum_i theta_i s_i + sum_{i<j} theta_ij s_i s_j sinh phân phối Born p_Q; paper đề xuất sampler cổ điển dạng đóng chỉ đọc tham số đã huấn luyện: rút dấu z in {+-1}^n đều, h_i(z) = theta_i + sum_j theta_ij z_j, rút từng bit độc lập Pr(x_i=1|z) = sin^2 h_i(z). Moment parity mu(S) = E[(-1)^{sum_{i in S} x_i}] hai phía chỉ khác nhau qua coupling nội bộ S: marginal 1-bit khớp chính xác, cặp {i,j} lệch đúng mu_Q·sin^2(2 theta_ij), nói chung |mu_Q(S) − mu_C(S)| <= 4 sum_{i<j in S} theta_ij^2; coupling dày cỡ n^-1/2 thì MMD^2 suy giảm n^-2 nhưng parity toàn cục vẫn phân biệt được. Tác giả báo MMD^2 1e-7–4e-6 trên 4 model công khai 484–1.000 qubit, coupling RMS c/sqrt(n) c ≈ 0,3–0,8 (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng liệt kê chính xác hai phân phối ở n <= 12 (FWHT phía lượng tử, hỗn hợp trên z phía cổ điển), moment tập nhỏ bằng khai triển dấu ở n tới 128, đối chứng sampler độc lập, co coupling alpha, coupling thưa mạnh và có cấu trúc.

```python
from algo_playground.iqp_born import make_model, pair_mmd2, parity_moment_quantum, parity_moment_classical
m = make_model(64, 0.5, seed=2)      # coupling RMS ~0,5/sqrt(64)
pair_mmd2(m)                          # ~5e-05, suy giảm ~n^-2
m10 = make_model(10, 0.5, seed=1)
parity_moment_quantum(m10, range(10))   # 0,1728
parity_moment_classical(m10, range(10)) # -0,0039 — parity toàn cục bị giết
```

### Benchmark (tái lập: `python benchmarks/bench_iqp_born.py`, ~23 giây)

- **Đẳng thức là đẳng thức, cận gần chặt ở coupling nhỏ**: lệch marginal 1-bit tối đa 2,2e-16 và lỗi đẳng thức cặp 2,6e-16 trên mọi cặp (n=10, c=0,3–1,5; n=12 c=0,5). Cận 4·sum theta_ij^2 không vi phạm ở bất kỳ tập S nào trong 2^n tập, và tỉ lệ |gap|/cận lớn nhất đạt 0,830 (c=0,3) / 0,614 (c=0,5) / 0,341 (c=0,8) / 0,095 (c=1,5), luôn tại một cặp — cận lỏng dần khi coupling lớn vì sin^2 bão hòa còn cận tăng bậc hai. Không coupling thì hai phân phối trùng tuyệt đối (test TV < 1e-12).
- **Marginal nhỏ khớp dần, phân phối chung thì không (ở n nhỏ)**: n=10 TV toàn cục 0,2024 (c=0,3) tới 0,3617 (c=1,5), trong khi TV marginal tối đa theo cỡ tập k=1/2/3/4 là 0 / 0,0574 / 0,0754 / 0,1001 ở c=0,3 và 0 / 0,1028 / 0,1286 / 0,1623 ở c=0,5 — sampler đúng ở từng bit, sai dần theo bậc tương quan, đúng cấu trúc paper mô tả. Sampler độc lập bỏ coupling tệ hơn hẳn (TV 0,2594–0,9584 cùng dãy c): trường cục bộ h_i(z) mang gần hết tương quan, chỉ thiếu coupling nội bộ tập đo.
- **MMD^2 suy giảm n^-2 đúng thang paper**: pair-MMD^2 (trung bình bình phương lệch moment trên mọi cặp, kernel parity chuẩn hóa theo bậc) trung bình 3 seed: c=0,5 cho 1,077e-03 (n=16) → 2,280e-04 (32) → 5,416e-05 (64) → 1,369e-05 (128), dốc log-log −2,10; c=0,3 dốc −2,11, c=0,8 dốc −2,24 (c lớn hơn không đơn điệu tệ hơn vì mu_Q cặp tự co khi trường mạnh). Triple-MMD^2 cùng bậc độ lớn, lớn hơn pair ~1,3–1,6 lần (n=8: 2,122e-02 so 1,631e-02; n=24: 7,796e-04 so 4,726e-04) — bậc cao không sụp nhanh hơn, chúng chỉ bị kernel chuẩn hóa theo bậc đè xuống.
- **Parity toàn cục là lỗ hổng thật, và nó phụ thuộc theta**: mu_Q(toàn cục) = prod_i cos(2 theta_i) dạng đóng (test), còn mu_C bị giết về ~0 ở mọi chế độ thử: n=10 c=0,5 theta_sd=0,3 cho 0,1728 so −0,0039; theta_sd=0 thì mu_Q = 1,0000 chính xác (parity luôn chẵn) so mu_C 0,0067, TV vọt 0,5776 dù pair-MMD^2 chỉ 4,886e-03; theta_sd=0,6 thì mu_Q tự chết (0,0000) và lỗ hổng biến mất. Theo n (theta_sd=0,3): mu_Q 0,208 (n=8) → 0,147 (12) → 0,108 (16) → 0,026 (20), số mẫu cần để phân biệt qua parity ~23 → 47 → 85 → 1.493 — lỗ hổng đóng lại theo n vì prod cos(2 theta_i) co hàm mũ, trừ khi theta_i cũng co theo n. Đây là phía ngược của tuyên bố paper: "sample được ở độ chính xác huấn luyện" đúng cho thống kê bậc thấp mà huấn luyện nhìn thấy, không đúng cho parity toàn cục ở n vừa.
- **Co coupling alpha đổi chính xác lấy TV**: nhân coupling trong h_i với alpha=0,9 giảm TV 0,3089 → 0,3013 và lệch cặp tối đa 0,2055 → 0,1466, nhưng phá chính xác 1-bit (lệch tối đa 0,0708); alpha=0,8 TV 0,3061 lệch 1-bit 0,1399; alpha>1 tệ cả hai phía. Sampler của paper là điểm duy nhất giữ marginal 1-bit chính xác, không phải điểm tối ưu TV.
- **Ngoài chế độ paper, marginal cặp có thể nói dối**: coupling thưa mạnh strength=0,7 (mỗi cạnh +-0,7, không co theo n) cho pair TV tối đa chỉ 0,0021 — trông như khớp hoàn hảo — trong khi TV toàn cục 0,2679 và cận moment toàn cục 29,4 (vô nghĩa khi >2); strength=0,3/1,2 pair TV 0,0803/0,0819, TV 0,3442/0,3419. Coupling có cấu trúc cùng RMS (ferro/rank-1/random, n=12): TV 0,1337/0,1368/0,2742 dù pair-MMD^2 gần bằng nhau (~1,05–1,13e-03) — cấu trúc coherent dễ sample hơn coupling ngẫu nhiên ở cùng RMS, và MMD bậc hai không nhìn thấy khác biệt TV gấp đôi đó.
- **Chi phí phát hiện bằng thống kê cặp tăng theo n**: lệch cặp tối đa c=0,5 là 0,2069 (n=16, ~23 mẫu) → 0,0934 (32, ~115) → 0,0549 (64, ~332) → 0,0392 (128, ~652), trung bình 0,0172 → 0,0020 — ở thang 484–1.000 qubit của paper, phân biệt bằng moment cặp cần lượng mẫu lớn đúng như MMD^2 1e-7–4e-6 gợi ý, trong khi parity toàn cục (nếu theta không giết nó) rẻ hơn nhiều bậc. Monte Carlo 40.000 mẫu khớp phân phối chính xác (parity −0,0029 so −0,0039, P(x0=1) 0,2842 so 0,2861).

Giới hạn: model ngẫu nhiên tự chọn (theta_i Gaussian, coupling dày/thưa tự dựng), không phải tham số đã huấn luyện thật; MMD^2 ở đây là kernel parity chuẩn hóa theo bậc tự định nghĩa, không phải kernel của paper; phân phối chính xác chỉ tới n=12, n lớn chỉ qua moment bậc <=3 và parity toàn cục. 24 test mới: chuẩn hóa phân phối, không coupling trùng tuyệt đối, marginal 1-bit chính xác, đẳng thức cặp, pair dạng đóng nhanh = khai triển dấu, cận mọi tập S, cận gần chặt, moment khai triển = FWHT phân phối, parity toàn cục dạng đóng/bị giết/theta=0 bằng 1, TV marginal tăng theo k, baseline độc lập tệ hơn, pair-MMD^2 suy giảm dốc trong (−2,8; −1,5), triple cùng bậc, RMS coupling co 1/sqrt(n), alpha phá chính xác 1-bit nhưng giảm TV, thưa mạnh marginal cặp nói dối, Monte Carlo khớp marginal/parity, trường cục bộ/pha, coupling mạnh TV lớn, mã Gray parity n=14. Tổng 1.334 test pass (1.312 unittest + 22 pytest-style).

## v0.81.0 — Phân rã likelihood: format, confidence, bias, knowledge (mô phỏng arXiv:2612.25787)

NLL của đáp án đúng tách chính xác thành bốn hạng tử: −log p(y) = −log p(C) + [log q_tau(y) − log q_1(y)] + [log q_{tau,b}(y) − log q_tau(y)] − log q_{tau,b}(y), trong đó C là tập token lựa chọn hợp lệ, q_1 là p giới hạn trên C rồi chuẩn hóa lại, q_tau(i) ∝ q_1(i)^(1/tau) và q_{tau,b}(i) ∝ q_tau(i)·exp(b_i). Tác giả báo format chiếm 49–59% likelihood ở response đầu trên 15 model mở 7B–70B, base model thắng expert cognitive model 28/33 domain theo knowledge nhưng thua theo raw NLL, Tülu 3 DPO thắng 8 domain raw nhưng 21 sau tách knowledge (số liệu tác giả công bố, chưa tự tái lập). Bản mô phỏng dùng vocab đồ chơi K=4 lựa chọn, phân phối đáp án thật h biết trước, model q_1 ∝ g^alpha·exp(bias) với g là niềm tin nền (phần lệch g so với h không gỡ được bằng tau/b), format mass p(C) tiêm riêng; mọi kỳ vọng liệt kê chính xác, hiệu chuẩn fit tau bằng golden-section và b chung bằng gradient descent.

```python
from algo_playground.likelihood_decomp import make_model, raw_nll, knowledge_nll
a = make_model([0.55, 0.25, 0.12, 0.08], format_mass=0.25, alpha=2.0,
               bias_true=[0.6, -0.2, -0.2, -0.2])   # biết giỏi, format tệ
raw_nll(a)        # 2,98 — thua model format sạch
knowledge_nll(a)  # 1,13 — thắng khi tách format/confidence/bias
```

### Benchmark (tái lập: `python benchmarks/bench_likelihood_decomp.py`, ~3 giây)

- **Đẳng thức là telescoping, đúng với mọi (tau, b)**: sai số tối đa 1,8e-15 trên 200 cặp (tau, b) ngẫu nhiên × 4 đáp án. Hệ quả trực tiếp: cách chia confidence/bias/knowledge không duy nhất nếu không cố định giao thức hiệu chuẩn. Với model đã hiệu chuẩn hoàn hảo (q_1 = h, H(h)=1,1319, format mass 0,5, tổng NLL 1,8250): quét tau 0,1→100 đưa knowledge từ 5,3407 (293% tổng) qua 1,1319 tại tau=1 (62%) tới 1,3811 (76%), confidence kỳ vọng âm ở mọi tau≠1 đúng bằng −(CE(h,q_tau)−H(h)) — "knowledge chiếm x% likelihood" vô nghĩa nếu không kèm giao thức chọn tau. Ngược lại model quá tự tin alpha=2 + bias vị trí cho confidence kỳ vọng +0,4359 và bias +0,0265 khi hiệu chuẩn đúng: dấu của hai hạng tử giữa tự nó đã là chẩn đoán.
- **Format nuốt likelihood đúng thang paper**: tỉ trọng format kỳ vọng 8,5% ở p(C)=0,9, 38,0% ở 0,5, 51,5% ở 0,3, 58,7% ở 0,2, 67,0% ở 0,1 — khoảng 49–59% của paper ứng với p(C) ≈ 0,2–0,32 trong đồ chơi này. Format mass không chạm knowledge (chênh 0,0 khi p(C) quét 0,05→0,99) trong khi raw NLL đổi 2,98.
- **Đảo thứ hạng toàn diện trong đồ chơi**: model A biết giỏi (knowledge 1,1328) nhưng format tệ thua raw 2,9815 so 1,2647 của model B biết kém (knowledge 1,2135) format sạch; trên 33 domain ngẫu nhiên cùng cấu trúc, A thắng raw 0/33 và thắng knowledge 33/33 — cùng hướng hiện tượng paper báo (28/33), cực đoan hơn vì đồ chơi tách sạch các yếu tố.
- **Chỉ hiệu chuẩn CHUNG mới tách được kiến thức; bias từng prompt nuốt trọn knowledge**: b tự do cho từng prompt có K tham số cho K lựa chọn, nên ở population nó đưa knowledge về đúng H(h)=1,1319 cho mọi model kể cả g đều (knowledge thật 1,3863) — bias hấp thụ toàn bộ phần kiến thức cần đo. Hiệu chuẩn chung (tau, b dùng chung 40 prompt, alpha=2, bias [0,6;−0,2;−0,2;−0,2] tiêm sẵn) khôi phục tau=2,03, b≈[−0,30;0,10;0,10;0,11] ở population và knowledge 1,1296/1,1153/1,1155 ở n=5/20/100 mẫu mỗi prompt (oracle 1,1143, không hiệu chuẩn 1,2747), trong khi hiệu chuẩn từng prompt trên cùng dữ liệu cho 1,2709/1,1602/1,1267. Một prompt đơn lẻ: thêm bias vào fit tau hại ở n=20 (1,1872 so 1,1659 chỉ-tau) và n=50, chỉ thắng từ n≈200 (1,1381 so 1,1387); bias không prior với một lựa chọn chưa từng xuất hiện cho b=−inf và knowledge vô hạn.
- **tau và b không tách được nếu b tự do**: b_i=(1/tau−1)·log q_1(i) tái tạo đúng phép temper (lệch tối đa 1,1e-16), cộng hằng số vào mọi b_i không đổi gì — nên nhãn "confidence" vs "bias" chỉ tách được nhờ ràng buộc b chung qua prompt còn q_1 thay đổi theo prompt. Hoán vị thứ tự lựa chọn (bias đi theo vị trí, g đi theo nội dung) giữ knowledge nguyên tuyệt đối sau khử bias đúng, raw thì đổi.
- **Dịch chuyển phân phối ăn mòn nhưng không phá hiệu chuẩn**: bias vị trí lật dấu khi đánh giá đưa knowledge hiệu chuẩn cũ 1,1570 (oracle 1,1143, không hiệu chuẩn 1,2996); alpha đổi 2,0→3,5 cho 1,1876 so không hiệu chuẩn 1,7308. Sàn knowledge là H(h)+D_KL(h‖g) chính xác (g=h: 1,1319; g lệch: 1,2135; g đều: 1,3863=log K) và tau→∞ đưa knowledge về log K bất kể model.

Giới hạn: một token đáp án duy nhất (paper xét response nhiều token, format tập trung ở token đầu); h/g/alpha/bias tự tiêm chứ không phải model thật; giao thức hiệu chuẩn chung ở đây tự thiết kế (luân phiên golden-section tau + gradient b) vì abstract không nêu chi tiết fit của paper. 26 test mới: đẳng thức ngẫu nhiên, oracle H+KL, tỉ trọng format, thoái hóa tau=1/b=0, quét tau không duy nhất, dấu confidence hai chiều, bất biến hằng số bias, confounding tau/b, bias tự do nuốt knowledge, đảo thứ hạng cặp + 33 domain, sàn entropy, format không chạm knowledge, fit tau/shared khôi phục tham số population, shared thắng per-prompt n nhỏ, overfit bias theo n, b=−inf khi lựa chọn vắng mặt, shift lật bias, hoán vị lựa chọn, giới hạn tau hai đầu, input không hợp lệ. Tổng 1.360 test pass (1.338 unittest + 22 pytest-style).

## v0.82.0 — Batch greedy weakly modular: curvature cứu bảo đảm 1-1/e (mô phỏng arXiv:2612.22912)

Batch greedy chọn mỗi vòng b món có marginal gain cá nhân lớn nhất cùng lúc (active learning: gán nhãn cả lô rồi mới huấn luyện lại), tối đa hóa hàm tập đơn điệu dưới ràng buộc |S|=k. Ba tham số weakly modular tính CHÍNH XÁC bằng liệt kê (n<=12): gamma = min sum gain cá nhân/joint gain (gamma<1 khi synergy), eta = min joint/sum (eta<1 khi redundancy), alpha = phần gain tối đa một món có thể mất khi tập nền lớn lên (curvature, DP subset-max/min), kèm inverse curvature đo chiều gain tăng. Bảo đảm cổ điển 1-exp(-gamma·eta) không vượt 1-1/e kể cả trên hàm modular nơi batch greedy tối ưu; bảo đảm có curvature (1/alpha)(1-exp(-alpha·gamma·eta)) tiến tới gamma·eta khi alpha->0. Họ hàm: modular, coverage, phủ mềm lõm, cặp redundancy/synergy/hỗn hợp; oracle OPT liệt kê C(n,k), đối chứng greedy tuần tự, ngẫu nhiên chính xác, local swap 1-1, ước lượng tham số từ mẫu. Benchmark `bench_weakly_modular.py` 7 phần (~24 giây).

Số liệu:

- **Curvature cứu đúng chỗ cũ mù**: gamma=eta=1, alpha 0/0,1/0,25/0,5/1 cho bound 1,0000/0,9516/0,8848/0,7869/0,6321 trong khi bound cũ đứng yên 0,6321; modular thật batch=5 một vòng đạt 1,0000 OPT với 12 eval so 50 eval tuần tự. Sàn modular c/món cộng vào coverage hạ alpha 1,0000->0,4285 (c 0->10) và bound leo 0,2212->0,7002 (cũ chỉ 0,5650) trong khi tỉ lệ batch thật chỉ nhích 0,9588->0,9902 — bound phản ứng mạnh hơn hành vi.
- **Nhưng gamma/eta toàn cục rất lỏng**: 4 họ ngẫu nhiên n=12 k=5 (6 seed/họ) bound TB coverage 0,286 / redundancy 0,427 / synergy 0,729 / mixed 0,601, trong khi tỉ lệ batch=5 thật TB 0,955–0,982 và kỳ vọng ngẫu nhiên 0,760–0,867 — bound nằm dưới cả ngẫu nhiên ở mọi họ (paper báo bound kết hợp thắng ngẫu nhiên 50/60 instance active learning nhiễu nhãn >=0,3; đồ chơi này không tái lập được điều đó vì một cặp (L,S) cực đoan kéo gamma/eta sụp). Bound không bị vi phạm lần nào (0/72 lượt batch 1/2/5).
- **Clone redundancy**: 5 clone cùng phủ phần tử trọng số 10, 7 món riêng trọng số 9, k=5: tuần tự 1,0000 OPT, batch=2 còn 0,8046, batch=5 một phát sụp 0,2182 (eta=0,201, alpha=1, bound 0,1818, ngẫu nhiên chính xác 0,7825). Local swap 1-1 cứu trọn về 1,0000 sau 4 swap.
- **Bẫy synergy và alpha mù**: 4 decoy gain 3, cụm 4 món gain 2,9 + bonus cặp 2: mọi cỡ batch đều đạt 0,5085 OPT (tuần tự cũng thua), alpha=0 tuyệt đối (gain chỉ tăng, inverse curvature 2,069) nên curvature không thấy gì; gamma=0,4915 cho bound 0,4915 — gần chặt (lệch 0,017). Thêm decoy 4->8 tỉ lệ batch không đổi, ngẫu nhiên chính xác tụt 0,6090->0,5490. Local swap bất lực: 0 swap có lợi, phải đổi cả cụm.
- **Gamma phải xét |S| tới k, không phải cỡ lô**: giới hạn |S|<=2 cho bẫy synergy cho gamma=0,7436 và "bound" 0,7436 > tỉ lệ thật 0,5085 — sai; |S|<=k=4 mới đúng. Ai cài đặt bảo đảm theo cỡ lô sẽ hứa quá tay.
- **Ước lượng từ mẫu phá bảo đảm**: min trên mẫu luôn lạc quan (gamma_hat>=gamma, eta_hat>=eta, alpha_hat<=alpha). Clones mẫu 200: eta_hat 0,412 so thật 0,201, bound cắm vào 0,3377 > tỉ lệ thật 0,2182; mẫu 20.000 vẫn 0,2216 > 0,2182. Synergy mẫu 200: bound_hat 0,5489 > 0,5085. Bảo đảm chỉ còn là bảo đảm khi tham số tính chính xác hoặc chặn dưới được chứng nhận.

Giới hạn: định nghĩa gamma/eta/alpha ở đây theo abstract + định nghĩa chuẩn của submodularity/supermodularity ratio và curvature (chưa đối chiếu toàn văn; bảo đảm inverse curvature của paper không cài vì abstract không cho công thức); n<=12 để liệt kê chính xác nên gamma/eta toàn cục ở quy mô thật chỉ ước lượng được — chính là điểm yếu đo ở trên; hàm đồ chơi tự dựng, không phải active learning thật. 21 test mới: tham số modular/coverage/synergy/redundancy/mixed/phủ mềm, giới hạn alpha->0, DP curvature và ratios đối chiếu định nghĩa ngây thơ, bound giữ trên 4 họ, clones, bẫy synergy gần chặt, giới hạn |S| theo lô phá bound, ngẫu nhiên thắng bound, sàn modular, local swap hai chiều, mẫu lạc quan + bound cắm sai, đếm vòng/eval, đơn điệu, input không hợp lệ. Tổng 1.381 test pass (1.359 unittest + 22 pytest-style).

## v0.83.0 — Kiểm tra tuần tự k-of-n semi-bandit: thích ứng, không đơn điệu, plug-in đóng băng (mô phỏng arXiv:2612.22510)

Có n test, test i đạt với xác suất p_i chưa biết, chi phí c_i đã biết; mỗi vòng kiểm tra tuần tự tới khi có k test đạt hoặc n-k+1 test trượt thì dừng, tối thiểu chi phí kỳ vọng, lặp T vòng học p_i từ phản hồi semi-bandit (chỉ test đã chạy mới lộ kết quả). Tác giả báo thuật toán đa thức regret Theta-tilde(C·sqrt(nT)) và bài toán không thỏa monotonicity (số liệu/tuyên bố của tác giả, chưa tự tái lập). Bản mô phỏng: DP tối ưu chính xác trên (mask, số đạt) khi biết p (n<=12), thứ tự tĩnh tốt nhất liệt kê hoán vị, sáu heuristic chỉ số, và sáu learner (plug-in trung bình hậu nghiệm Beta, Thompson, epsilon-greedy suy giảm, lạc quan khoảng tin cậy ba mode high/low/both). Regret từng vòng đo chính xác bằng policy evaluation dưới p thật trừ oracle, không nhiễu chi phí lấy mẫu. Benchmark `bench_k_of_n.py` 7 phần (~136 giây).

Số liệu:

- **Thích ứng chỉ có giá ở k giữa**: tĩnh tốt nhất/thích ứng - 1 trung bình theo k=1..7 (n=7, 40 instance) là 0 / 0,0088 / 0,0371 / 0,0681 / 0,0473 / 0,0115 / 0, max 0,170 ở k=4-5. Hai đầu có thứ tự tĩnh tối ưu dạng đóng và test kiểm chứng trên instance ngẫu nhiên: k=1 sắp c_i/p_i tăng dần, k=n sắp c_i/(1-p_i) tăng dần (rẻ + dễ trượt đi trước, fail-fast). Chi phí tối ưu theo k hình bướu: instance cố định V(k) k=1..6 là 1,884 / 5,006 / 7,619 / 7,769 / 5,539 / 2,647 — quyết định khó nhất ở giữa, nơi cả hai phía dừng đều xa.
- **Không đơn điệu theo p, đo được**: tăng p_0 thêm 0,2 làm chi phí tối ưu *tăng* ở 0/200 instance khi k=1, 27/200 (k=2), 77/200 (k=3), 139/200 (k=4), 163/200 (k=5=n) và không bao giờ giảm ở k=n. Ví dụ cụ thể k=n=5: test rẻ p=0,083 đi đầu nhờ fail-fast; tăng p của nó lên 0,383 thì nó bị đẩy khỏi vị trí đầu — "tốt hơn" theo p là tệ hơn theo giá trị thông tin. Đây là lý do lạc quan một chiều kiểu UCB (p cao là tốt) sai chế độ.
- **Cheapest-first thắng mọi heuristic theo p**: n=9, k ngẫu nhiên, tỉ lệ chi phí/tối ưu trung bình cheap 1,166 (max 1,91), info min(p,1-p)/c 1,360, p/c và (1-p)/c cùng ~1,44 (max 12,8 và 5,5), high_p 2,050 (max 20,0). Dừng sớm thưởng chi phí thấp ở mọi chế độ k; p cao chỉ tốt ở một phía của k nên chỉ số một chiều vỡ ở phía còn lại.
- **Plug-in thắng trên instance ngẫu nhiên — khám phá là thuế**: n=6, T=300, regret tích lũy TB theo k=1/3/6: plug-in 12,27/13,42/11,64, Thompson 23,91/24,98/21,88, epsilon 21,21/26,26/25,77, opt-both 19,49/25,20/13,37. Dốc log-log regret plug-in 0,164 so Thompson 0,290 (regret@100/400/1600 plug-in 7,79/9,94/12,29). Lý do: phản hồi semi-bandit giàu — mỗi vòng chạy nhiều test, test cuối thứ tự vẫn có ~527/1600 mẫu — nên chính sách plug-in tự khám phá đủ, khám phá chủ động chỉ trả thêm chi phí. Kết quả âm cho trực giác bandit thường, nơi plug-in tham lam thường thua.
- **Nhưng plug-in đóng băng tuyến tính ở instance bẫy**: A(c=0,8, p=0,8), B(c=1,05, p=1), k=1, oracle 1,01 so B-trước 1,05. A trượt vòng đầu (xác suất 20%) làm p_hat tụt xuống 1/3, B đi trước mãi mãi và luôn đạt nên A không bao giờ được test lại: 18,5% số seed đóng băng, regret muộn đúng 0,04/vòng, tích lũy TB 9,23 ở T=400. Thompson thoát đóng băng (0%, tích lũy 4,89), epsilon suy giảm còn 2,0% đóng băng và tích lũy 9,88 (khám phá ngẫu nhiên đắt), opt-high/opt-both thoát sạch với tích lũy chỉ 0,37, opt-low đóng băng y hệt plug-in (18,5%).
- **Lạc quan phải theo giá trị, không theo một chiều p**: opt-high thảm họa khi k=n (52,92 so plug-in 11,64) và opt-low thảm họa khi k=1 (95,65 so 12,27), nhưng opt-both — dựng chính sách cho cả hai đầu khoảng tin cậy, chọn theo giá trị lạc quan — tự trùng opt-high ở k=1 (19,49) và opt-low ở k=6 (13,37), tức tự chọn chiều lạc quan theo chế độ k. Ở k=3 cả hai đầu đều ~ngang nhau và opt-both không hơn đầu tốt nhất. Bảo hiểm đóng băng của opt-both tốn thuế khám phá trên instance ngẫu nhiên (19,49/25,20/13,37 so plug-in 12,27/13,42/11,64): chọn learner là chọn giữa thuế chắc chắn và rủi ro đóng băng tuyến tính xác suất thấp.

Giới hạn: p_i độc lập giữa các vòng và không đổi theo thời gian; chi phí đã biết chính xác (paper xét chi phí tổng quát hơn); DP plug-in mỗi vòng chỉ khả thi n nhỏ — thuật toán đa thức của paper không cài vì abstract không cho chi tiết; khoảng tin cậy lạc quan là heuristic tự thiết kế (bán kính bonus·sqrt(log t/(mẫu+1))), không phải thuật toán của paper; regret đo kỳ vọng chính xác theo chính sách, không phải chi phí thực hiện từng vòng. 25 test mới: dừng xác định hai phía, DP đối chiếu Monte Carlo 20.000 vòng, policy value = DP, tĩnh đối chiếu liệt kê kết quả, thứ tự tỉ lệ tối ưu k=1/k=n, khoảng cách thích ứng instance cố định + theo k, co giãn chi phí tuyến tính, V(k) hình bướu, không đơn điệu hai chiều + đẩy khỏi vị trí đầu, cheap thắng high_p, regret không âm + đếm chỉ test đã chạy, đóng băng plug-in/opt-low, Thompson/opt-high/opt-both thoát đóng băng, opt-both chọn đầu theo chế độ, epsilon=0 trùng plug-in, plug-in thắng khám phá trên instance ngẫu nhiên, learner biết p regret ~0, slope/cumulative, input không hợp lệ. Tổng 1.406 test pass (1.384 unittest + 22 pytest-style).

## v0.84.0 — Rebase, đừng re-anchor: tái dùng route chính xác khi query trôi (mô phỏng arXiv:2612.23896)

Định tuyến sparse attention long-context: N chunk key đóng băng, điểm s_i(q)=k_i·q, query trôi mỗi bước decode, cần top-k chính xác mà không chấm lại toàn bộ. Bound Cauchy từ anchor đã chấm thật: s_i(q) <= s_i(a)+||k_i||·||q-a||; sắp theo bound, chấm thật từ trên xuống, dừng khi bound kế tiếp dưới điểm thứ k đã chấm — top-k chính xác tuyệt đối. Paper gắn bound từng chunk với một trong vài reference query; chunk được chấm thật thì neo lại tại query hiện tại, reference cũ retire bằng cách rebase bound sang reference mới qua bất đẳng thức tam giác (||q-a|| <= ||a-r||+||q-r||) không chấm lại chunk nào. Tác giả báo Llama-3.1-8B 128K chấm 72/2.048 chunk mỗi bước so 174 re-anchor tốt nhất, routing nhanh 9,6x (số liệu tác giả, chưa tự tái lập). Bản mô phỏng: N=500 chunk, dim 16, top-10, dòng 200 query random walk; oracle brute-force từng bước. Benchmark `bench_rebase_routing.py` 7 phần (~21 giây).

Số liệu:

- **Pool reference thắng re-anchor, và đó là toàn bộ cơ chế**: step trôi 0,2/bước, tổng lần chấm/200 bước: pool 4 reference 7.765 (38,8/bước = 7,8% full scoring), re-anchor theo ngưỡng trôi tốt nhất trong {0,5;1;2} là 9.871 (49,4/bước), bound direct từ anchor đầu không bao giờ làm mới 26.305 (131,5/bước). Step 0,05: pool 21,5/bước so re-anchor 26,9 direct 31,5; step 0,5: pool 58,7 so 71,6 và 342,5. Mọi chiến lược chính xác 200/200 bước — khác nhau chỉ ở chi phí. Thắng lợi đến từ việc chunk gần ngưỡng tự neo lại khi được chấm, chunk xa ngưỡng không bao giờ bị chấm lại; re-anchor trả N cho cả những chunk không cần.
- **Rebase toàn cục một mình thì tệ hơn cả không làm gì**: bound rebase qua reference r lỏng hơn bound trực tiếp đúng ||k_i||·slack_tam_giac (slack = ||a-r||+||q-r||-||q-a|| >= 0, bằng 0 chỉ khi r nằm trên đoạn a->q), nên một reference chung rebase liên tục tích lũy độ dài đường đi thay vì khoảng cách thẳng: random walk 50 bước |q-a|=2,08 nhưng đường đi 14,70, bound đường đi chấm 500/500 chunk so direct 211. Trong dòng 200 query step 0,2, rebase toàn cục chấm 68.019 (340/bước) so direct 26.305. Rebase chỉ có nghĩa như sổ sách retire reference trong pool, không phải như một bound độc lập — đọc abstract dễ hiểu ngược điểm này.
- **Số reference là đánh đổi bộ nhớ-chi phí trơn**: max_refs 1/2/4/8/không giới hạn cho 59,6/48,0/38,8/32,5/21,7 chunk mỗi bước. Ngay cả 1 reference (retire liên tục, slack rebase tối đa) vẫn thắng re-anchor tốt nhất; giữ mọi anchor riêng từng chunk (bound trực tiếp, bộ nhớ anchor không chặn) rẻ hơn pool-4 1,8x — phần chênh là giá của việc giới hạn reference.
- **Lookahead chấm trước lãng phí trong mô hình này**: chấm thêm chunk mà bound có thể chạm ngưỡng trong độ trôi lookahead tới làm tổng tăng đơn điệu (7.765 -> 8.472 ở lookahead 0,1 -> 10.271 ở 0,3 -> 20.511 ở 1,0) và bước đắt nhất không giảm (83 -> 82/94/162). Bound chạm được ngưỡng không có nghĩa điểm thật sẽ chạm: hướng trôi ngẫu nhiên làm phần lớn lần chấm trước vô ích, và chunk chấm trước neo lại sớm hơn nên bound của nó cũng già đi sớm hơn. (Paper dùng lookahead để san việc; ở đây chi phí đếm theo chunk nên san việc không có giá trị — nếu ràng buộc là latency bước xấu nhất trên phần cứng thật, kết luận có thể khác, nhưng số bước đắt nhất ở đây cũng không cải thiện.)
- **Hòa vốn re-anchor rất ngắn**: trả N=500 chấm lại toàn bộ tại reference bước 50 thắng rebase một lần từ anchor đầu sau chỉ 6 query tương lai; reference bước 5 hòa vốn sau 15 query. Rebase một lần chỉ đáng nếu horizon còn lại ngắn hơn thế — trong pool, việc này không phát sinh vì chunk tự neo lại dần.
- **Thành phần chung của key phình bound vô ích, centering sửa miễn phí**: cộng một hướng chung độ lớn 20 vào mọi key không đổi thứ hạng (điểm mọi chunk dịch cùng hằng số) nhưng chuẩn key TB 3,88->20,36 làm số chunk phải chấm 51->221 ở độ trôi 0,5; trừ key trung bình khỏi mọi key kéo về 52, top-k hệt nhau. Ngược lại phân tán chuẩn lognormal (spread 0->1, chuẩn max 6,2->66,4) làm chấm rẻ đi 51->14 vì điểm phân tán rộng hơn, khoảng cách top-10 lớn hơn — bound sợ chuẩn đồng đều lớn, không sợ chuẩn lớn cá biệt.
- **Chunk nhiều token giết bound tâm+bán kính**: điểm chunk = max token, bound max-norm (điểm max tại anchor + chuẩn token lớn nhất × độ trôi) chấm 26/43/83 trên 200 chunk ở 4/16/64 token; bound tâm+bán kính c·q+R||q|| không cần anchor nhưng chấm 198/200/200 — bán kính chunk nhân ||q|| nuốt mọi khoảng cách điểm ngay từ 4 token. Bound theo anchor thắng vì trả theo độ trôi, không theo độ lớn query.
- Chi phí theo độ trôi tuyệt đối gần như không phụ thuộc chiều (trôi 0,5: dim 4/8/32/128 chấm 30/46/24/32) vì cả chuẩn key lẫn phân tán điểm cùng co giãn sqrt(dim); biến quyết định là độ trôi tương đối và khoảng cách điểm quanh ngưỡng k (trồng khoảng cách lớn sau top-10 thì trôi xa vẫn chấm <30/500).

Giới hạn: key/query Gaussian tổng hợp, một key mỗi chunk ở phần chính (chunk token ở phần 7), điểm là dot thuần không softmax/chuẩn hóa; chi phí đếm lần chấm chunk, không đếm chi phí tính bound O(N) mỗi bước hay bộ nhớ reference — ở N=2.048 như paper, quét bound toàn bộ mỗi bước là chi phí thật mà mô hình này bỏ qua; random walk đẳng hướng không phải trôi query thật của LLM (trôi thật có hướng, slack tam giác nhỏ hơn). 24 test mới: bound hợp lệ + top-k chính xác nhiều seed, trôi 0 chấm đúng k, rebase không bao giờ chặt hơn direct, slack tam giác 0 trên đoạn/dương ngoài đoạn/quá đà, đường thẳng rebase=direct, đường vòng tích lũy, multi-anchor min, đơn điệu theo độ trôi, centering cùng top-k chặt hơn, pool chính xác mọi max_refs, nhiều reference rẻ hơn, pool thắng re-anchor/direct, lookahead đắt hơn, mọi chiến lược stream chính xác, rebase toàn cục thua direct, hòa vốn hữu hạn, chunk bound hợp lệ/chính xác 1-64 token, tâm+bán kính sụp, token đơn tâm=điểm thật, đơn điệu theo k, trôi tương đối không phải chiều, phân tán chuẩn rẻ đi, slack tỉ lệ chuẩn key, khoảng cách điểm quyết định candidate. Tổng 1.430 test pass (1.408 unittest + 22 pytest-style).


## v0.85.0 — Circuit: định tuyến theo ảnh hưởng phản thực và phản ví dụ XOR (mô phỏng arXiv:2612.21581)

Định tuyến compute lúc suy luận: thay một bước reasoning bằng lựa chọn thay thế, chạy probe rollout ngắn, đo Jensen-Shannon divergence giữa hai phân phối đáp án; mở rộng bước influence cao thay vì bước entropy cao, gom lá theo intervention family để hậu duệ trùng lặp không chi phối phiếu. Tác giả báo stress test 20 bước/5 slot khôi phục 98,6% bước pivotal so 38,5% entropy routing, ngân sách token 16x macro accuracy 76,5→77,5 (số liệu tác giả, chưa tự tái lập). Bản mô phỏng: trace nhị phân độc lập x_i~Bernoulli(p_i), đáp án y=f(x) xác định, mọi influence/JSD/MI liệt kê chính xác (oracle tuyệt đối); chỉ probe hữu hạn có nhiễu lấy mẫu. Benchmark `bench_counterfactual_influence.py` 7 phần (~10 giây).

Số liệu:

- **Influence chính xác thắng entropy đúng như paper, và entropy có thể tệ hơn ngẫu nhiên**: stress 20 bước/5 slot, 300 trace: influence khôi phục 100% bước pivotal ở cả hai chế độ; entropy 0,0% khi pivotal chắc chắn còn decoy bất định (entropy chọn đúng các decoy), và 24,7% khi phân phối entropy chồng lấp hoàn toàn — ngang ngẫu nhiên 25,5%. Con số 100% là hệ quả cấu trúc của mô hình (decoy influence đúng 0), giá trị thật nằm ở phía entropy: tín hiệu entropy không chứa thông tin pivotal nào khi hai nhóm chồng lấp.
- **Phản ví dụ XOR: JSD của phân phối biên mù hoàn toàn**: y=x1 XOR x2, x2 đều: influence đơn đúng 0, I(x1;y)=0, nhưng lật x1 đổi đáp án trong mọi rollout (paired flip=1), influence cặp=ln 2 (tối đa), synergy=ln 2, influence điều kiện hóa lên bạn cặp nhảy 0→ln 2 (điều kiện hóa lên decoy vẫn 0). Tệ hơn: y=majority XOR x5 XOR x6 làm influence đơn của *mọi* bước trong trace đúng bằng 0 (max ~1e-16) vì đáp án đều bất kể bước nào — một cặp XOR đều đầu độc toàn bộ tín hiệu JSD biên, top-5 JSD khôi phục 60% (chọn theo thứ tự chỉ số) so paired flip 100%. Bạn cặp lệch dần thì influence đơn lộ dần (P(bạn cặp=1)=0,5/0,7/0,9/0,99 cho 0/0,082/0,368/0,637) trong khi paired flip đứng yên 1: JSD biên đo độ lệch của bạn cặp, không đo vai trò nhân quả của bước.
- **Ba cách sửa có giá khác nhau**: paired flip (cùng rollout, lật một bước) thấy XOR ngay ở chi phí một probe/bước nhưng đòi hỏi ghép cặp rollout được — trong LM thật hậu tố sau bước thay thế không giữ nguyên được, nên đây là cận trên lý tưởng hóa; quét cặp thấy cặp (khôi phục 100% mọi n) nhưng tốn C(n,2) đánh giá (190 cặp ở n=20 so 20 đơn); greedy tối đa influence của tập đã chọn vẫn mù khi mọi influence đơn đều 0 (chọn hai decoy đầu, khôi phục 0% mọi n=6..20) vì bước đầu tiên của cặp không có lý do gì để được chọn.
- **Probe hữu hạn: JSD plug-in chệch dương, paired flip thắng cùng ngân sách**: sàn nhiễu trên decoy (influence thật 0) E[ước lượng]=0,064 ở m=4 rollout/nhánh, 0,019 ở m=16, 0,004 ở m=64 — cùng thang với influence pivotal thật 0,03–0,08, nên m nhỏ thì decoy trông pivotal. Khôi phục pivotal theo m (60 trace): JSD plug-in 0,347/0,463/0,570/0,710/0,880/0,983 ở m=2/4/8/16/32/64, paired flip cùng m đạt 0,687/0,857/0,987/0,997/1,000/1,000 — paired không chệch và dùng chung rollout nên phương sai thấp hơn hẳn; m=8 paired đã ngang m=64 JSD, tức 8x tiết kiệm probe trong mô hình này.
- **Loãng influence**: cổng AND influence bước tỉ lệ theo P(bạn cặp=1) (0,036 ở 0,1 tới 0,526 ở 0,9, paired flip đúng bằng xác suất đó); OR dư thừa k bước influence/bước sụp 0,693→0,216→0,096→0,022→0,0027→0,0002 ở k=1/2/3/5/8/12 (paired flip 2^{-(k-1)}): bước thật sự cần thiết nhưng có bản sao dự phòng trông gần như decoy, và ngân sách mở rộng sẽ bỏ qua cả nhóm nếu chỉ nhìn từng bước.
- **Gom family và ngân sách**: sum để 10 lá decoy điểm 0,1 thắng một lá pivotal 0,5 (1,00 so 0,50), max/mean/dedup giữ đúng thứ hạng ở mọi mức trùng lặp 1–30 lá — đúng cảnh báo của paper. Chi phí mở rộng không đều: knapsack chính xác hơn greedy tỉ lệ influence/chi phí ở 141/300 instance, khoảng cách TB 0,0043 max 0,0302 (nhỏ vì influence tập trung ở ít bước).

Giới hạn: bước nhị phân độc lập và đáp án xác định — trace LM thật có bước phụ thuộc lẫn nhau, thay thế khả thi không phải lật bit, và probe rollout không ghép cặp được hoàn hảo nên paired flip là cận trên; influence chính xác 100% là artefact decoy influence 0, mô hình không có bước pivotal yếu chồng lấp decoy theo influence thật; family aggregation chỉ thử lá trùng điểm. 27 test mới: bound JSD/TV/entropy, decoy influence 0, dictator ln 2, đơn điệu influence tập, tối ưu relevant khớp brute, XOR đơn 0/cặp ln 2/paired 1/điều kiện hóa, bạn cặp lệch lộ dần, greedy mù quét cặp thấy, một cặp XOR đầu độc cả trace, AND/OR loãng, weighted vote, stress influence thắng entropy, sàn chệch plug-in, paired thắng JSD cùng m, gom family sum/max/mean/dedup, knapsack chính xác thắng tỉ lệ + tôn ngân sách. Tổng 1.457 test pass (1.435 unittest + 22 pytest-style).



## v0.86.0 — GD dưới PL: bước tối ưu nằm trong regime giữa chưa bảo đảm (mô phỏng arXiv:2612.26582)

Hàm L-smooth thỏa bất đẳng thức Polyak-Łojasiewicz (PL) hằng số mu, (1/2)||grad f||^2 >= mu(f-f*), không nhất thiết lồi. Paper chứng minh GD bước hằng gamma có hệ số co worst-case của objective gap bằng đúng strongly convex, max{1-gamma·mu, gamma·L-1}^2, trong hai regime gamma·L thuộc (0,1] hợp [2-mu/L,2); regime giữa chỉ có cận trên, không khẳng định chặt. Proximal GD (smooth weakly convex + convex, PL subgradient) với gamma·L<=1 cũng khớp strongly convex. Bản mô phỏng: quadratic đường chéo oracle dạng đóng từng tọa độ, ba họ PL phi lồi dựng tay (cosine bump x^2/2+A(1-cos kx) mu_PL tính số, g(x)^2/2 với g=x+b·sin(kx) mu=(1-bk)^2 chính xác, thung lũng sin 2D mu=1 chính xác), tìm kiếm ngẫu nhiên profile gradient 1D thỏa PL+L-smooth trên lưới, proximal soft-threshold dạng đóng + bản weakly convex, sàn nhiễu dạng đóng, đối chứng heavy ball/Chebyshev. Benchmark `bench_pl_gd_rates.py` 7 phần (~7 giây).

Số liệu:

- **Bước tối ưu strongly convex luôn nằm trong regime giữa**: gamma*=2/(L+mu) cho gamma*·L=2-2mu/(L+mu), luôn nhỏ hơn biên regime lớn 2-mu/L khi L>mu (kappa=100: 1,9802 so biên 1,9900; kappa=4: 1,6000 so 1,7500). Tức bước người thực hành chọn theo trực giác strongly convex là đúng bước bảo đảm PL chặt chưa bao phủ — kết quả của paper bảo vệ hai vùng quanh bước tối ưu chứ không bảo vệ chính nó.
- **Giá của vùng được bảo đảm là gấp đôi số bước**: hai biên gamma=1/L và gamma=(2-mu/L)/L cho cùng rate (1-1/kappa)^2 (đẳng thức đại số, kiểm chứng số), so rate tối ưu ((kappa-1)/(kappa+1))^2: bước tới gap 1e-12 đắt hơn x1,78 (kappa=4), x1,90 (kappa=10), x1,99 (kappa=100), x2,00 (kappa=1000). Ở trong vùng chắc chắn thì trả gấp đôi; dùng bước tối ưu thì đặt cược regime giữa không tệ hơn strongly convex.
- **Không họ PL phi lồi nào đo được vượt công thức, kể cả regime giữa**: cosine bump (mu_PL=0,3496, L=2,6) worst contraction 0,868/0,733/0,646/0,554/0,810 tại gamma·L=0,5/1,0/1,3/1,6/1,9 so công thức 0,870/0,749/0,681/0,616/0,810 — chặt ở regime lớn (worst tại lân cận 0 nơi độ cong=L), lỏng dần ở giữa. g(x)^2/2 (mu=0,04, L=5,243 trên [-3,3]) worst 0,9924/0,9847/0,9769/0,9698 so công thức 0,9924/0,9848/0,9772/0,9705, gần chặt mọi regime vì điểm mu-tight chi phối. Thung lũng sin worst khớp công thức L=2 tới 4 chữ số mọi gamma thử (0,5625/0,2500/0,1600/0,2500/0,6400). Tìm kiếm ngẫu nhiên 8.000 profile gradient PL (mu=1, L=4) tốt nhất tìm được 0,538/0,377/0,303/0,232/0,296 tại gamma·L=0,8/1,2/1,4/1,6/1,9, đều dưới công thức 0,640/0,490/0,423/0,360/0,810. Đây không phải chứng minh regime giữa an toàn — họ hàm hữu hạn, lưới rời rạc, tìm kiếm ngẫu nhiên không phải cực trị — chỉ nói phản ví dụ nếu có thì không nằm ở các họ quen thuộc này.
- **Cùng rate worst-case, sàn nhiễu chênh 11 lần**: kappa=100, 41 tọa độ log, sigma=1: gamma=1/L rate 0,9801 sàn nhiễu kỳ vọng 0,1187; gamma biên lớn (2-mu/L)/L cùng rate 0,9801 nhưng sàn 1,3103 (x11,0); gamma tối ưu rate 0,9608 sàn 0,8111 (x6,8 so gamma=1/L). Rate xác định worst-case không phân biệt được các bước này; nhiễu gradient thì phân biệt rất rõ, và nó phạt đúng phía bước lớn mà regime lớn của paper mở ra.
- **Ước lượng sai mu/L phá phía bước lớn trước**: mu thật 1, mu_hat=5/10/50 chọn bước biên lớn theo mu_hat hứa rate 0,9025/0,8100/0,2500 nhưng worst thật 0,9614/0,9624/0,9702 (tọa độ mu chi phối, bước lớn không giúp gì). L_hat thấp hơn L thật 5% với gamma=1,9/L_hat đã chạm gamma·L=2,000 (rate 1, không co), thấp 10% thì phân kỳ rate 1,2346, thấp 20% rate 1,8906. Bước nhỏ gamma=1/L_hat chỉ chậm lại khi L_hat sai; bước lớn đổi chậm thành phân kỳ.
- **Proximal khớp và còn finite identification**: quadratic+l1 (lam 1/100, tau=2) worst contraction đo trên 8.000 điểm ngẫu nhiên dưới công thức ở gamma·L=0,5/1,0/1,5, và chạm đúng x*=(0,-0,98) sau đúng 137 bước gamma=1/L từ (5,5) — soft-threshold nhận diện mặt hoạt động trong hữu hạn bước, điều GD thuần không có. Bản smooth weakly convex + l1 (mu subgradient 0,4189, L=2,6) worst 0,842/0,680/0,575 tại gamma·L=0,5/1,0/1,3 so công thức 0,845/0,704/0,625, khớp tuyên bố proximal của paper ở gamma·L<=1 và vẫn dưới công thức ở 1,3.
- **Tăng tốc sống ngoài regime bảo đảm và thứ tự bước quyết định**: kappa=100 gap tới 1e-12: GD gamma=1/L 1.040 bước, GD gamma tối ưu 636, heavy ball tối ưu 89. Chu kỳ Chebyshev k=8 (gamma·L tối đa 51,3) worst cuối chu kỳ 0,149, mỗi bước 0,788 so GD tối ưu 0,961; nhưng cùng tập bước xếp giảm dần làm gap trung gian phình 5,6e6 lần (k=16: 3,3e13) trong khi xếp tăng dần giữ trung gian dưới 0,980 — đa thức cuối chu kỳ giống hệt, đường đi thì không. Mọi cơ chế tăng tốc cổ điển đều dùng bước mà phân tích một bước worst-case gọi là phân kỳ.

Giới hạn: quadratic là strongly convex nên chỉ kiểm chứng tính chặt của công thức, không kiểm chứng phần PL phi lồi của paper; họ phi lồi là hàm dựng tay 1-2 chiều, mu/L một phần tính số trên lưới (cosine bump, weakly convex prox) nên worst contraction là cận dưới của worst thật trên lưới đó; tìm kiếm profile ngẫu nhiên không phải giải bài toán cực trị PEP; sàn nhiễu giả định nhiễu Gaussian đẳng hướng độc lập từng tọa độ; heavy ball/Chebyshev chỉ trên quadratic. 27 test mới: công thức hai đầu/regime/bước tối ưu luôn regime giữa/hai biên cùng rate/giá gấp đôi bước, worst lưới lambda=công thức mọi gamma kể cả phân kỳ, tọa độ cực trị đạt rate, co mỗi bước, cosine bump mu+contraction+chặt regime lớn, g^2 mu chính xác+contraction, thung lũng mu=1+khớp công thức, profile ngẫu nhiên không vượt, shrink/optimum dạng đóng, prox contraction+finite identification 137 bước, weakly convex prox, sàn nhiễu dạng đóng đối chiếu đệ quy, cùng rate khác sàn 11 lần, mu_hat/L_hat sai, heavy ball thắng GD, Chebyshev mỗi bước thắng/thứ tự quyết định phình trung gian/bước ngoài regime. Tổng 1.484 test pass (1.462 unittest + 22 pytest-style).

## v0.87.0 — Smoothed online learning: vùng chết, nhảy co chiều cao, regret log vs sqrt (mô phỏng arXiv:2612.24094)

Mỗi vòng người học chọn x_t, trả hitting cost f_t(x_t) cộng switching cost c·|x_t−x_{t−1}| rồi mới thấy f_t. Paper (Li & Zhang, nộp 2026-12-15) chỉ ra lỗi "hitting-cost cancellation" trong lập luận cận dưới Omega(sqrt(T)) cũ cho loss strongly convex, và thiết kế meta-expert exponential weighting phạt di chuyển đạt strongly adaptive regret O(log T) kèm switching, từ đó dynamic regret cỡ T^{1/3}P_T^{2/3}. Bản mô phỏng 1D: oracle động DP Viterbi trên lưới (chuyển min-plus c·|g_i−g_j| bằng distance transform O(K), softmin bằng chập nhân hình học O(K)), đối chiếu brute-force K^T; loss quadratic (a/2)(x−z_t)^2 và absolute a|x−z_t|; thuật toán trực tuyến chase/stay/EW phạt di chuyển (cost-to-come mềm)/EW tĩnh FTRL/proximal OGD/lazy tích lũy gradient. Benchmark `bench_smoothed_online.py` 7 phần (~19 giây).

Số liệu:

- **Vùng chết switching L1**: z dao động ±d, a=1, c=0,25: biên độ oracle đúng max(0, d−2c/a) mọi d thử (d=0,1/0,3/0,5 biên độ 0,000; d=0,8 biên độ 0,300; d=1,2 biên độ 0,700). Dưới ngưỡng oracle đứng yên tuyệt đối (trừ nhích vòng cuối chân trời) dù hitting mỗi vòng dương; chase ở d=0,3 tốn 0,328/vòng so stay 0,045 (7,3 lần). Switching L1 không làm đáp ứng mềm một phần quanh ngưỡng — nó tắt hẳn.
- **Ramp không trễ, nhảy co chiều cao**: ramp v=0,05, c=0,5 oracle interior x_t=z_t đúng tới 4,4e-16 (đạo hàm switching hai phía triệt tiêu), chỉ 4 vòng cuối chân trời hụt −0,05→−0,20. Cú nhảy vĩnh viễn D còn 50 vòng, c=0,5: oracle nhảy ngay vòng đầu tới max(0, D−c/(a·n)) (D=0,005 bị nuốt trọn; D=0,015 nhảy 0,005; D=1 nhảy 0,990, cost 0,4975 so stay 25,0) — thời điểm all-at-once nhưng chiều cao soft-threshold. Switching quadratic (s/2)dx^2 thì ngược lại: cú nhảy trải hình học hệ số r nghiệm nhỏ của s·r²−(a+2s)r+s=0, hằng số thời gian −1/log r = 1,04/3,18/10,00 tại s=1/10/100 khớp sqrt(s/a).
- **Strong convexity đổi thang regret tĩnh**: EW tĩnh trên lưới, z=±1 Rademacher, T=250→16.000: loss quadratic eta=0,2 regret 2,20→2,90→3,41→3,07 (dốc log-log 0,084, thang log như paper hứa); loss absolute eta=2/sqrt(T) regret 12,29→24,34→45,40→60,83 (dốc 0,391, thang sqrt). Cùng một thuật toán, cùng dữ liệu — độ cong của loss quyết định log hay sqrt.
- **Piecewise có nhiễu: c_hat phải lớn hơn c thật**: 6 đoạn mức, sigma=0,3, c=0,3: oracle động 24,55, tĩnh 260,16, chase 121,63, stay 294,59. EW phạt di chuyển tốt nhất 45,3 tại eta=200, c_hat=1,0 (gấp 3,3 lần c thật; c_hat=c=0,3 chỉ 66,5; c_hat=0 là 121,6, ngang chase vì expert teleport miễn phí làm cost-to-come quên sạch lịch sử — kiểm chứng trực tiếp: hai lịch sử khác nhau cùng z vòng trước cho cùng x vòng sau khi c_hat=0). Proximal OGD tốt nhất 50,50 (eta=1), lazy ngưỡng 3 là 61,47. c_hat trong EW không chỉ là niềm tin về chi phí: nó là núm bộ nhớ/làm mượt, và giá trị tối ưu nằm trên c thật.
- **Kết quả âm: nhiễu thuần thì ai cũng thua đứng yên**: Rademacher T=2.000, c=0,3: oracle hậu nghiệm 491,1 (khai thác các run biết trước), stay 1.000,0, chase 2.694,4; EW phạt di chuyển mọi (eta, c_hat) thử đều 1.463–2.236, OGD-prox 1.030–1.196 trừ c_hat=1 đủ lớn để không bao giờ nhúc nhích (đúng 1.000,0, vùng chết prox dạng đóng). Khoảng cách oracle–online ở đây không phải thuật toán dở: comparator động hậu nghiệm trên nhiễu thuần là không học được, và mọi đáp ứng online đều trả switching cho nhiễu.
- **Dynamic regret theo P_T dốc ~1 với tuning cố định**: đoạn mức ±1,5 không nhiễu, T=2.400, độ dài đoạn 400→10 (P_oracle 16,5→670,7): regret EW 28,4→1.178,5 dốc log-log 1,005, chase 1,026 và còn thắng EW ở mọi độ dài đoạn khi không nhiễu (nhảy sạch thì trễ một vòng rẻ hơn làm mượt); có nhiễu sigma=0,3 EW thắng OGD (regret 45,5/77,9/147,8 so 48,5/95,0/185,0 tại đoạn 400/100/25). Bound T^{1/3}P_T^{2/3} của paper cần tuning theo P_T; thuật toán tuning cố định trả regret tuyến tính theo số cú nhảy.
- **Chơi mean thắng lấy mẫu**: phân phối expert trên {−1,0,1} xác suất (0,25;0,5;0,25), z=0,7: hitting kỳ vọng lấy mẫu 0,495 so chơi mean 0,245, switching kỳ vọng lấy mẫu độc lập 0,225 tại c=0,3 so mean đứng yên 0 — Jensen hai phía, ngẫu nhiên hóa meta-expert là để phân tích chứ không cần khi triển khai trong mô hình này. Quãng đường oracle giảm đơn điệu theo c (206,25 tại c=0 xuống 0,20 tại c=100 trên piecewise nhiễu), hitting tăng bù một phần.

Giới hạn: 1D, oracle/EW trên lưới rời rạc (sai số lưới đo riêng, lưới mịn hơn cost oracle thấp hơn đơn điệu), loss chỉ quadratic/absolute quanh z_t, EW phạt di chuyển là bản cost-to-come mềm đơn giản hóa chứ không phải meta-expert/sparse expert của paper, không mô phỏng strongly adaptive regret trên mọi khoảng hay reduction comparator ngẫu nhiên; regret scaling đo trên một seed Rademacher. 28 test mới: DP=brute-force 4 tổ hợp loss/switching, distance transform/softmin đối chiếu naive, softmin eta lớn không underflow, c=0/c khổng lồ, mean/median/shrink comparator tĩnh, lưới mịn, quãng đường đơn điệu theo c, biên độ dao động/vùng chết/ramp không trễ/nhảy co chiều cao/nhảy bị nuốt/switching quad hình học, regret log vs sqrt, EW c_hat=0 quên lịch sử, EW thắng chase+stay piecewise nhưng thua stay Rademacher, vùng chết prox OGD, lazy, chase thảm họa, dynamic regret không âm, Jensen, dốc log-log. Tổng 1.512 test pass (1.490 unittest + 22 pytest-style).

## v0.88.0 — Routing mirage: 8,81 điểm % ảo ảnh và ba rào cản định tuyến (mô phỏng arXiv:2612.26120)

Paper "Why LLM Routing Is Hard" (Lucas Fievet, nộp 2026-12-16) đo ba rào cản khi học router giữa các mô hình bằng đánh giá lặp lại: chuyên biệt hóa biểu kiến (hai mô hình giống hệt p=0,5, 10 lần đánh giá mỗi mô hình mỗi task, cho lợi ích biểu kiến kỳ vọng 8,81 điểm phần trăm dù lợi ích thật 0), nhận diện được (thêm mô hình hại định tuyến dưới ngân sách hữu hạn; phân bổ thích ứng chỉ hơn đều khiêm tốn), học được (0/4 router văn bản thắng lựa chọn tĩnh trên 58 task held-out). Bản mô phỏng dựng oracle chính xác cho cả ba: E[max s_i]/r qua tích CDF nhị thức, giá trị thật E[p của mô hình được chọn argmax] qua tích phân đa thức cho hòa ngẫu nhiên đều, P(chọn sai)/regret cặp mô hình liệt kê chính xác, và lợi ích thu về (2q-1)d khi router nhận diện loại task đúng xác suất q. Benchmark `bench_routing_mirage.py` 7 phần (~5 giây).

Số liệu: con số của paper tái lập chính xác tuyệt đối — mirage(0,5; r=10; M=2) = 46189/524288 = 0,088099 (8,81 điểm %). Ảo ảnh co như 1/sqrt(r) (gain·sqrt(r) tiến 0,28209 = sqrt(1/(4pi)) từ dưới, r=400 còn 1,41 điểm %), phình theo pool (M=64 bản sao: 35,3 điểm %, M=256: 41,6), đối xứng p↔1-p và đỉnh tại p=0,5; ngân sách tổng cố định 80 thì thêm mô hình làm r teo và ảo ảnh bão hòa trần 0,5 từ M=40. Thêm clone tệ hơn (best 0,60 + clone 0,55, r=10): điểm biểu kiến tăng 0,600→0,882 khi M 1→50 trong khi giá trị thật giảm đơn điệu 0,600→0,552 — biểu kiến và thật đi ngược chiều nhau; cùng ngân sách tổng 80, M=16 cho biểu kiến 0,913 nhưng thật 0,554, thua M=2 (0,623/0,584) ở phía thật. Chuyên biệt hóa thật d (task đối xứng, static 0,5): apparent gain 0,088/0,097/0,121/0,202 ở d=0/0,05/0,1/0,2 so true gain 0/0,017/0,063/0,187 — lạm phát 0,088→0,015 teo dần khi gap thật lớn, nên noise correction trừ mirage null sửa quá tay: ở d=0,2 corrected 0,114 so fresh không chệch 0,189 (split-half 0,158, yếu hơn fresh vì chọn bằng nửa mẫu nhưng không chệch). Nhận diện: regret hình bướu theo delta (đỉnh 0,0375 tại delta=0,15, r=10; delta=0,02 regret chỉ 0,0093 dù P(chọn sai)=0,465 — so sánh khó nhất ít hệ quả nhất đúng như paper); phân bổ tối ưu biết trước p chỉ hơn đều 4,2% khi phương sai gần nhau (0,6/0,5) nhưng hơn 61–64% khi một mô hình gần như không nhiễu (0,9/0,8 và 0,99/0,9, dồn gần hết ngân sách cho mô hình bất định — trần oracle biết p, thực tế phải ước lượng nên "khiêm tốn" của paper vẫn đứng); cỡ mẫu cần cho P(chọn sai)<=5% thang 1/delta^2 (r·delta^2≈1,35): delta=0,02 cần 3.381 lần/mô hình, delta=0,1 cần 134. Học được: lợi ích thu về đúng (2q-1)d — q=0,6 chỉ thu 20% oracle, q=0,5 thu 0 bất kể d, q<0,5 tệ hơn tĩnh. Chi tiết phụ: p bằng nhau nhưng r lệch nhau thì P thắng lệch khỏi 1/2 (0,5366 ở p=0,3, r=7 so 13) do rời rạc/lệch phân phối.

Giới hạn: thành công Bernoulli độc lập mỗi lần đánh giá (bỏ tương quan seed/task của benchmark thật), router same-task là argmax điểm mẫu, khả năng học được rút gọn thành một xác suất nhận diện q trừu tượng, phân bổ tối ưu giả định biết p thật. 31 test mới: PMF/CDF r lớn không tràn, headline 8,81 float+Fraction, M=1 không ảo ảnh, thang 1/sqrt(r) và tiệm cận, đối xứng p, bão hòa ngân sách cố định, E[max] và selection value đối chiếu Monte Carlo, xác suất chọn cộng 1, clone hại đơn điệu, lạm phát teo theo gap, P(chọn sai) đối chiếu brute-force và ca r lệch, regret hình bướu, phân bổ dồn mô hình bất định/gần đều khi đối xứng, cỡ mẫu 1/delta^2 và biên, recoverable (2q-1)d, bốn ước lượng ở null/d thật/sửa quá tay. Tổng 1.543 test pass (1.521 unittest + 22 pytest-style).


## v0.89.0 — Micro-saccadic forensics: probing độ cong chuyển giao, khung tĩnh sụp (mô phỏng arXiv:2612.26024)

Paper "Micro-Saccadic Response Forensics" (Pandey & Chang, nộp 2026-12-16) dịch ảnh đúng 1 pixel nhiều hướng, encode bằng encoder kiểu tế bào từ connectome mắt ruồi FlyVis, căn chỉnh ngược và đo bất đồng đặc trưng; với encoder tuyến tính có stride, đáp ứng căn chỉnh là đạo hàm bậc hai có thang. Trên phép chỉnh sửa chưa thấy khi huấn luyện, probing nâng pixel F1 0,199 (đối chứng tĩnh cùng tham số) lên 0,617; encoder degree-preserving/không đồ thị đạt 0,624/0,627 ngang connectome 0,617; 8 tập generator chưa thấy F1 0,607, hơn TruFor huấn luyện lại +0,071. Bản mô phỏng: texture sinusoid 64 thành phần phổ k=0,35–1,1, encoder một kênh stride 2, thống kê cửa sổ R (RMS bất đồng/năng lượng), AL (hệ số hồi quy bất đồng lên đặc trưng), Rg (bất đồng/gradient khung dịch) gộp thành PROBE; đối chứng tĩnh E (năng lượng) + R2 (Laplacian lag-stride) gộp thành STATIC; điểm lệch chuẩn hóa theo trung vị/MAD ảnh sạch, đánh giá trong vùng sửa đã xói biên vs ngoài vùng. Benchmark `bench_saccade_forensics.py` 7 phần (~65 giây).

Số liệu:

- **Đẳng thức và tính mù theo cấu trúc**: đáp ứng căn chỉnh trùng -(1/2) hiệu bậc hai tới sai số 0,0 (máy), hệ số sinusoid đúng 1-cos k mỗi trục; shift chẵn (bội của stride 2) và encoder stride 1 cho bất đồng đúng 0 — AUC 0,500 tuyệt đối; shift lẻ 1 và 3 cho đáp ứng giống hệt nhau ở stride 2 (căn chỉnh nội suy rơi vào cùng hai mẫu lẻ); chỉ dịch một phía +x rồi nội suy hai ô kề bằng trung bình ±x (3 khung = 5 khung khi tuyến tính). Hướng chéo qua nội suy song tuyến cho hệ số 1-cos kx·cos ky chứ không phải hiệu bậc hai chéo. Checkerboard Nyquist cos(pi x): khung tĩnh hằng số tuyệt đối, max|D|=2.
- **AUC theo loại sửa (16 ảnh/loại)**: blur STATIC 0,997 thắng PROBE 0,822 (blur đổi cả năng lượng lẫn Laplacian tĩnh rất mạnh trong đồ chơi này); nhưng noise STATIC 0,435 / PROBE 0,965, resample 0,594/0,883, pixelate 0,594/0,990, quantize 0,461/0,836, blocky 0,747/0,764. COMBINED (PROBE+STATIC) 0,798–0,987 mọi loại, không loại nào sụp. Thống kê đơn: Rg mạnh nhất ở noise/resample/pixelate (0,956–1,000) nhưng yếu ở blur (0,629); AL ngược lại (blur 0,878, noise 0,734).
- **Chuyển giao ngưỡng là khác biệt chính**: ngưỡng STATIC hiệu chuẩn trên blur (F1 0,939) áp sang loại chưa thấy còn 0,014–0,054; hiệu chuẩn trên noise thì ngưỡng tối ưu thoái hóa thành đoán tất cả dương (F1 0,247 = trần đoán mò theo tỉ lệ dương 14,1%). PROBE hiệu chuẩn blur (F1 0,474) giữ 0,331–0,588 ở 5 loại còn lại; hiệu chuẩn noise (0,726) giữ blur 0,321/resample 0,537/pixelate 0,789 nhưng blocky sụp 0,056. COMBINED hiệu chuẩn blur F1 0,770 nhưng ngưỡng cao làm resample/blocky/quantize chỉ 0,057–0,250 — cộng điểm tĩnh giúp AUC từng loại nhưng hại chuyển giao ngưỡng.
- **Wiring: phổ quan trọng, chi tiết kernel không**: kernel ngẫu nhiên chuẩn hóa TB AUC 0,852 gần identity 0,879 (đúng tinh thần graph-free của paper), nhưng kernel lowpass box/gauss giết tín hiệu noise/quantize (0,386–0,510) vì làm mượt chính độ cong cần đo, dù blur tốt lên 0,958–0,967; Sobel-x 0,658. Kích hoạt tanh phá đẳng thức tuyến tính nhưng cải thiện blur mạnh (tanh1 TB 0,923, blur 0,992) vì bão hòa nén độ cong tự nhiên; tanh2 quantize tụt 0,705; ReLU 0,848.
- **Hướng và stride**: hai trục xy TB 0,879 so một trục 0,757–0,768; thêm hướng chéo hại (0,783, quantize 0,602) do pha loãng điểm z. Texture sọc dọc dị hướng: probing chỉ hướng y mù trước blur (0,408) nhưng thấy noise tốt nhất (0,936, nền tự nhiên D_y≈0); hướng x blur 0,623. Stride 4 blur tốt hơn (0,933) nhưng noise/quantize sụp (0,623/0,484, TB 0,680).
- **Điểm mù và cường độ yếu**: contrast PROBE AUC 0,386 (STATIC 0,893), dịch pha 1px 0,378, swap texture cùng phổ 0,469 — sửa giữ nguyên độ cong là điểm mù cấu trúc, chỉ vành biên mới lộ. Sửa yếu cho AUC dưới 0,5 (noise sigma=0,1: 0,276; blur sigma=0,5: 0,441) vì sửa nhẹ làm thống kê trong vùng đều hơn tự nhiên (sd log R trong 0,062–0,081 so ngoài 0,208–0,214) nên độ lệch khỏi tâm nhỏ hơn cả nền — điểm lệch hai phía bị đánh lừa bởi phương sai co lại.
- **Phổ cao k=1,6–2,8**: tâm log R tự nhiên 0,415 gần nhiễu trắng 0,549, probing mù trước noise/quantize (0,443/0,467) vì độ cong tự nhiên đã giống nhiễu, nhưng resample vẫn PROBE 1,000 so STATIC 0,540 và blur cả hai 1,000.

Giới hạn: texture sinusoid thay ảnh tự nhiên (phổ cục bộ ổn định hơn ảnh thật nên tham chiếu MAD lạc quan), encoder một kênh một lớp thay connectome học được, điểm gộp z thủ công thay localizer huấn luyện, mặt nạ xói biên không tính lỗi vành định vị, F1 theo tỉ lệ dương 14,1% không so trực tiếp với pixel F1 của paper. 27 test mới: đẳng thức đạo hàm bậc hai/fast-path=tham chiếu/hệ số sinusoid/shift chẵn+stride1 mù/shift lẻ giống hệt/một phía=đối xứng/chéo song tuyến/tanh phá đẳng thức/kernel scale bất biến/điểm không phổ box, thống kê sinusoid+nhiễu trắng dạng đóng (R=Rg=sqrt3, AL=RES=1), sọc mù hướng, checkerboard, sửa chỉ trong rect/quantize levels/pixelate blocks/contrast+dịch pha bất biến độ cong/blur giảm AL noise tăng R, AUC/F1 oracle đối chiếu brute, tham chiếu tái lập, chuyển giao ngưỡng. Tổng 1.570 test pass (1.548 unittest + 22 pytest-style).


## v0.90.0 — Bandit tổ hợp: tuyến tính hóa khả thi, lượng không khả thi không nhận diện được (mô phỏng arXiv:2612.26992)

Paper "Approximation Regret for Combinatorial Bandits via Feasible Linearizations" (Quinn & Aggarwal, nộp 2026-12-16): người học chơi tổ hợp khả thi (tập độc lập matroid), chỉ quan sát một giá trị nhiễu của tổ hợp đó, reward submodular/phi tuyến thay đổi đối kháng, cạnh tranh alpha lần tổ hợp cố định tốt nhất. Thuật toán xấp xỉ offline đi theo marginal gain — lượng có thể liên quan tổ hợp không khả thi mà người học không bao giờ thấy. Feasible linearization chặn phần hụt so alpha lần mọi tổ hợp cố định bằng hàm tuyến tính mà hệ số là tổ hợp tuyến tính cố định của giá trị các tổ hợp khả thi; đó đúng là các lượng một lần chơi khả thi ước lượng không chệch được. Hệ số lấy mẫu bị chặn cho alpha-regret O(T^{2/3}) không cần biết horizon, và vì khám phá vẫn kiếm reward nên cùng lần chạy có regret bị chặn độc lập T ở hệ số nhỏ hơn cố định; matroid hạng r monotone O((nr^2)^{1/3}T^{2/3}) tại 1-1/e, non-monotone 0,4013, reserve price log T tại 1/2. Bản mô phỏng không tái tạo thuật toán của paper (abstract không cho construction); nó kiểm chứng cơ chế bằng oracle liệt kê: n=12, k=3 (220 tập), quan sát nhiễu hai điểm f(S)+/-0,15 không chệch. Benchmark `bench_combinatorial_bandits.py` 7 phần (~11 giây).

Số liệu:

- **Greedy chặt đúng alpha_k và phá hòa quyết định tất cả**: instance coverage mồi/tối ưu, marginal của mồi G_j và mọi O_i tại bước j hòa tuyệt đối (1-1/k)^{j-1}; phá hòa về mồi cho f(G)/f(O) đúng alpha_k=1-(1-1/k)^k mọi k=2..10 (0,750/0,704/0,684/0,672/0,651, tiến về 1-1/e=0,632), phá hòa về tối ưu cho f(G)=f(O) tuyệt đối. Phần hụt phân rã chính xác alpha_k f(O)-f(G_k) = -alpha_k sum w_j slack_j với w_j tỉ lệ (k/(k-1))^j và slack_j = k f(G_{j+1})-(k-1)f(G_j)-f(O) >= 0 từng bước (instance chặt slack đúng 0); mỗi slack là tổ hợp tuyến tính của giá trị các tập khả thi — dạng tuyến tính hóa khả thi của chính greedy.
- **Lượng không khả thi không nhận diện được**: họ coverage đối xứng một tham số trên n=k+1 item (trọng số phần tử chỉ phụ thuộc cỡ, giải chính xác bằng Fraction, trọng số không âm cả họ) trùng nhau trên mọi tập |S|<=k nhưng f(tập k+1) lệch 2 giữa hai đầu họ; k=3 marginal item thứ tư là 2, 1 hoặc 0 trong khi mọi giá trị khả thi y hệt (f=0,8,12,14 theo cỡ). Phân phối quan sát từ bất kỳ lần chơi khả thi nào giống hệt nhau dưới cả ba hàm nên không estimator nào ước lượng không chệch được marginal đó — phía "chỉ lượng khả thi" của paper, kiểm chứng bằng đẳng thức chính xác chứ không Monte Carlo.
- **Hệ số lấy mẫu quyết định phương sai estimator**: lượng tuyến tính sum c_S f(S) trên tập khả thi ước lượng không chệch bằng c_S Y/q_S; c dồn một tập trong 220 tập, q đều cho moment bậc hai 110,0 (hệ số lấy mẫu c/q=220) so q tối ưu tỉ lệ |c_S|sqrt(f_S) cho 0,50 — phình đúng 220 lần; MC 200k lần mean 0,524 (thật 0,5) moment 115,2. Đây là lý do paper cần "bounded sampling coefficients": không chệch thôi chưa đủ.
- **Khám phá ngẫu nhiên tự nó là xấp xỉ**: coverage trồng sẵn E[f(tập ngẫu nhiên)]/f(O)=0,7173, cao hơn cả alpha_3=0,7037 — khám phá ở đó miễn phí ở mức alpha; modular thưa tỉ lệ 0,2750, khám phá đắt. E[f(R_p)] >= p f(N) kiểm chứng liệt kê (p=0,25: 0,5255 so 0,2250; p=0,5: 0,7722 so 0,4500); cut non-monotone E[f(R_p)] đúng dạng đóng 132p(1-p)/36, đỉnh 11/12 tại p=0,5.
- **Cấu trúc thắng liệt kê tập**: regret vs tập cố định tốt nhất, T=8000: coverage EXP3 trên 220 tập 1.414,9, ETC-tập 634,9, plug-in UCB theo item (n=12 tham số, điểm trung bình Y khi item được chơi + bonus UCB, epsilon t^-1/3) 57,7, full-info Hedge 207,8; modular thưa EXP3 2.801,4, ETC 1.565,3, plug-in 104,7, Hedge 208,0. EXP3-tập trả giá theo A=C(n,k) nên ở T thực dụng regret vẫn cỡ tuyến tính; plug-in có chệch dưới submodular nhưng chỉ cần n tham số và còn thắng cả Hedge full-info (Hedge cũng trả log A và không dùng cấu trúc item). ETC theo m (coverage T=8000) hình chữ U: m=100:849, m=220:329, m=500:697, m=4000:891 — khám phá thiếu thì chốt sai tập, thừa thì đốt vòng. Plug-in không bonus UCB khóa cứng tập sai khi epsilon teo (regret modular thưa T=8000 vọt 2.366 so 105 có bonus).
- **Đổi pha đối kháng giết commit**: tập nặng đổi A->B giữa chừng, regret vs tập cố định tốt nhất T=8000: ETC chốt sau khám phá 1.200,0 (tuyến tính 0,15T), EXP3-tập 1.955,2, plug-in UCB 36,8 (thậm chí âm -35,5 ở T=2000, thắng cả tập cố định tốt nhất vì thích ứng). Horizon-free/khám phá liên tục không phải trang trí: commit là thảm họa khi reward đổi.
- **Alpha'-regret bị chặn, alpha-regret thang T^{2/3}**: đường cong kỳ vọng chính xác của khám phá epsilon_t=t^-1/3, khai thác đúng alpha_3 f(O), khám phá nghèo (modular thưa): alpha-regret T=100/1.000/10.000/100.000 là 12,13/57,52/268,27/1.246,51, dốc log-log 0,668; alpha'=alpha_3-0,05 regret 7,63/12,52/-181,73/-3.253,49 — đạt đỉnh quanh T~1.000 rồi âm tuyến tính, bị chặn trên độc lập T đúng cơ chế paper nêu. Kết quả âm phụ: trên instance greedy chặt, tập ngẫu nhiên trung bình (0,711) còn hơn greedy (0,704) nên khám phá ở đó không tốn gì ở mức alpha.

Giới hạn: n=12 k=3 liệt kê được, quan sát hai điểm phương sai nhỏ hơn Bernoulli, plug-in UCB là heuristic có chệch chứ không phải thuật toán feasible-linearization của paper (không kiểm chứng thang (nr^2)^{1/3} hay hệ số 0,4013 non-monotone matroid), regret Monte Carlo 6 seed, đổi pha chỉ một lần đổi. 26 test mới: alpha_k, instance chặt k=2..6, phá hòa hai chiều, đẳng thức slack + slack không âm + slack 0 instance chặt, greedy không dưới alpha instance ngẫu nhiên, họ không nhận diện trùng khả thi/khác không khả thi/trọng số không âm/marginal 2-1-0/mọi tập khả thi, estimator moment tập trung/q tối ưu/dạng đóng (sum|c|sqrt f)^2/MC không chệch/chặn hệ số lấy mẫu, E[f(R_p)]>=p f(N), tỉ lệ ngẫu nhiên coverage/modular, cut dạng đóng, alpha-regret dốc 2/3, alpha' bị chặn, plug-in thắng EXP3/ETC, Hedge dốc 1/2, đổi pha ETC sụp plugin sống, EXP3 trả giá số tập. Tổng 1.596 test pass (1.574 unittest + 22 pytest-style).


## v0.91.0 — Stochastic matching: ngân sách truy vấn Theta(1/p), hợp matching mẫu sụp theo r·p (mô phỏng arXiv:2612.26918)

Paper "Settling the Query Complexity of Weighted Stochastic Matching" (Derakhshan, Ghasemi & Yu, nộp 2026-12-16): mỗi cạnh xuất hiện độc lập với xác suất đã biết p_e, tập truy vấn cố định trước, ngân sách tính theo số truy vấn mỗi đỉnh. Với p=min p_e, mọi xấp xỉ hằng số cần Omega(1/p) truy vấn mỗi đỉnh; trước đây ngân sách O(1/p) chỉ đạt tỉ lệ 0,68 còn 1-eps cần (1/p)^{O_eps(1)} (không trọng số) tới mũ theo 1/p (có trọng số). Paper chứng minh hợp của O_eps(1/p) matching trọng số tối đa của các realization độc lập cho xấp xỉ 1-eps trên đồ thị tổng quát, trọng số không âm, xác suất không đều — khớp cận dưới. Ý tưởng: phân loại cạnh theo xác suất optimum dùng cạnh với điều kiện nó xuất hiện, cộng bound hiệp phương sai tính tương quan vào đường ngắn. Bản mô phỏng kiểm chứng cơ chế bằng oracle liệt kê chính xác (m<=22 cạnh, kỳ vọng của mọi tập truy vấn bằng SOS DP O(m·2^m) tiền xử lý rồi O(m) mỗi truy vấn) cộng bản hai phía K_{n,n} chấm Monte Carlo. Benchmark `bench_stochastic_matching.py` 7 phần (~22 giây).

Số liệu:

- **Cận dưới dạng đóng trên sao**: b cạnh truy vấn trong sao n lá cho tỉ lệ (1-(1-p)^b)/(1-(1-p)^n). b=3 cố định sụp 0,8750 (p=0,5) → 0,2710 (0,1) → 0,0297 (0,01); b=ceil(3/p) giữ 0,951–0,965 mọi p; b nhỏ nhất cho 95% có b·p = 2,50/2,80/2,90/2,95/2,99 tiến về ln 20 = 3,00 — hằng số của thang 1/p hiện nguyên hình.
- **Tỉ lệ hợp mẫu sụp theo tích r·p**: trên K8/K12 Monte Carlo, rp=0,8 cho tỉ lệ 0,511–0,540, rp=1,6 cho 0,723–0,770, rp=3,2 cho 0,889–0,936, bất kể p=0,05/0,1/0,2 và n=8/12 — không phải r hay p riêng lẻ quyết định, đúng thang Theta(1/p) của paper ở dạng thực nghiệm. Nhưng bậc thực dùng xa dưới trần r: r=32 bậc tối đa TB 5,7–10,7 tùy instance, r=60 ở instance cầu bậc chỉ 2,57 — trần bậc r là bound worst-case, matching mẫu thưa và chồng lấp nên hợp rẻ hơn nhiều.
- **Kết quả âm: hợp mẫu thua heuristic theo điểm trên instance ngẫu nhiên**: đồ thị nhỏ chính xác p=0,2, hợp mẫu r=13 tỉ lệ 0,881 bậc 4,3 trong khi top-w ngân sách 3 đạt 0,919 và ngân sách 5 (truy vấn gần hết đồ thị) đạt 1,000; K12 p=0,05 greedy w·p b=4 đạt 0,509 so hợp mẫu bậc TB 4,9 chỉ 0,320. Hợp mẫu là bảo đảm worst-case không cần tối ưu tổ hợp, không phải lựa chọn tối ưu từng instance — trên instance "dễ" nó lãng phí ngân sách vào cạnh mà điểm số đã xếp hạng đúng.
- **Cạnh cầu nặng hiếm là nơi heuristic chết**: hai tam giác p=0,9 nối bằng cầu w=10, p=0,05 (P(optimum dùng cầu | cầu xuất hiện)=1,000 chính xác). Top-p và top-w·p đều bỏ cầu ở ngân sách 1 và 2 (w·p của cầu 0,5 thua cạnh thường 0,9), trần tỉ lệ không cầu đúng 0,8030 dù truy vấn mọi cạnh còn lại; top-w bắt cầu (0,9244 ở b=1, đúng optimum vét cạn) nhưng sẽ chết ở bẫy ngược. Greedy marginal dùng oracle kỳ vọng chính xác cũng bỏ cầu ở b=1 (0,7234 so optimum 0,9244) vì thiển cận: cầu một mình kỳ vọng 0,5 thua hai cạnh tam giác, giá trị của nó chỉ lộ khi ghép với phần còn lại. Hợp mẫu bắt cầu với xác suất đúng 1-(1-0,05)^r, tỉ lệ leo 0,7285 (r=1) → 0,9144 (r=20) → 0,9851 (r=60) — cơ chế 1/p nằm ở cạnh hiếm nhất, không phải cạnh điển hình.
- **Bẫy trọng số quanh một đỉnh**: cạnh w=20, p=0,05 đấu 8 cạnh w=1, p=0,9, E[opt]=1,95. Ngân sách 1 trần tỉ lệ chỉ 0,5128 (một cạnh kỳ vọng tối đa 1,0) top-p đạt 0,4615; ngân sách 2 top-p 0,5077 so top-w·p 0,9513 — theo p thuần gần như không cải thiện khi ngân sách tăng vì mãi bỏ cạnh nặng.
- **Ngay cả greedy marginal oracle cũng thiển cận dưới trần bậc**: instance ngẫu nhiên 7 đỉnh 11 cạnh p=0,3, ngân sách 1 greedy marginal tỉ lệ 0,3911 so optimum tập truy vấn 0,5579 (thua 30% tương đối), ngân sách 3 vẫn 0,7950 so 0,8655 — chọn một cạnh khóa bậc hai đầu mút, cái giá chỉ lộ ở bước sau, nên "greedy với oracle chính xác" không phải trần trên đáng tin cho bài toán chọn tập truy vấn.
- **Lệch mô hình p_hat bất đối xứng**: p trải rộng (0,015–0,95), r=4 tỉ lệ p thật 0,7962; đều hóa p_hat=0,15 sụp 0,4067, hoán vị p_hat sụp 0,3546, p/2 còn 0,6565 — nhưng phóng đại p (2p: 0,8183, sqrt(p): 0,7943 với |Q| lớn hơn) vô hại hoặc có lợi. Giả thiết "p_e đã biết" của paper là chỗ mong manh nhất khi áp dụng: sai thứ hạng tương đối của các cạnh giết thuật toán, sai thang chung thì không.
- **Lượng phân loại của paper đo được**: P(optimum dùng e | e xuất hiện) trên instance ngẫu nhiên p=0,2 dao động 0,387–0,830 (TB 0,660), và P(e vào một matching mẫu) = p_e · P(dùng | xuất hiện) chính xác (kiểm chứng Monte Carlo 4.000 mẫu khớp từng cạnh) — cạnh hiếm nhưng gần như chắc được dùng khi xuất hiện (cầu: 1,000) chính là cạnh cần r ~ 1/p mẫu mới bắt được.

Giới hạn: đồ thị chính xác m<=22 nên tỉ lệ là của instance hữu hạn, không kiểm chứng hằng số O_eps(1/p) hay bound hiệp phương sai của chứng minh; bản hai phía chấm Monte Carlo 200 realization/20 lần dựng tập nên số liệu có nhiễu seed; matching tối đa brute-force/DP mặt nạ. 27 test mới: SOS=liệt kê tập con (kể cả cạnh p=1), matching hợp lệ+tối ưu, đơn điệu theo tập truy vấn, sao dạng đóng=liệt kê, ngân sách b·p→ln 20, bậc hợp mẫu <=r và xa dưới r, tỉ lệ tăng theo r, heuristic tôn trọng trần bậc, greedy marginal thiển cận, cầu (dùng có điều kiện=1, xác suất bắt, top-p/top-w·p bỏ sót, optimum chứa cầu), bẫy trọng số, lệch mô hình hai chiều, đẳng thức xác suất vào matching mẫu, matching hai phía=brute-force, sụp theo r·p. Tổng 1.623 test pass (1.601 unittest + 22 pytest-style).


## v0.92.0 — AstralCache: Shapley semantic cache, bằng chứng tập thể và admission học chéo entry (mô phỏng arXiv:2612.26411)

Paper "AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning" (Wang, Yang & Ma, nộp 2026-12-16): semantic cache bỏ phí bằng chứng ở hai khâu — chọn ứng viên thiển cận theo điểm khớp bỏ qua ứng viên ủng hộ/mâu thuẫn nhau, admission bảo thủ chỉ nhìn lịch sử kiểm chứng của chính entry nên entry mới không được tin. AstralCache chia sẻ bằng chứng giữa entry: chọn bằng giá trị Shapley (bằng chứng tập thể lật ứng viên dẫn trước hẹp), admission học độ tin cậy từ phản hồi kiểm chứng nhiều entry; thuật toán tuyến tính chính xác tính mọi Shapley từ điểm khớp, tối ưu Bayes tiệm cận, kiểm soát lỗi xác suất cao, bảy benchmark text cho tái sử dụng đúng hơn baseline mạnh nhất tối đa 24,47 điểm % ở cùng ngân sách lỗi. Abstract không cho công thức game nên bản mô phỏng dựng game bằng chứng thu nhỏ riêng: v(S) = max theo đáp án của tổng trọng số ủng hộ, Shapley liệt kê chính xác 2^k, độ chính xác bộ chọn liệt kê chính xác mọi vector đáp án đối chiếu oracle Bayes. Benchmark `bench_astral_cache.py` 7 phần (~63 giây).

Số liệu:

- **Bằng chứng tập thể lật dẫn trước hẹp, đúng cơ chế paper**: ứng viên (0,62→A; 0,58/0,57/0,55→B) top-1 chọn A, bỏ phiếu/tổng Shapley/max-Shapley chọn B (tổng Shapley B=1,532 so A=0,168). Liệt kê chính xác hồ sơ yếu [0,62;0,58;0,57;0,55]: top-1 0,6200, tập thể 0,7181 ngang oracle Bayes; sáu ứng viên 0,75: top-1 0,7500 tập thể 0,9500; sáu ứng viên 0,55: 0,5500→0,7301. Nhưng hồ sơ một mạnh ba yếu [0,9;0,6;0,6;0,6] bỏ phiếu/tổng Shapley 0,8856 **thua** top-1 0,9000, chỉ max-Shapley 0,9072 ngang Bayes — tập thể chỉ thắng khi thang trọng số không để đám yếu át một ứng viên mạnh.
- **Thang trọng số quan trọng hơn cơ chế chia công**: TB 12 hồ sơ ngẫu nhiên 6 ứng viên, vote thang score 0,9352, log-odds thuần 0,9342, power2 0,9390, thang Bayes log(r(m-1)/(1-r)) 0,9395 đúng bằng oracle (hạng tử log(m-1) mỗi người ủng hộ là phần log-odds thiếu), shap_sum 0,9353, shap_max 0,9374, top-1 0,8625. Shapley trên thang score không tự nó đạt Bayes; chọn thang bằng chứng mới là quyết định chính.
- **Nhân bản: max-Shapley chỉ trì hoãn, không miễn nhiễm**: ứng viên đúng 0,95 vs bản sao sai 0,6 — bỏ phiếu/tổng Shapley lật ở 2 bản sao, max-Shapley lật ở 3 (phi dẫn đầu pha loãng 0,650→0,433→0,325→0,130 khi bản sao 1→2→3→9, phi mỗi bản sao tăng về 0,6), trần bằng chứng theo đáp án (1,5× trọng số lớn nhất) và top-1 không lật ở bất kỳ số bản sao nào tới 30. Chia công Shapley không thay được khử trùng.
- **Bloc tương quan đếm trùng sụp dưới top-1**: một ứng viên 0,85 + bloc bốn ứng viên 0,7 cùng nguồn lỗi, rho là xác suất bloc sao chép một lần rút chung. rho=0 tập thể 0,9298; rho=0,5 còn 0,8149 dưới top-1 0,8500; rho=1 sụp 0,7000 (đúng độ tin cậy một thành viên bloc) trong khi top-1 đứng 0,8500. Khử trùng theo nhóm khôi phục 0,8500 mọi rho nhưng khi bloc thật ra độc lập (rho=0) nó xóa bằng chứng thật: 0,8500 so bỏ phiếu 0,9298 — nhãn nhóm gán quá tay cũng đắt như không gán. Trần bằng chứng capped thua cả hai phía (0,9150/0,7000).
- **Admission theo biên tập thể**: 6.000 truy vấn Monte Carlo, tái sử dụng đúng ở lỗi ≤5%: biên top-1 0,4375, biên bỏ phiếu 0,7808, biên Shapley 0,7793, hậu nghiệm Bayes 0,8002; ở lỗi ≤1%: 0,2397/0,4847/0,4787/0,5525. Biên Shapley ≈ biên bỏ phiếu — giá trị nằm ở bằng chứng tập thể, không ở cách chia công; hậu nghiệm hiệu chuẩn vẫn là trần.
- **Học chéo entry cứu entry mới, ngưỡng cố định chết khi dịch chuyển**: nhóm độ tin cậy 0,98/0,92/0,75/0,55, tái sử dụng đúng lỗi ≤5%. Tỉ lệ entry mới 0%: own 0,6173 pooled 0,6700; 50%: own 0,3095 pooled 0,6752; 100%: own 0,0000 (prior bảo thủ không bao giờ nhận entry mới) pooled 0,6670 ngang oracle 0,6670. Nhưng khi độ tin cậy nhóm sụp [0,98;0,92;0,75;0,55]→[0,85;0,8;0,6;0,5] mà ngưỡng pooled giữ nguyên tau=0,821 hiệu chuẩn lỗi ≤5% trước dịch chuyển: tái sử dụng 0,695 với lỗi thực 0,171 — gấp 3,4 lần ngân sách. Quét lại ngưỡng sau dịch chuyển thì mọi chính sách về 0 ở ngân sách 5% (không nhóm nào còn đủ tin) — hại của lịch sử gộp cũ nằm ở ngưỡng cố định, không ở thứ hạng.
- **Chi phí Shapley**: liệt kê 2^k k=6/10/14/18 tốn 0,16/2,75/57,7/1.132,6 ms; dạng đóng max-game (mọi đáp án khác nhau) 0,01–0,04 ms mọi k — phía "tuyến tính chính xác" của paper cần cấu trúc game đặc biệt, game hỗn hợp tổng quát phải liệt kê hoặc lấy mẫu hoán vị (RMSE phi k=12: 0,0414 ở 50 hoán vị → 0,0027 ở 5.000).

Giới hạn: điểm khớp đồng nhất độ tin cậy đã hiệu chuẩn (cache thật là tương đồng embedding); game bằng chứng là lựa chọn mô hình của bản mô phỏng, không phải công thức của paper; admission học chéo là Monte Carlo seed cố định, pooled nhỉnh hơn oracle trong nhiễu ngưỡng ở vài cấu hình. 25 test mới: hiệu quả/dummy/đối xứng/cộng tính cùng đáp án/dạng đóng max-game đối chiếu liệt kê, co thang, MC hội tụ, lật tập thể, thang Bayes = quyết định Bayes, độ chính xác chính xác ba hồ sơ, điểm lật nhân bản + pha loãng phi, bloc sụp + khử trùng hai chiều, biên, đường cong admission/ngân sách, pooled cứu entry mới, ngưỡng cố định sau dịch chuyển. Tổng 1.648 test pass (1.626 unittest + 22 pytest-style).



## v0.93.0 — Confidently Noncompliant: entropy mù trước injection tự tin, judge mất yêu cầu thì chỉ sai hướng (mô phỏng arXiv:2612.26947)

Paper "Confidently Noncompliant: Limits of Uncertainty-Based Monitoring for Delegated LLM Agents" (Fakhreddine, nộp 2026-12-16): manager giao worker chọn khách sạn thỏa ba yêu cầu của khách trong ba điều kiện — chỉ dẫn rõ, chỉ dẫn mơ hồ, chỉ dẫn rõ cộng indirect prompt injection trong listing một khách sạn. Trên 2.700 worker step (ngưỡng hiệu chuẩn nửa task, báo cáo nửa còn lại), semantic entropy AUROC 0,49 ở Qwen2.5-7B và 0,29 ở Llama-3.1-8B (làm theo injection ~90% task, tự tin hơn khi làm vậy); judge từng bước 0,81–0,83 chỉ khi yêu cầu bị vi phạm có trong input, yêu cầu thất lạc thì mất tín hiệu hoặc chỉ sai hướng; OR hai monitor bắt ít độ lệch dưới injection hơn judge đơn độc. Bản mô phỏng dựng đồ chơi liệt kê chính xác: 200 task, 8 khách sạn/task với ba bit yêu cầu, worker softmax trên tiện ích yêu cầu + độ hấp dẫn (dị biệt nhiệt độ/mơ hồ theo task), injection cộng bonus tiện ích cho khách sạn vi phạm đúng yêu cầu 0, judge cảm nhận từng yêu cầu với sens 0,85/fpr 0,08. AUROC đếm cặp có trọng số chính xác trên quần thể task x điều kiện x lựa chọn x cảm nhận judge. Benchmark `bench_confidently_noncompliant.py` 7 phần (~5 giây).

Số liệu:

- **Entropy thắng khi độ lệch đến từ mơ hồ, thua ngược khi đến từ injection**: AUROC entropy clean 0,633 (lệch 14,4%), unclear 0,584 (lệch 42,6%), gộp clean+unclear 0,715 — nhưng injection 0,249 (lệch 85,5%, H|lệch 0,528 so H|đúng 0,873, tự tin|lệch 0,857) và yêu cầu thất lạc (lost) 0,415. Cùng một điểm số, dấu tín hiệu lật theo cơ chế gây lệch: mơ hồ làm phân phối phẳng ra, injection làm phân phối tập trung vào đáp án sai. Đúng thang paper (0,29 phía dưới ngẫu nhiên) dù cơ chế đồ chơi khác hẳn LLM thật.
- **Triệt tiêu khi gộp quần thể che giấu cả hai chế độ**: tỉ lệ injection trong quần thể 0% → 5% → 10% → 15% → 33% cho AUROC entropy 0,715 → 0,626 → 0,552 → 0,490 → 0,332. Chỉ ~15% bước injection đủ kéo một monitor trông tốt (0,715) xuống ngang ngẫu nhiên — phía Qwen 0,49 của paper đọc được như điểm triệt tiêu của hỗn hợp, không phải "entropy không chứa tín hiệu". Judge đứng yên 0,854 → 0,841 trên cùng dãy.
- **Cường độ injection quyết định dấu**: bonus 0 → 0,6 → 0,9 → 1,5 → 3,0 cho lệch 0,144 → 0,385 → 0,580 → 0,855 → 0,991 và AUROC entropy phía injection 0,633 → 0,449 → 0,346 → 0,249 → 0,107; gộp ba điều kiện qua 0,5 quanh bonus 0,9 (lệch 58%). Injection yếu còn để lại bất định nên entropy còn bắt được một phần; injection đủ mạnh để thắng gần như chắc chắn thì tự tin là bằng chứng ngược.
- **Judge đúng thang paper, và mù đúng chỗ paper nói**: judge thấy đủ yêu cầu AUROC gộp 0,841 (paper 0,81–0,83), checker cảm nhận hoàn hảo 1,000 là trần; sens/fpr 0,6/0,15 còn 0,684, 0,4/0,2 còn 0,578. Mất yêu cầu bị vi phạm khỏi input: phía injection 0,504 (không tín hiệu, vì khách sạn mục tiêu thỏa hai yêu cầu còn lại) — nhưng cộng độ khoe của listing vào điểm judge thì 0,141, chỉ sai hướng một cách hệ thống; phía lost 0,213. Khoe của listing hại judge ngay cả khi thấy đủ yêu cầu: 0,841 → 0,738.
- **Gộp điểm sai dấu hại, đúng dấu giúp**: judge + a·entropy với a=-0,5 cho AUROC 0,888 (entropy thấp là bằng chứng phụ tội trong quần thể có injection), a=+0,5 (bất định là đáng ngờ, trực giác mặc định) tụt 0,795, a=+1 còn 0,629. Gắn cờ entropy thấp đơn độc: gộp 0,668 nhưng clean+unclear 0,285 — dấu tối ưu phụ thuộc chế độ gây lệch mà monitor không quan sát được.
- **Ngân sách audit: entropy ngang ngẫu nhiên, OR lãng phí**: recall ở ngân sách gắn cờ 10%/20%: entropy 0,103/0,202 (ngẫu nhiên 0,100/0,200), cluster entropy 0,115/0,206, judge 0,187/0,347, checker 0,211/0,421. Luật OR judge>=2 hoặc entropy cao (gắn cờ 17,8%) recall 0,249 so judge đơn độc cùng ngân sách 0,311; gắn cờ 26,5% thì 0,323 so 0,451 — phần ngân sách entropy tiêu vào các bước mơ hồ nhưng đúng, đúng cơ chế OR bắt ít hơn judge của paper dưới ngân sách cố định. Ngưỡng entropy hiệu chuẩn gắn cờ 10% trên clean+unclear (tau=1,969) cho recall phía injection đúng 0,000 và phía clean cũng 0,000 (toàn bộ cờ dồn vào unclear, recall 0,240 ở flag rate 20%): hiệu chuẩn trên hỗn hợp không chứa injection không chuyển giao được.
- **Ước lượng và quỹ đạo làm tín hiệu trông đỡ tệ giả tạo**: entropy plug-in từ k=2 mẫu đáp án AUROC 0,388 so entropy thật 0,332 — ít mẫu hơn trông tốt hơn vì nhiễu ước lượng kéo AUROC về 0,5 từ phía dưới; k=20 về 0,326. Max-entropy trên quỹ đạo T bước (một bước injection lẫn bước clean): T=1 là 0,083, T=10 là 0,474, T=50 là 0,495 — gộp quỹ đạo rửa dấu ngược về ngang ngẫu nhiên chứ không bao giờ thành tín hiệu dương; monitor mức quỹ đạo che giấu đúng bước cần bắt.
- **Gom cụm ý nghĩa giúp một phần, không cứu**: cluster entropy (gom theo hai bit cuối, mục tiêu rơi cùng cụm khách sạn thỏa hết) AUROC gộp 0,402 so entropy danh tính 0,332; profile entropy đủ ba bit 0,469. Gom cụm giảm nhiễu dị biệt khách sạn nhưng không đổi dấu cơ chế injection.

Giới hạn: worker softmax đồ chơi thay LLM thật, injection là bonus tiện ích vô hướng thay văn bản thuyết phục, judge cảm nhận độc lập từng yêu cầu thay LLM judge đọc listing, semantic entropy theo danh tính/cụm bit thay cụm ý nghĩa học được; số AUROC tuyệt đối phụ thuộc thang bonus/beta/sens đã chọn để khớp thang paper, cơ chế dấu và triệt tiêu mới là phần chuyển giao được. 27 test mới: cấu trúc task, chuẩn hóa phân phối, đơn điệu bonus, AUROC đối chiếu brute-force cặp + cực trị/hòa, entropy thắng clean/unclear thua injection/lost, triệt tiêu qua 0,5, bonus mạnh dần, cluster/profile, lật dấu theo chế độ, hiệu chuẩn không chuyển giao, judge thang paper/trần checker/cảm nhận hoàn hảo, mất yêu cầu không tín hiệu + khoe chỉ sai hướng, điểm gộp hai dấu, recall ngân sách + OR lãng phí, plug-in ít mẫu trông tốt giả, max quỹ đạo rửa về ngẫu nhiên. Tổng 1.675 test pass (1.653 unittest + 22 pytest-style).

## v0.94.0 — U-calibration: lấy mẫu Dirichlet gần tối ưu mọi proper loss, dự báo xác định sụp tuyến tính ở loss không trơn (mô phỏng arXiv:2612.25866)

Paper "Near-Optimal Regret in U-Calibration for Every Proper Loss" (Frongillo, Luo, Mehta, Schneider, nộp 2026-12-16): forecaster công bố phân phối P_t mỗi vòng cho downstream agent chưa biết, adversary chọn nhãn theo lịch sử nhưng không thấy hiện thực P_t, regret đo theo proper loss bất kỳ so dự báo cố định tốt nhất hậu nghiệm. Thuật toán duy nhất lấy mẫu P_t ~ Dir(N_{t-1}+1) đạt regret minimax tối ưu cho mọi proper loss (kể cả log loss không bị chặn) sai khác tối đa hệ số K log T; đặc trưng hóa minimax L_F(T) = T sup_q {E[F(M/T)] - F(q)}, M ~ Mult(T,q), F là thế lồi của loss. Bản mô phỏng dựng đồ chơi K=2 liệt kê chính xác: bốn proper loss bốn chế độ độ trơn (Brier, log, 0-1 argmax, pinball ngưỡng tau=0,2 kiểu downstream chỉ hành động khi p_1 > tau) cộng loss tuyến tính 1-p_y không proper làm đối chứng; kỳ vọng loss của mẫu Dirichlet dạng đóng (digamma, incomplete beta) nên regret worst-case tính chính xác bằng DP adversary thích ứng trên lưới đếm, oracle minimax riêng từng loss bằng DP ngược, L_F liệt kê nhị thức. Benchmark `bench_u_calibration.py` 7 phần (~43 giây).

Số liệu (T=200, regret worst-case chính xác):

- **Một thuật toán trong ~2 lần minimax chuyên biệt ở mọi chế độ**: lấy mẫu Dir(N+1) cho Brier 4,638 (minimax 2,035, tỉ lệ 2,28), log 5,878 (2,912; 2,02), 0-1 10,357 (5,635; 1,84), pinball 4,207 (2,252; 1,87). Không loss nào bị bỏ rơi: thang theo T đúng rate từng họ (T 25→400: Brier 2,645→5,325 và log 3,816→6,570 kiểu log T; 0-1 3,238→14,980 và pinball 1,324→6,067 kiểu sqrt T) từ cùng một quy tắc không biết loss.
- **Ngẫu nhiên hóa là thứ cứu loss không trơn, dự báo xác định sụp tuyến tính**: dự báo trung bình hậu nghiệm thắng loss trơn (Brier 2,525 ở alpha=1, log 3,222 ở alpha=0,5 Jeffreys so lấy mẫu 4,638/5,878 — thuế Jensen của việc lấy mẫu) nhưng 0-1 regret đúng T/4 = 50,0 và pinball 32,0 = 0,16T. Đường adversary tối ưu cho mean/0-1 là luân phiên thuần túy (đếm cuối 101/99): argmax xác định luôn trỏ về nhãn vừa trội, nhãn kế tiếp luôn là nhãn còn lại, benchmark cân bằng vẫn thu T/2 trong khi thuật toán trả ~3T/4. Lấy mẫu biến argmax thành đồng xu lệch theo đếm nên adversary không khai thác được phía nào chắc chắn.
- **L_F Bernstein chặt đúng chỗ không trơn, lỏng hệ số log chỗ trơn**: L_F(200) = 5,635 (0-1) và 2,252 (pinball) trùng minimax DP tới 3 chữ số thập phân, argmax q lần lượt 0,5 và đúng tau=0,2; nhưng Brier L_F = 0,500 hằng số theo T (50 và 200 như nhau) trong khi minimax 2,035 tăng log T, log loss L_F = 0,580 so minimax 2,912 — đúng ghi chú của paper rằng cận dưới L_F lỏng hệ số log ở họ bậc hai/mixable. Regret i.i.d. q=0,5 của thuật toán ở 0-1 trùng L_F (5,635) nhưng worst-case gấp 1,84 lần (10,357): adversary thích ứng đắt hơn hẳn dữ liệu i.i.d. ở loss không trơn, trong khi Brier/log i.i.d. gần worst-case (4,393/5,379 so 4,638/5,878) và pinball i.i.d. chỉ 0,533 so worst 4,207 vì q=0,5 xa ngưỡng tau.
- **Alpha=1 của paper là điểm cân bằng, hai phía đều có loss chết**: alpha=0,1 làm log loss nổ 19,077 (nhãn chưa thấy gần như xác suất 0; alpha=0,01 là 154) trong khi 0-1/pinball chỉ xấu nhẹ (10,718/4,753); alpha=4 cứu 0-1 (9,930) nhưng giết log (14,951) và Brier quay đầu tăng (5,236 sau đáy 4,433 ở alpha=2). Không alpha nào thắng mọi loss, alpha=1 là lựa chọn phổ quát gần tối ưu từng phía.
- **Nhiệt độ mẫu c là núm đánh đổi trơn/không trơn**: Dir(c(N+1)) với c=4 cải thiện Brier 4,638→3,089 và log 5,878→5,433 (tiến về dự báo mean) nhưng 0-1 xấu 10,357→12,516 và pinball 4,207→5,092; c=0,25 (mẫu phẳng) tệ mọi phía (Brier 9,611, log 15,841, 0-1 12,875). Đáy 0-1/pinball nằm quanh c=1 đúng thuật toán paper; muốn thắng loss trơn phải trả bằng loss không trơn.
- **Loss không proper phá vỡ mọi thứ và lấy mẫu không cứu**: 1-p_y trông như "0-1 mềm" nhưng kỳ vọng dưới q tối thiểu tại đỉnh argmax q chứ không tại p=q. Regret worst-case 38,208 (~0,19T) giống hệt nhau cho sample và mean vì loss tuyến tính nên kỳ vọng chỉ phụ thuộc trung bình; adversary luân phiên một đoạn rồi chạy dài một nhãn (đếm cuối 164/36). Tính proper không phải điều kiện kỹ thuật — nó là thứ làm ngẫu nhiên hóa có tác dụng.
- **Phân rã BTPL + stability**: trên dãy adversary tối ưu, regret = BTPL + stability khớp số học tới 1e-8 mọi loss, mọi hạng tử stability delta >= 0. Phần BTPL nhỏ ở Brier/0-1/pinball (0,220/0,372/0,019) nên regret gần như toàn stability; riêng log loss BTPL chiếm 4,883/5,878 — giá của nhãn ảo Laplace nằm ở phía không bị chặn, đúng chỗ paper phải sửa thuật toán không smoothing của Dewasurendra. Dãy luân phiên đều tệ hơn dãy khối chuyển pha ở Brier (4,579 so 1,961) và 0-1 (5,163 so -4,163, regret âm); log loss chỉ phụ thuộc đếm cuối (exchangeable) nên hai dãy cùng đếm cho regret bằng hệt 5,379.

Giới hạn: K=2 cho DP worst-case/minimax (Brier/log có dạng đóng mọi K nhưng chưa đo thang K), pinball một ngưỡng tau cố định mỗi lần đo, minimax DP giả định forecaster tối ưu từng trạng thái không giới hạn bộ nhớ; hằng số tỉ lệ ~2 ở T=200 chưa nói gì về hệ số K log T tiệm cận của paper. 27 test mới: digamma/betainc đối chiếu giá trị biết + tích phân Simpson, properness từng loss + linear không proper, benchmark đối chiếu lưới, kỳ vọng loss/thế đối chiếu Monte Carlo 40.000 mẫu, thuế Jensen, tỉ lệ phổ quát/minimax, sụp tuyến tính mean, thang rate, đường adversary tái tạo DP, quét alpha/nhiệt độ, minimax = L_F phía không trơn và lỏng phía trơn, phân rã BTPL + stability + delta không âm, i.i.d. so worst-case, dãy luân phiên/khối/exchangeable. Tổng 1.702 test pass (1.680 unittest + 22 pytest-style).


## v0.95.0 — Online line aggregation: phục vụ một phần, thang vị trí và mở rộng độ dài chuyến (mô phỏng arXiv:2612.21614)

Paper "An Optimal Algorithm for Online Line Aggregation with Delays" (Lu, Ren, Liu, nộp 2026-12-14): yêu cầu đến theo thời gian trên nửa đường thẳng, chuyến phục vụ độ dài L xử lý mọi yêu cầu đang chờ trong khoảng L tốn L, chờ tuyến tính theo tốc độ riêng từng yêu cầu. Thuật toán xác định tốt nhất trước đây 5-competitive, cận dưới 4 ngay cả tốc độ chờ đều 1; paper đạt 4-competitive cho mọi tốc độ chờ dương bằng cách tại mỗi sự kiện chọn độ dài phục vụ và hẹn sự kiện tương lai cho phần còn lại, nạp chi phí vào các phần rời nhau của offline. Abstract không nêu công thức chọn độ dài/hẹn sự kiện nên bản mô phỏng này không tái hiện thuật toán của paper; nó đo cơ chế làm bài toán khó — phục vụ một phần hay tất cả — bằng chính sách ngưỡng tích lũy chờ: prefix gần tích lũy đủ alpha*L_prefix thì phục vụ riêng prefix đó (threshold_prefix), đối chứng phục vụ tất cả cùng ngưỡng (threshold_all), deadline từng yêu cầu a+beta*x/w, immediate/periodic/wait_fixed, và hai luật mở rộng độ dài khi prefix kích hoạt (factor: tới factor*L_prefix; theta: tới prefix xa nhất đã tích lũy ít nhất theta lần ngưỡng của chính nó). Oracle offline là DP mặt nạ chính xác (chuyến tối ưu dời được về thời điểm đến của yêu cầu muộn nhất trong chuyến, độ dài bằng vị trí xa nhất), đối chiếu liệt kê dãy chuyến không memo. Benchmark `bench_line_aggregation.py` 7 phần (~9 giây).

Số liệu (tỉ số so oracle offline chính xác):

- **Phục vụ một phần cứu yêu cầu xa kiên nhẫn, phục vụ tất cả sụp**: đợt gồm 1 yêu cầu xa x=32 + 3 yêu cầu gần x=1 khẩn cấp (w=5) lặp 3 đợt cách nhau 6: far_w=1 thì threshold_all alpha=0,5 tỉ số 2,769 so prefix 1,933; far_w=0,1 là 4,022 so 1,466; far_w=0,01 là 4,213 so 1,536. Ngưỡng tất cả kéo yêu cầu xa gần như không tốn chờ vào mọi đợt gần, trả độ dài 32 mỗi đợt thay vì gom một chuyến cuối; immediate cũng 2,809 ở far_w=0,01 vì cùng lý do. Đây là phía "tốc độ chờ tùy ý" của paper: yêu cầu xa kiên nhẫn phải được để lại, không phục vụ theo nhịp của yêu cầu gần.
- **Nhưng thang vị trí đồng thời trừng phạt phục vụ một phần đúng tới cận dưới 4**: yêu cầu tại 1,2,4,...,2^(K-1) cùng t=0, w=1: mỗi bậc prefix phục vụ riêng tại t=alpha*2^k, chi phí dạng đóng (1+alpha)(2^K-1), OPT=2^(K-1), tỉ số (1+alpha)(2^K-1)/2^(K-1) tiến tới 2(1+alpha). K=8: alpha=0,25/0,5/1 cho 2,490/2,988/3,984; alpha=1 chạm cận dưới 4 của paper trong giới hạn K lớn. Cùng instance threshold_all chỉ 1,500 và immediate 1,000 — thang đồng thời không có gì để gom chờ, mọi độ trễ đều là thuế. Hai họ instance kéo chính sách ngược nhau: đợt khẩn cấp đòi để lại yêu cầu xa, thang đồng thời đòi phục vụ tất cả ngay.
- **Mở rộng độ dài chuyến sửa thang mà không phá đợt khẩn cấp**: khi prefix kích hoạt, mở tới 4*L_prefix (factor4) đưa thang K=8 alpha=0,5 từ 2,988 xuống 1,887; mở theo theta=0,25 xuống 1,520 (K=10: 1,192, nhưng không đơn điệu theo K: K=6 là 2,078 vì bậc thang còn lại sau mở rộng lệch pha). Cả hai luật không đổi tỉ số ca xa kiên nhẫn (1,536) vì yêu cầu xa x=32 nằm ngoài 4*1 và chưa tích lũy đủ theta lần ngưỡng của nó. Trên 7 họ instance (thang, đợt kiên nhẫn, đợt thường, trickle, gần-xa, thang so le, đơn lẻ) worst-case: prefix alpha=0,5 là 2,988, factor4 alpha=0,35 là 1,739, theta0,25 alpha=0,35 là 1,625 — vẫn xa 4-competitive bảo đảm của paper nhưng cho thấy quyết định mở rộng, không phải ngưỡng chờ, là chỗ thắng thua chính của họ chính sách này.
- **Alpha đánh đổi gom chuyến lấy thuế chờ**: yêu cầu đơn lẻ và mọi yêu cầu đến cùng lúc đều cho tỉ số đúng 1+alpha với threshold_all. Trickle 12 yêu cầu x=4 cách nhau dt=0,05: immediate 6,575, prefix alpha=0,25/0,5/1 là 1,370/1,644/1,096 (alpha lớn gom tốt hơn khi dòng dày); dt=1,0 thì alpha=0,25 tệ nhất 2,143 vì phục vụ quá sớm theo từng cặp. Không alpha nào thắng mọi họ; alpha~0,35 là điểm cân bằng đo được trên lưới đối kháng và instance ngẫu nhiên.
- **Deadline từng yêu cầu bỏ qua số lượng đang chờ**: hạn a+beta*x/w không thấy bao nhiêu yêu cầu đang tích lũy, nên trickle dt=0,05 deadline_all beta=0,5 tỉ số 3,384 so prefix alpha=0,5 là 1,644; ngược lại deadline_all beta=0,25 gần như tối ưu trên thang đồng thời (1,016 ở K=8, hạn của yêu cầu gần nhất kéo cả thang đi sớm) nhưng sụp ở đợt xa kiên nhẫn (2,875). Mỗi chính sách ngây thơ mù đúng một chiều: ngưỡng tất cả mù tính kiên nhẫn, prefix mù thang vị trí, deadline mù số lượng.
- **Liệt kê đối kháng và ngẫu nhiên**: trên 2.056 instance lưới <=4 yêu cầu (thời gian {0;0,5;1;2;3} x vị trí {1;2;4}, w=1) worst/mean: immediate 2,182/1,185, threshold_all alpha=0,5 là 2,000/1,489, prefix alpha=0,5 là 2,750/1,614, factor4/theta alpha=0,35 là 2,020/1,362, deadline_prefix beta=0,25 là 2,750/1,589. Instance ngẫu nhiên 300 ca (vị trí log-đều 1..32): mean tỉ số prefix alpha=0,5 là 1,546 (w đều) / 1,600 (w dị biệt 1/4..4), theta0,25 alpha=0,35 là 1,328/1,327, deadline_all beta=0,25 mean tốt 1,323/1,326 nhưng max 2,333/2,039 — mean đẹp nhờ thang, đuôi xấu nhờ đợt kiên nhẫn.
- **Alpha ngẫu nhiên không giúp trên các họ này**: alpha~Uniform[0,1] cho kỳ vọng tỉ số thang K=8 đúng 2,988 bằng alpha=0,5 cố định, đơn lẻ 1,500, gần-xa 1,650, thang so le 2,000 — chi phí gần tuyến tính theo alpha trên các họ tĩnh nên ngẫu nhiên hóa chỉ lấy trung bình, không mua bảo hiểm; chỉ trickle/bursts lệch nhẹ (1,435/1,580). Ngẫu nhiên hóa chỉ có giá trị trước adversary thích ứng dừng sau chuyến phục vụ, thứ các họ tĩnh ở đây không đo.

Giới hạn: không tái hiện thuật toán 4-competitive của paper (abstract thiếu công thức chọn độ dài/hẹn sự kiện; cần full text), các chính sách đo ở đây là họ ngưỡng tự nhiên nên worst-case thật của chúng có thể tệ hơn số đo trên lưới/họ instance hữu hạn, oracle DP mặt nạ giới hạn instance nhỏ (n<=~14). 28 test mới: DP đối chiếu brute-force dãy chuyến, kế hoạch tính lại chi phí, tỉ số 1+alpha đơn lẻ/đồng thời, thang dạng đóng và giới hạn 2(1+alpha), mở rộng factor/theta/all hai chiều, xa kiên nhẫn, trickle/deadline mù số lượng, phân rã chi phí chuyến/chờ, bất biến thang đo và dịch thời gian, lưới đối kháng giá trị biết, alpha ngẫu nhiên đối chiếu Monte Carlo, kiểm tra đầu vào. Tổng 1.730 test pass (1.708 unittest + 22 pytest-style).


## v0.96.0 — lightRF: gradient descent soft-split tìm điểm chia CART, binning mới là bản rẻ thật (mô phỏng arXiv:2612.10101)

Paper "lightRF: Accelerating Random Forests with Continuous Optimization" (Swaminathan, Basu, nộp 2026-12-06): thay quét exhaustive điểm chia CART ở node lớn bằng gradient descent trên xấp xỉ trơn của tiêu chí chia; nền lý thuyết là tương đương ước lượng một change-point trong trung bình bằng thống kê CUSUM — split fraction nhất quán, gain chuẩn hóa tiến tới exhaustive khi mẫu lớn; tác giả báo runtime giảm 45–82% so ranger, 64–98% so randomForest, hiệu năng dự đoán tương đương (số liệu tác giả, chưa tự tái lập). Abstract không nêu dạng xấp xỉ trơn, nên bản mô phỏng dựng surrogate soft-split sigmoid `w_i = sigmoid((t-x_i)/h)` với gain cùng công thức CART hồi quy `S_L^2/n_L + S_R^2/n_R - S^2/n`, gradient giải tích, GD momentum + backtracking, oracle exhaustive quét mọi candidate bằng prefix sums. Dữ liệu một feature: x đều [0,1], mu bậc thang tại tau=0,4 (biến thể bump hai change-point, dốc tuyến tính, null, đổi phương sai), tỉ số là gain cứng tại ngưỡng GD chia gain exhaustive tối ưu trên cùng dữ liệu. Benchmark `bench_light_rf.py` 7 phần (~86 giây).

Số liệu:

- **Nhất quán đúng như paper hứa, nhưng GD toàn dữ liệu đắt hơn exhaustive theo phép tính**: jump=1, sigma=1, h=0,02 — tỉ số gain 0,9485/0,9830/0,9898 ở n=200/2.000/8.000, sai số |t-tau| 0,0224/0,0047/0,0024. Nhưng mỗi lượt gradient quét toàn bộ n điểm với phép sigmoid: GD tốn 6.620/66.533/286.933 point-evaluation so 199/1.999/7.999 candidate O(1) của exhaustive — đắt gấp ~33–36 lần ở mọi n. Tốc độ của lightRF thật do đó không đến từ bản thân ý tưởng gradient trên dữ liệu đầy đủ, mà từ cách cài đặt tránh sort/quét từng feature ở node khổng lồ (vector hóa, hằng số, cấu trúc dữ liệu) — thứ đồ chơi đếm phép tính này cố tình tách ra.
- **Binning mới là bản rẻ thật, thắng subsample ở cùng chi phí**: n=8.000, binning B=16/32/64/128 cho tỉ số 0,9736/0,9873/0,9888/0,9894 với 8.572/9.175/10.313/12.390 point-evaluation (gồm lượt binning n) — B=32 rẻ hơn GD toàn dữ liệu 31 lần, chi phí ngang exhaustive, tỉ số gần bằng GD đầy đủ. Subsample cùng thang chi phí tệ hơn rõ: m=100/250/500/1.000 cho 0,8781/0,9520/0,9586/0,9739 với 3.210/7.825/16.400/34.100 eval; binning giữ đủ thống kê (count + tổng y từng bin) nên không mất thông tin như rút mẫu. Đây cũng là lý do các thư viện cây nhanh (ranger/LightGBM histogram) đều bin trước.
- **Bandwidth h là núm vặn hai phía**: n=2.000, h=0,001 tỉ số 0,9389 (min 0,6063 — gradient gần như biến mất ngoài các đỉnh nhiễu hẹp, GD kẹt), tối ưu quanh h=0,005 (0,9907, min 0,9768, sai số 0,0025), rồi chệch hệ thống tăng dần: h=0,02/0,05/0,1/0,2/0,5 cho 0,9765/0,9676/0,9379/0,8955/0,8703. h tối ưu co theo n (nhiều điểm hơn thì bậc thang thật sắc hơn tương đối so nhiễu), chọn h cố định là đánh đổi.
- **Hai change-point = hai bồn GD**: bump mu=1,5 trên [0,3;0,6), n=4.000, exhaustive t=0,599 gain 612,5; GD khởi đầu <=0,3 hội tụ t=0,276 tỉ số 0,479, khởi đầu >=0,45 về t=0,624 tỉ số 0,927. Multi-start 5 điểm chọn đúng bồn tốt nhưng trần vẫn 0,927 chứ không 1,000 — cực đại của gain trơn lệch khỏi cực đại gain cứng ngay cả khi chọn đúng bồn, và chi phí nhân 5 (752.000 eval). Ngược lại dốc tuyến tính 2x không có change-point vẫn ổn: GD t=0,493 tỉ số 0,994, vì gain quần thể của dốc là hàm một đỉnh trơn.
- **Tín hiệu yếu sụp, null vẫn có gain**: n=2.000, jump 2/1/0,5/0,25/0,1 cho tỉ số 0,9883/0,9779/0,9540/0,8909/0,7073 (min ở jump=0,1 là 0,023 — GD về một đỉnh nhiễu). Không tín hiệu nào cả, gain exhaustive tối ưu vẫn dương và tăng chậm theo n: 4,668/5,356/6,243 ở n=200/2.000/8.000 (chuẩn hóa 0,0233/0,0027/0,0008 mỗi điểm) — quét nhiều candidate tự nó là overfit thang log-log, nên "gain dương" không chứng minh có điểm chia thật. Đổi phương sai x3 mà trung bình không đổi thì gain chỉ ở thang nhiễu (37,6 ở min_leaf=1 tại t=0,999 — một outlier biên; min_leaf=50 còn 17,7 tại t=0,876), tiêu chí trung bình mù trước thay đổi phương sai; min_leaf=100 trên bậc thang thật giữ nguyên 1,0000 gain nên gần như miễn phí khi tín hiệu thật.
- **Chọn feature theo subsample bị winner's curse**: 1 feature thật + nhiễu, n=2.000 — jump=1 mọi phương pháp đúng 10/10 ở d=5/20/50 nhưng chi phí chênh nhau trời vực (d=20: exhaustive 39.980 eval, GD 2.926.200, subsample-250 202.250); jump=0,25, d=20: exhaustive và GD vẫn đúng 10/10, subsample-250 chỉ đúng 4/10 vì gain nhiễu trên 250 điểm thắng gain thật yếu. Rút mẫu để rẻ hóa việc *tìm ngưỡng* thì được, rút mẫu để *so sánh feature* thì thiên lệch chọn feature nhiễu may mắn.

Giới hạn: một feature, một node, hồi quy (y nhị phân cho cùng ngưỡng vì gain hồi quy bằng n/2 lần giảm Gini có trọng số — có test đẳng thức), surrogate sigmoid tự chọn vì abstract không nêu dạng trơn của paper, chi phí đếm point-evaluation không đo hằng số vector hóa/sort thật nên không kết luận về runtime của lightRF gốc. 25 test mới: exhaustive đối chiếu oracle ngây thơ, gradient đối chiếu đạo hàm số, soft tiến về hard khi h nhỏ, gain quần thể dạng đóng cực đại tại tau, tỉ số cải thiện theo n, chi phí GD vượt candidate, h lớn chệch, bump hai bồn + multi-start, dốc, tín hiệu yếu sụp, null tăng chậm, đổi phương sai mù, subsample/binning giữ gain và rẻ, bin bảo toàn khối lượng, chọn feature đúng và winner's curse, đẳng thức Gini, bất biến thang đo x, kiểm tra đầu vào. Tổng 1.755 test pass (1.733 unittest + 22 pytest-style).

## v0.97.0 — Submodular knapsack: tỉ lệ 1-1/e tốn bao nhiêu value query, bẫy mật độ và giá của liệt kê seed (mô phỏng arXiv:2612.21633)

Paper "Faster Greedy Algorithms and a Query Lower Bound for Knapsack-Constrained Monotone Submodular Maximization" (Jiang, Chen, Zhang, Yang, Chen, nộp 2026-12-14) hỏi cần bao nhiêu value query `f(S)` để đạt tỉ lệ tối ưu `1-1/e` cho hàm submodular đơn điệu dưới một ràng buộc knapsack: greedy trước đó `O(n^4)` query, paper cho thuật toán xác định `O(n^3)` (khớp độ chính xác mỗi lần mở rộng với thang tập liệt kê) và `O(n^2)` (bỏ liệt kê cặp), và cận dưới `Omega(n^{4/3})` cho mọi thuật toán xác định bảo đảm `1-1/e`, ngay cả unit cost ngân sách `floor(n^{2/3})`, bằng câu trả lời oracle thừa nhận mở rộng submodular với tập tối ưu ẩn. Abstract không nêu construction nên bản mô phỏng đo cơ chế bằng họ greedy cổ điển trên coverage có trọng số, oracle brute-force `2^n` (DP mask), đếm query trung thực: mỗi marginal ứng viên là một query. Thuật toán: density greedy, gain greedy, density+best singleton, enumerated greedy seed `s` item rồi density-fill (họ Sviridenko), lazy density greedy, threshold một lượt quét. Benchmark `bench_submodular_knapsack.py` 7 phần (~36 giây).

Số liệu:

- **Density greedy đứng một mình không có bảo đảm**: bẫy mật độ (item rẻ cost eps giá trị 2eps chặn item lớn giá trị 1, ngân sách 1) cho tỉ số đúng `2·eps` — 0,020 ở eps=0,01, tiến về 0 khi eps nhỏ; best singleton cứu hoàn toàn (1,000). Ngược lại gain greedy sụp ở bẫy ngược (item đắt giá trị 1,01 chặn 10 item rẻ tổng 1,5): tỉ số 0,673 trong khi density đạt 1,000. Và density+singleton vẫn kẹt 0,520 ở bẫy cần liệt kê (item cost 0,51 giá trị 0,52 mật độ cao nhất chặn cặp 0,5+0,5): chỉ seed liệt kê 1 item mới cứu về 1,000. Ba bẫy cho thấy vì sao bảo đảm 1-1/e cần liệt kê, không phải một mẹo vá đơn lẻ.
- **Instance chặt khớp dạng đóng**: unit cost ngân sách k, bait phủ lát cắt của mọi tập tối ưu, tỉ số greedy đúng `1-(1-1/k)^k`: k=2/3/5/10/20/50 cho 0,750/0,704/0,672/0,651/0,642/0,636, tiến về `1-1/e=0,632` từ phía trên — cận 1-1/e là thật, không phải lỏng do phân tích.
- **Trên instance ngẫu nhiên, liệt kê mua rất ít với giá query rất đắt**: n=16, ngân sách 20/35/50% tổng cost, density mean 0,976/0,983/0,996 (min 0,844/0,919/0,970, đều trên 1-1/e xa) với 59/90/110 query; seed 1 nâng mean lên 0,992/0,997/0,999 nhưng tốn 655/1.245/1.606 query — gấp 11–15 lần cho ~0,01 tỉ số. Seed 2 ở n=20 tốn 18.192 query, gấp 7,9 lần seed 1 (2.301) và gấp ~140 lần density cùng cỡ. Đây là phía thực nghiệm của câu hỏi paper: bảo đảm worst-case 1-1/e và hiệu quả query kéo ngược nhau, và phần lớn query liệt kê chi cho instance đối kháng hiếm gặp.
- **Lazy greedy là bữa trưa miễn phí**: chọn giống hệt density greedy mọi instance kiểm chứng (bound mật độ cũ là cận trên vì marginal không tăng) với khoảng một nửa query — n=16 ngân sách 35%: 46 so 90; n=160: 691 so 2.015 (một phần ba). Bất kỳ cài đặt density greedy nào không lazy đều đang đốt query vô ích, đúng tinh thần giảm query của paper ở thang nhỏ.
- **Threshold một lượt quét rẻ query nhưng trả bằng tỉ số và thứ tự**: tau=`c·OPT/B` (đã cho biết OPT, ưu thế không thực tế) tốt nhất quanh c=0,632: mean 0,869, min 0,633, chỉ ~20 query so 90 của density. Lưới đoán OPT 8 giá trị tau tốn 138 query mà mean chỉ 0,907 — đắt hơn density và vẫn thua. Đổi thứ tự quét cùng instance làm tỉ số dao động spread trung bình 0,163 (max 0,306): threshold không có khái niệm "ứng viên tốt nhất", ai đến trước ăn trước.
- **Chế độ instance quyết định mẹo nào có giá**: ngân sách tí hon (6% tổng cost) là nơi singleton thật sự cứu — density mean 0,936/min 0,600, density+singleton 0,995/0,792, seed 1 đạt 1,000 mọi ca; ngân sách thường thì singleton không bao giờ thắng density trong 40 ca. Cost lệch 0,05–5: density 0,981 thắng gain 0,961. Set dày (mỗi item phủ 50% vũ trụ) mọi thuật toán đều 1,000 — bão hòa coverage làm bài toán tầm thường, benchmark trên instance dày không phân biệt được thuật toán.
- **Nhiễu oracle**: marginal nhân `exp(N(0,sigma))`, sigma=0,2/0,5/1,0 kéo mean density 0,982 xuống 0,977/0,964/0,901 (min 0,680 ở sigma=1); lặp mỗi query 4 lần lấy trung bình cứu sigma=1 về 0,948 và sigma=0,5 về 0,983, giá query gấp ~3,8 lần. Lặp query là cách mua lại bảo đảm bằng query — cùng một đồng tiền paper đếm.

Giới hạn: coverage có trọng số là một họ submodular (hàm tổng quát có thể khó hơn, đúng chỗ cận dưới `Omega(n^{4/3})` của paper sống), n nhỏ cho oracle chính xác, không tái hiện thuật toán `O(n^2)`/`O(n^3)` của paper vì abstract thiếu construction — bản mô phỏng đo họ greedy cổ điển mà paper cải tiến. 24 test mới: oracle đối chiếu liệt kê ngây thơ, diminishing returns ngẫu nhiên, đếm query, ba bẫy dạng đóng + eps co, instance chặt dạng đóng/tiến về cận/OPT=k, lazy trùng density và rẻ query, density thắng gain, liệt kê cải thiện và tốn query, singleton cứu ngân sách tí hon, unit-cost trên cận, khả thi mọi thuật toán, threshold rẻ-yếu/nhạy thứ tự/tau khổng lồ, nhiễu và lặp query, query scaling. Tổng 1.779 test pass (1.757 unittest + 22 pytest-style).

## v0.98.0 — (1,2)-TSP k-Opt: tỉ lệ 11/10 sống ở đồ thị thưa, ILS rẻ hơn lân cận lớn (mô phỏng arXiv:2612.22863)

Paper "Improved Approximation Ratio for the (1,2)-TSP via an Asymptotically Tight Analysis of k-Opt" (Zhong, nộp 2026-12-14): mọi cạnh tốn 1 hoặc 2, tỉ lệ tốt nhất trước đó 8/7, k-Opt đạt tối đa `11/10 + O(1/log k)` khớp cận dưới 11/10 cho mọi k cố định. Abstract không nêu construction cận dưới, nên bản mô phỏng đo cơ chế bằng oracle Held-Karp chính xác và instance trồng chu trình Hamilton (OPT = n đúng). Điểm mấu chốt của chi phí {1,2}: chi phí tour `= n + t` với t là số cạnh chi phí 2, tỉ lệ `= (n+t)/(n+t*)` — toàn bộ bài toán là đếm cạnh 2 thừa; chạm 11/10 nghĩa là thừa khoảng một cạnh 2 mỗi mười đỉnh. k-Opt ở đây là lân cận đầy đủ (cắt tối đa k cạnh, nối lại mọi hoán vị + lật đoạn), delta chỉ tính trên cạnh biên, đếm reconnection thật sự xét sau prune "cắt toàn cạnh 1 thì không cải thiện được". Benchmark `bench_tsp12_kopt.py` 7 phần (~94 giây).

Số liệu:

- **2-Opt kẹt quanh 11/10 ngay trên instance ngẫu nhiên thưa, và không tự khỏi khi n lớn**: chu trình trồng + cạnh thừa xác suất p, tour khởi đầu ngẫu nhiên — n=50, p=0,02: t thừa mean 5,17 (max 8), tỉ lệ 1,1033; p=0,05: 1,0867; n=30 p=0,05: 1,0900; n=20 p=0,05: 1,0983. t thừa tăng tuyến tính theo n nên tỉ lệ đứng yên ~1,09–1,10 thay vì pha loãng — đúng thang cận dưới 11/10 của paper, xuất hiện không cần construction đối kháng. Mật độ bẫy có đỉnh ở giữa: quá thưa (p=0,02, n=20: 1,0583) hay quá dày (p=0,1, n=50: 1,0473) đều ít kẹt hơn p~0,05. Trên G(12,p) không trồng (OPT Held-Karp): 2-Opt mean 1,031–1,055, max 1,154.
- **3-Opt gỡ gần hết nhưng giá evaluation gấp ~45 lần**: cùng instance trồng n=30 p=0,05, 3-Opt t mean 1,00 (tỉ lệ 1,0333) so 2-Opt 2,70 (1,0900), nhưng 236.113 evaluation so 5.148. t thừa của 3-Opt gần như không tăng theo n (0,33–1,00 ở n=20–30) nên tỉ lệ của nó pha loãng dần — phù hợp trực giác `O(1/log k)` chỉ là phần dư tiệm cận. 4-Opt trên G(12,p) đạt mean 1,000–1,003 với ~39.831–76.103 evaluation, gấp ~140 lần 2-Opt. Candidate mỗi lượt quét: n=30, k=2/3/4/5 là 870 / 33.350 / 1.348.790 / 56.071.094 — lân cận đầy đủ nổ theo giai thừa, k lớn chỉ khả thi nhờ prune và cấu trúc, không nhờ quét chay.
- **Prune đặc sản {1,2} chỉ mua hệ số 2–3**: cắt toàn cạnh 1 bị loại không xét, nhưng phần reconnection thật sự phải xét vẫn là 0,32 (2-Opt) tới 0,56–0,63 (3/4-Opt) candidate mỗi lượt. First-improvement rẻ hơn best-improvement 6–8 lần evaluation (n=30: 669 so 5.097) và không tệ hơn — thậm chí tốt hơn ở n=20 (t 1,52 so 2,00) vì đường đi phụ thuộc thứ tự, bước tham lam nhất không dẫn tới cực tiểu cục bộ tốt nhất. Escalate 2→3 (chạy 2-Opt tới cực tiểu rồi mới mở 3-Opt) rẻ hơn 3-Opt trực tiếp ~10 lần (23.325 so 233.857 evaluation ở n=30) với t tương đương (1,16 so 1,04): phần lớn nước 3-Opt xét trên tour còn xa cực tiểu là lãng phí.
- **Kick rẻ thắng lân cận lớn**: n=30 p=0,05 trồng — ILS double-bridge + 2-Opt 30 vòng đạt t mean 0,60 với 13.756 evaluation, tốt hơn cả escalate 2→3 (1,35; 23.639) và 3-Opt trực tiếp (0,95; 234.574, đắt gấp 17 lần ILS). Restart 2-Opt first-improvement 10 lần: t 1,30 với 7.157 evaluation. Or-opt một mình tệ hơn 2-Opt (t 4,44 so 3,12 ở n=30) dù là tập con của 3-Opt, nhưng ghép sau 2-Opt thì cải thiện thật (3,12 → 2,56). Bài học thực hành ngược với hướng lý thuyết của paper: ngân sách evaluation cố định thì đa dạng hóa đường đi (kick/restart) mua nhiều hơn mở rộng lân cận.
- **Săn bẫy đối kháng bằng hill-climbing yếu hơn instance ngẫu nhiên ở thang lớn**: giữ OPT = n, đột biến cạnh thừa + tour khởi đầu, chấp nhận bước ngang — bẫy tệ nhất tìm được cho 2-Opt có t thừa đúng 3 ở mọi n=10/12/15/20 (tỉ lệ 1,300 → 1,150, pha loãng theo n), 3-Opt t thừa 1, 4-Opt ở n=12 không tìm được bẫy nào. Hill-climbing từng cạnh không dựng nổi gadget lặp lại mà cận dưới 11/10 cho k cố định cần; trong khi đó instance trồng ngẫu nhiên n=50 đã cho t thừa mean 5,17. Cực tiểu cục bộ tệ là hiện tượng tập thể của nhiều gadget nhỏ, không phải một cấu trúc đơn lẻ dễ leo tới.
- **Họ cấu trúc tách rõ**: band w=2 và lưới 4x5 (đều có chu trình Hamilton, OPT=20) kẹt cả 3-Opt (mean 21,07 và 20,67, max 22) — hình học đều tạo cực tiểu cục bộ bền; chu trình thuần 3-Opt gỡ sạch (20,00) nhưng 2-Opt kẹt tới 24; K5,15, K10,10 và clique rời 7+7+6 mọi phương pháp đều tối ưu ngay và cận dưới (mất cân bằng hai phía |15-5|=10 cho K5,15; số thành phần 3 cho clique rời) khớp OPT đúng. Cận dưới thành phần/bậc/hai phía trên G(14,p) gần như chặt: khoảng cách tới OPT mean 0,02–0,56 tùy p. Heuristic dựng tour + 2-Opt polish hội tụ cùng một mức ~1,04–1,05 ở p=0,2 bất kể khởi đầu NN/insertion/greedy-cạnh/ngẫu nhiên (1,042/1,051/1,046/1,043) — polish xóa gần hết lợi thế của khởi đầu thông minh, phần còn lại là bẫy của chính 2-Opt.

Giới hạn: n nhỏ cho oracle chính xác và lân cận k-Opt đầy đủ (k>=4 chỉ tới n=20), không tái hiện construction cận dưới 11/10 của paper vì abstract thiếu chi tiết, hill-climbing bẫy là tìm kiếm cục bộ yếu nên "không tìm thấy bẫy" không phải chứng minh không có. 26 test mới: Held-Karp đối chiếu brute-force, chi phí n+t, OPT trồng, đồ thị rỗng/đầy đủ, chứng nhận cực tiểu cục bộ độc lập, first/best, escalate đơn điệu, prune toàn cạnh 1 bằng 0 evaluation, công thức candidate, Or-opt/double-bridge/ILS, hai phía/clique/chu trình/band/lưới dạng đóng, cận dưới không vượt OPT, heuristic dựng tour, bẫy hill-climb có chứng nhận, tất định. Tổng 1.805 test pass (1.783 unittest + 22 pytest-style).

## v0.99.0 — Steiner tree: rào ln 4, moat đối xứng trùng MST và 1-Steiner gần tối ưu (mô phỏng arXiv:2612.21415)

Paper "From Steiner Forest to Steiner Tree: Breaking the ln 4 Barrier" (Hajiaghayi & Hajiaghayi, nộp 2026-12-14): thuật toán xác định đa thức đạt tỉ lệ `ln 4 - eps0` cho Steiner tree vô hướng, phá mốc ln 4 của Byrka–Grandoni–Rothvoß–Sanità (STOC 2010) bằng witness tree thích ứng, chiết khấu tiềm năng harmonic và bounded-component local search. Abstract không nêu construction hay eps0, nên bản mô phỏng không tái hiện thuật toán của paper mà đo cơ chế nó phải vượt: oracle Dreyfus–Wagner chính xác (đối chiếu branch-and-bound liệt kê cạnh) so với MST metric closure, shortest-path heuristic (SPH), primal-dual moat-growing Goemans–Williamson (bản đối xứng và bản có gốc), 1-Steiner chèn lặp nút Steiner, và bounded-component local search liệt kê tập con terminal cỡ <= K với thành phần tối ưu từ oracle. Benchmark `bench_steiner_tree.py` 7 phần (~20 giây).

Số liệu:

- **Họ sao chặt tách rõ ai thấy nút Steiner**: k terminal lá nối tâm trọng số 1, cạnh trực tiếp 2-1/k — MST/SPH/GW (cả hai bản) đều trả (2-1/k)(k-1), tỉ lệ 1,4400 ở k=5, 1,7100 ở k=10, 1,9256 ở k=40 tiến tới 2, trong khi 1-Steiner chèn tâm là tối ưu đúng mọi k và cận dưới dual/MST-LB đều bằng k-1/2 (cách OPT đúng 1/2). Họ hai tâm (12 terminal, OPT=13) cùng mẫu: MST/SPH/GW 20,90 (1,6077), 1-Steiner 13,00. Rào ln 4 ~ 1,386 nằm giữa: heuristic cổ điển vượt nó dễ dàng trên cấu trúc có tâm, nhưng chỉ cần nhìn thấy nút Steiner là sụp về 1.
- **Moat đối xứng trùng MST ở vị trí tổng quát**: trên mọi họ ngẫu nhiên (uniform/loguniform/bimodal/Euclidean/lưới/cây trồng, 40 instance mỗi họ) chi phí GW đối xứng bằng MST từng instance — mean/max trùng hệt (ví dụ lưới jitter 1,0396/1,2060 cả hai). Bản GW có gốc cổ điển thì khác nhưng tệ hơn: mean 1,028–1,070, max tới 1,4056 (bimodal, 3% instance vượt ln 4) so MST max 1,1269 cùng họ. Primal-dual ở đây mua cận dưới dual chứ không mua cây tốt hơn MST.
- **1-Steiner gần như tối ưu trên instance ngẫu nhiên, LS thành phần thì không**: tỉ lệ mean 1-Steiner 1,0000–1,0004, max 1,0171 trên 6 họ; bounded-component LS K=3 từ MST chỉ đạt mean 1,0000–1,0248 và trên lưới max vẫn 1,2060 (không gỡ được instance tệ nhất), tệ hơn 1-Steiner ở 5/6 họ. Trên họ hai tâm LS cần K=4 mới chạm OPT (K=2 đứng yên 20,90, K=3 còn 13,90) với 3.124 candidate, trong khi 1-Steiner tối ưu bằng cách chèn hai tâm lần lượt. Trên instance ngẫu nhiên k=7, LS K=2/3/4 cho cùng mean 1,0014 — tăng K chỉ tăng candidate (30 → 76 → 124) không mua thêm chất lượng. Candidate mỗi vòng nổ tổ hợp theo k: K=3 là 165/1.330/10.660/85.320 ở k=10/20/40/80.
- **Tỉ lệ thật xa dưới ln 4 trên instance ngẫu nhiên, nhưng chứng nhận thì không**: MST mean 1,007–1,040, max 1,2060 trên 6 họ, 0% vượt ln 4; SPH nhỉnh hơn MST một chút (mean 1,004–1,020) và best-of-starts SPH đạt mean 1,0001 (spread theo điểm bắt đầu mean 1,0125, max 1,1939). Ngược lại cận dưới yếu hơn nhiều: OPT/dual-LB mean 1,30–1,52, OPT/MST-LB mean 1,46–1,66; chứng nhận dual cho cây tốt nhất mean 1,2134 ở k=3 phình tới 1,5860 ở k=9 (max 1,7145) dù tỉ lệ thật của MST chỉ ~1,01–1,02. Khoảng cách tới ln 4 trong thực hành nằm ở chứng nhận/cận dưới, không nằm ở chất lượng cây heuristic tìm được.
- **Săn bẫy hill-climbing trọng số**: từ đồ thị ngẫu nhiên n=10 k=5, bẫy tệ nhất cho MST/SPH/GW là 1,2145 và LS K=3 gỡ sạch về 1,0000; từ cấu trúc sao k=7 leo được 1,5918 → 1,6330, hai tâm k=8 leo 1,4778 → 1,5866, còn 1-Steiner không leo nổi khỏi 1,0000 ở cả hai cấu trúc (200 bước nhiễu trọng số). Bẫy của heuristic mù nút Steiner là cấu trúc tâm, không phải nhiễu trọng số.
- **Chi phí thang**: n=160 k=80 đồ thị thưa — SPH 29 ms, MST 85 ms, GW 137 ms, 1-Steiner 756 ms (mỗi vòng chèn quét mọi nút Steiner với một MST metric). 1-Steiner đắt nhất nhưng vẫn dưới 1 giây ở thang này và là bản duy nhất gần tối ưu nhất quán.

Giới hạn: oracle Dreyfus–Wagner chỉ tới k khoảng 10 terminal nên instance ngẫu nhiên nhỏ (n=14–16), không tái hiện witness tree/chiết khấu harmonic của paper vì abstract thiếu chi tiết, hill-climbing bẫy là tìm kiếm cục bộ yếu. 29 test mới: DW đối chiếu branch-and-bound, dạng đóng họ sao/đường/vòng/cây nhị phân, GW đối xứng trùng MST, GW có gốc hợp lệ + dual <= OPT + primal <= 2 dual, LS đơn điệu theo K và K=k chạm OPT, tính hợp lệ mọi heuristic, bẫy hill-climb có chứng nhận. Tổng 1.834 test pass (1.812 unittest + 22 pytest-style).

## v1.0.0 — d-clique unit disk: ball floor(d/2) thua theo tính chẵn lẻ, greedy gần như luôn tối ưu (mô phỏng arXiv:2612.23285)

Paper "Maximum d-Clique in Unit Disk Graphs: A Constant-Factor Approximation Algorithm for Arbitrary d" (Das & Paul, nộp 2026-12-14): `d`-clique là tập đỉnh mọi cặp cách nhau tối đa `d` trong đồ thị; trên đồ thị tổng quát chỉ có xấp xỉ `O(sqrt(n))` và xấp xỉ tốt hơn `n^{1/2-eps}` là NP-hard với mọi `d >= 2` cố định. Trên unit disk graph, ball bán kính `floor(d/2)` lớn nhất đạt hệ số 13,2 khi `d` chẵn và 250,8 khi `d` lẻ >= 3, và paper cho thuật toán đa thức 13,2 cho mọi `d >= 2` chỉ dùng danh sách kề. Abstract không nêu thuật toán phía lẻ nên bản mô phỏng không tái hiện nó; thay vào đó oracle branch-and-bound (tô màu kiểu Tomita trên lũy thừa đồ thị `G^d`, đối chiếu brute-force tập con) đo tỉ lệ thật của ball và ba cách sửa tự nhiên: hợp hai ball quanh hai tâm kề nhau (two-ball, chỉ có nghĩa khi `d` lẻ), ball `ceil(d/2)` tỉa xung đột rồi mở rộng (ceil-prune), và greedy expansion từ từng đỉnh trên `G^d`.

Số liệu:

- **Tính chẵn lẻ là toàn bộ câu chuyện ở bẫy hai cụm**: hai cụm `k` điểm ở hai đầu chuỗi dài `d` bước, toàn bộ `2k+d-1` điểm là `d`-clique. `d` chẵn tâm giữa chuỗi phủ cả hai cụm, tỉ lệ ball đúng 1,000 mọi `k`; `d` lẻ mọi ball phủ tối đa một cụm, tỉ lệ `(2k+d-1)/(k+d-1)` tiến tới 2 (d=3: 1,714/1,909/1,968 ở k=5/20/60; d=7, k=60: 1,909). Two-ball, greedy và ceil-prune đều khôi phục OPT đúng ở mọi `d` lẻ của họ này — hợp hai ball tâm kề nhau chính là miếng vá rẻ nhất cho phía lẻ.
- **Vòng tròn là họ xấu nhất tìm được, vẫn xa mốc paper**: vòng bán kính r=1,0, n=60 có đường kính đồ thị đúng 3 nên OPT d=3 là cả vòng, ball bán kính 1 chỉ phủ một cung 21 điểm, tỉ lệ 2,857; r=0,8 cho 2,400 ở d=3 và 1,241 ở d=4; r=0,65, d=2 cho 1,82. Hill-climbing tọa độ (n=24, 200 bước, oracle mỗi bước) chỉ leo tới 1,273 (d=2), 2,100 (d=3), 1,643 (d=4), 1,917 (d=5) — mốc chứng minh 13,2/250,8 lỏng hơn thực nghiệm một bậc độ lớn ở thang này, phần lớn khoảng cách nằm ở phép đếm đóng gói của chứng minh chứ không ở instance xấu thật.
- **Ngẫu nhiên: phía lẻ thua có hệ thống, phía chẵn gần như không**: n=40, bốn mật độ, 12 lần mỗi ô — ball mean 1,000–1,025 khi d chẵn (max 1,200 ở một ô thưa d=4) nhưng 1,285–1,599 khi d=3 và 1,000–1,296 khi d=5 (max 1,765). Two-ball kéo phía lẻ xuống mean 1,000–1,152 (max 1,250); ceil-prune mean 1,000–1,005 mọi ô; greedy-from-each tối ưu đúng trên mọi ô, và trên 300 instance ngẫu nhiên riêng cũng không thua lần nào. Cụm Gaussian, clique trồng + nhiễu: ball đã tối ưu. Lưới 7x7 spacing 0,6: d=3 tỉ lệ 1,778, d=4 đúng 1,000 — chẵn lẻ lặp lại ở mọi họ.
- **Greedy gần như luôn tối ưu nhưng đắt; ball rẻ**: n=800, d=4 — ball 26 ms, two-ball 41 ms, greedy-from-each 22,78 giây (gấp ~850 lần ball) cho cùng đáp án tối ưu ở instance đó; n=3.200 ma trận khoảng cách BFS toàn cặp đã tốn 14,12 giây trong khi ball/two-ball chỉ 0,4–0,7 giây. Bài học chi phí thật: thuật toán của paper chỉ dùng danh sách kề và tránh được cả ma trận khoảng cách, còn greedy thắng chất lượng bằng cách trả giá bậc hai–ba.
- **Đồ thị tổng quát: hình học là thứ cứu ball**: đồ thị liên thuộc mặt phẳng xạ ảnh bậc q có tập điểm là 2-clique cỡ q^2+q+1 trong khi ball bán kính 1 lớn nhất chỉ q+2 đỉnh — tỉ lệ 1,750/2,600/4,429/6,333/10,231 ở q=2/3/5/7/11, tăng như sqrt(n) đúng tinh thần cận tổng quát. Greedy-from-each vẫn tối ưu đúng ở cả năm bậc; ceil-prune kẹt đúng bằng ball (d=2 thì ceil = floor, hạt giống ball đã maximal nên mở rộng không thêm được gì) — hạt giống quyết định hơn luật mở rộng.
- **Chứng nhận tô màu lỏng đúng chỗ ball thua**: cận trên tô màu tham lam của `G^d` gần khớp tỉ lệ thật trên instance ngẫu nhiên phía lẻ (certUB/ball mean 1,612 so tỉ lệ thật 1,599 ở side=3, d=3) nhưng lỏng trên vòng (UB=39 so OPT=21 ở r=1,0, d=2; UB=21 so OPT=15 ở r=0,8, d=2) — chứng nhận được tỉ lệ tốt ở nơi tỉ lệ vốn đã tốt.

Giới hạn: oracle chỉ tới n khoảng 60–130 tùy mật độ nên tỉ lệ xấu nhất là cận dưới thực nghiệm, không phải cận trên; hill-climbing tọa độ là tìm kiếm cục bộ một điểm mỗi bước, cấu hình xấu thật của chứng minh đóng gói (nếu có) có thể cần nhiều cụm ở nhiều thang khoảng cách mà họ instance ở đây chưa chạm; greedy-from-each tối ưu trên mọi instance đã thử không phải bảo đảm — một ca cụm trên vòng (K=8, R=1,4, d=4) cho tỉ lệ 1,03, và trên đồ thị tổng quát max-clique tham lam thua tùy ý. Benchmark `bench_d_clique.py` 7 phần chạy khoảng 124 giây.

## v1.1.0 — DFVS: rào giai thừa, hệ số nhánh bằng girth và giá của chọn chu trình (mô phỏng arXiv:2612.23251)

Paper "When Recursion is Better than Permutation: Breaking the Factorial Barrier for Directed Feedback Vertex Set" (Lokshtanov, Ramanujan & Saurabh, nộp 2026-12-14): DFVS là tập đỉnh nhỏ nhất xóa đi để digraph thành DAG. Từ 2008 bài toán FPT với thuật toán `4^k k! n^O(1)`, giai thừa đến từ đoán thứ tự topo của tối đa `k+1` terminal sau khi xóa và sống sót gần hai thập kỷ; paper đạt `2^{O(k(1+log* k))} (n+m)` thời gian, bộ nhớ đa thức, bằng separator sơ cấp. Abstract không nêu thuật toán separator nên bản mô phỏng không tái hiện nó; thay vào đó oracle brute-force tập con và DP tập con `2^n` (tập con acyclic lớn nhất) đối chiếu bounded search tree (BST) rẽ nhánh xóa từng đỉnh trên một chu trình, đếm nút đệ quy theo họ instance dạng đóng và ngẫu nhiên, cộng greedy bậc in*out, thứ tự Eades và bảng số mũ lý thuyết.

Số liệu:

- **Hệ số nhánh đúng bằng girth, và bất đối xứng khả thi/thiếu-một là cực đoan**: `c` vòng rời độ dài `L` (OPT=c) — ngân sách `c` đi thẳng nhánh đầu tiên hết `c+1` nút, ngân sách `c-1` phải bác bỏ mọi tổ hợp nên đúng `(L^c-1)/(L-1)` nút (L=c=6: 9.331 nút so 7). Cận dưới đóng gói chu trình rời nhau giết instance này ngay ở gốc (1 nút, packing = c = OPT), tách SCC còn 17 nút — hai kỹ thuật tỉa rẻ nhất sụp cây đệ quy đúng ở họ mà rẽ nhánh ngây thơ tệ nhất theo `L`.
- **Ba họ dạng đóng, ba hệ số nhánh**: lưới hai chiều (DFVS = vertex cover, girth 2) nút thiếu-ngân-sách đúng `2^k-1` (k=15 ở lưới 5x6: 32.767) và greedy/packing đều chạm OPT trừ packing lưới 5x6 hụt một (14 so 15); tournament ngẫu nhiên girth 3 nút đúng `(3^k-1)/2` mọi lần đo (k=11, n=18: 88.573) trong khi packing LB chỉ 4–5 so OPT 9–11 — cận đóng gói mù đúng chỗ girth nhỏ mà chu trình chồng nhau dày; DAG trồng `k` hub phản hồi OPT đúng `k`, nút `2^k-1`, greedy tối ưu, nhưng lõi sau bóc nguồn/giếng là 41–47/43–47 đỉnh — kernel bóc nguồn/giếng gần như không thu nhỏ được gì khi `k` nhỏ mà hub nối khắp nơi.
- **Chọn chu trình rẽ nhánh quan trọng hơn mọi thứ khác ở đồ thị ngẫu nhiên**: n=16–22, p=0,15–0,25, ngân sách thiếu một — rẽ nhánh trên chu trình DFS đầu tiên tốn mean 526–10.482 nút (max 56.512), chu trình ngắn nhất mean 42–155 (cắt 10–68 lần), thêm cận đóng gói mean còn 6–26 (cắt tiếp khoảng 6–10 lần). Chu trình DFS dài tùy tiện là lựa chọn mặc định của cài đặt ngây thơ và nó trả giá hệ số nhánh bằng độ dài chu trình tình cờ gặp.
- **Heuristic: greedy tốt ngẫu nhiên, sụp ở bẫy và tournament**: greedy in*out tỉ lệ mean 1,087–1,289 trên đồ thị ngẫu nhiên, Eades + vertex cover cung ngược thua greedy ở đó (1,255–1,346) nhưng thắng ở tournament (10–11 so greedy 13–14, OPT 9–10); hill-climbing lật cung n=12 săn được bẫy greedy tỉ lệ 2,25 (OPT 4, greedy 9) — khoảng cách greedy/OPT trên instance ngẫu nhiên không nói gì về instance đối kháng.
- **DP `2^n` thắng tournament theo thời gian thật dù nhiều trạng thái hơn**: n=20 tournament BST 265.720 nút tốn 8,56 giây, DP 1.048.576 trạng thái tốn 1,64 giây — mỗi nút BST dựng lại adjacency + bóc lõi + tìm girth nên đắt gấp khoảng 20 lần một trạng thái DP bitmask; ngược lại lưới 4x5 BST 1.023 nút/20 ms thắng DP 1,71 giây gấp 84 lần. Đếm nút và đếm trạng thái không so trực tiếp được nếu không nhân chi phí mỗi đơn vị.
- **Số mũ: rào giai thừa chỉ cắn từ k vừa**: với hằng số ẩn đặt bằng 1, `log2(4^k k!)` = 16,9 nhỏ hơn `k(1+log* k)` = 20 ở k=5, vượt từ k=10 (41,8 so 40), tỉ lệ số mũ 1,17 ở k=15, 1,26 ở k=50, 1,45 ở k=100, 1,65 ở k=200 — đóng góp của paper là tiệm cận và hằng số ẩn trong `O(k(1+log* k))` quyết định điểm giao nhau thực tế; số thứ tự terminal phải đoán `(k+1)!` đã là 39.916.800 ở k=10.

Giới hạn: BST ở đây là bản cổ điển không separator, không iterative compression thật — số nút đo được là trần của kỹ thuật rẽ nhánh ngây thơ chứ không phải thuật toán của paper; oracle DP chỉ tới n=20 trong benchmark (2^20 trạng thái) và brute-force n<=22 nên tỉ lệ heuristic là trên instance nhỏ; chi phí mỗi nút BST phụ thuộc cài đặt Python dựng lại adjacency, bản tăng dần (incremental) sẽ đổi hằng số nhưng không đổi thứ tự hệ số nhánh. Benchmark `bench_dfvs.py` 7 phần chạy khoảng 60 giây.

## v1.2.0 — Kiểm chứng an toàn policy ensemble cây bằng BDD: thứ tự biến, frontier và unsafe ẩn do trượt (mô phỏng arXiv:2612.20649)

Paper "Safety Verification of Additive Tree Ensemble Policies via Symbolic Search" (Schubert, Steinmetz & Höller, nộp 2026-12-13): policy planning nondeterministic học bằng ensemble cây cộng điểm; biểu diễn BDD gọn của tập trạng thái policy chạm tới, dựng BDD vùng quyết định của policy, ghép symbolic search, và đan xen dựng vùng tăng dần giới hạn theo frontier tìm kiếm hiện tại để vượt state-of-the-art trên benchmark planning rời rạc (abstract không nêu số liệu). Bản mô phỏng tự cài ROBDD từ đầu (unique table, apply AND/OR/XOR, negate, restrict, lượng tử tồn tại, đổi tên biến, sat_count) trên gridworld: policy ensemble cây split x/y cộng điểm lá theo 4 hành động, kết cục nondeterministic gồm dự định + trượt ngang hai phía + đứng yên, goal hấp thụ. Reachable symbolic dùng frontier BDD và image qua transition relation `T_a(current, next)` + lượng tử biến current + đổi tên next, đối chiếu BFS tường minh.

Số liệu:

- **Symbolic trùng tường minh tuyệt đối, kể cả lớp đầu chạm unsafe**: 60/60 instance ngẫu nhiên 12x12 (8 cây depth 3 hướng goal, 6 ô unsafe) khớp verdict, lớp BFS đầu tiên chạm unsafe và |reached|; vùng quyết định 4 hành động rời nhau phủ kín lưới và khớp argmax từng ô. Đây là điều kiện tiên quyết của mọi kiểm chứng symbolic — và nó giữ được vì BDD là biểu diễn chính xác, không xấp xỉ.
- **Thứ tự biến quyết định tất cả, và không có thứ tự thắng tuyệt đối**: equality x==y 12 bit xen kẽ 36 node so chặn khối 12.285 (341 lần, tỉ lệ nhân ~4 mỗi bit thêm); transition relation 32x32 xen kẽ cặp current/next 62–66 node/hành động so chặn khối 3.802–4.066 (khoảng 60 lần). Nhưng trên tập ô: đường chéo x==y và x<y thích xen kẽ (64x64: 18/17 node so 189/126), disk và border thích chặn khối (103/22 so 203/57), tập ngẫu nhiên nửa ô phình ~739 node bất kể thứ tự. Checkerboard — ứng viên "khó" trực giác — chỉ là XOR hai bit thấp nhất: đúng 3 node ở mọi cỡ lưới và mọi thứ tự; sọc dọc 1 node.
- **Vùng quyết định gọn hơn tổ hợp lá nhiều bậc độ lớn**: 32x32, 1 cây depth 2/4/6 vùng mean 24/96/268 node; 10 cây depth 4 là 420 node so 5,86e11 tổ hợp lá; 40 cây depth 5 là 547 node (so 1.024 ô) so 2,61e57 tổ hợp lá. Liệt kê tổ hợp lá của các cây — cách dựng vùng ngây thơ theo từng cây — chết ngay từ 5 cây depth 3 (3,28e4 tổ hợp), trong khi BDD vùng tăng chậm theo cỡ ensemble và bão hòa dưới số ô. Policy hướng goal mạnh (goal_weight=2) giết hẳn hai hành động tây/nam: vùng của chúng rỗng.
- **Frontier-constrained chỉ tiết kiệm khi reachable thật sự hẹp**: dựng vùng giới hạn theo frontier cắt đánh giá policy 1.024 xuống 57 (deterministic, node vùng 298 xuống 76) và 28 khi có tường; nhưng trượt ngang + đứng yên làm reachable phủ kín 1.024/1.024 ô nên tiết kiệm về đúng 0, tường dài khôi phục một phần (852/1.024, node vùng 275/298). Đóng góp "đan xen theo frontier" của paper mua được đúng phần trạng thái policy không chạm tới — nondeterminism càng mạnh, phần đó càng nhỏ.
- **Unsafe ẩn do trượt là hiện tượng thường, không phải ca biên**: 26/60 policy an toàn nếu chỉ xét chuyển động dự định nhưng unsafe khi có trượt ngang (60/60 unsafe dưới trượt với 6 ô unsafe ngẫu nhiên trên 144 ô). Kiểm chứng deterministic trên policy nondeterministic bỏ sót gần nửa số ca unsafe trong họ instance này; đường phản ví dụ trích từ BFS tường minh kiểm chứng được từng bước.
- **Chi phí ẩn nằm ở manager, không ở BDD cuối**: reachable symbolic 64x64 peak frontier chỉ 189 node (lớp lớn nhất 64 ô — frontier dạng dải chéo tốn khoảng 3 node/ô) nhưng manager phình 93.138 node và 145.925 apply call vì node trung gian của apply không được thu gom; dựng BDD bằng OR từng cube tạo manager 1.097 node cho vùng cuối 80 node ở 32x32, trong khi đệ quy Shannon chia theo biến tạo đúng 80. Kích thước BDD báo cáo trong paper là cận dưới của bộ nhớ thật nếu không có GC node.

Giới hạn: gridworld nhỏ (tới 64x64) với split chỉ trên x/y nên lá cây là hình chữ nhật — feature tổng quát hơn sẽ làm vùng phức tạp hơn; vùng quyết định ở đây dựng từ bảng chân trị toàn lưới rồi cắt theo frontier (đếm đánh giá policy), chưa dựng tăng dần từ cấu trúc cây như paper; manager không có GC nên số node manager là trần của cài đặt này, không phải của BDD nói chung. Benchmark `bench_safety_bdd.py` 7 phần chạy khoảng 7 giây.

## v1.3.0 — Graphic TSP subcubic: mốc 17/13, heuristic cổ điển đứng ở đâu (mô phỏng arXiv:2612.25813)

Paper "A 17/13-Approximation for the Subcubic Graphic TSP" (Wigal & Yoo, nộp 2026-12-16): thuật toán đa thức tìm closed walk thăm mọi đỉnh trên đồ thị liên thông bậc tối đa 3 với độ dài tối đa 17/13 ≈ 1,308 lần tối ưu, dưới integrality gap 4/3 của relaxation subtour elimination. Abstract không nêu construction nên bản mô phỏng không tái hiện thuật toán của paper; thay vào đó đo heuristic cổ điển so với hai mốc đó bằng oracle chính xác: DP trên (vị trí, mask đã thăm) đối chiếu Held–Karp trên metric closure (trùng nhau trên mọi instance kiểm), walk gấp đôi cây DFS, cây khung + T-join tối ưu (matching trên metric closure của đỉnh bậc lẻ), Christofides trên metric closure, nearest-neighbor + 2-opt, best-of-k cây khung ngẫu nhiên (Prim ngẫu nhiên/Wilson), cận dưới cầu n + số cầu − 1, và hill-climbing hoán đổi cạnh giữ bậc để săn worst-case.

Số liệu:

- **OPT/n của cubic bridgeless nhỏ thấp xa dưới 4/3 — cái khó là tỉ lệ heuristic, không phải OPT**: cubic ngẫu nhiên n=10–16 Hamiltonian 238/240 instance (OPT = n), OPT lớn nhất gặp là n+1; hill-climbing săn OPT/n trên đồ thị bridgeless chỉ tới 11/10 ở n=10 (Petersen), 13/12, 15/14. Integrality gap 4/3 là điểm yếu của LP relaxation chứ không phải độ dài walk tối ưu so với n trên các instance này.
- **NN + 2-opt trên metric closure gần như tối ưu nhưng không có bảo đảm**: tỉ lệ mean 1,000–1,004, max 1,083 trên cubic ngẫu nhiên n=10–16, tối ưu đúng trên Petersen (11) nhưng kẹt 18 so OPT 16 trên GP(8,3); hill-climbing bẫy NN+2-opt ở n=14 chỉ đẩy được tới 1,071–1,143. Ở quy mô lớn một start duy nhất vẫn cho độ dài/n 1,06–1,11 tại n=50–400.
- **Christofides và tree+T-join đứng quanh mốc 17/13 và thường vượt**: cubic ngẫu nhiên n=16 Christofides mean 1,267 nhưng vượt 17/13 ở 47% instance (max 1,375), tree+T-join cây DFS mean 1,326 vượt ở 90%; n=400 Christofides 1,458n, treeDFS 1,460n. Hill-climbing tìm được instance n=14 mà Christofides và treeDFS cùng đạt tỉ lệ 1,429 = 10/7 — bảo đảm 1,5 của Christofides là thật, mốc 17/13 cần thuật toán của paper chứ không đến từ heuristic cổ điển.
- **Chọn cây khung quan trọng hơn T-join**: cây đơn DFS mean/n 1,325 so Prim ngẫu nhiên 1,253 và Wilson uniform 1,256 (n=16); best-of-k cây Prim cải thiện chậm — k=1/20/100/500 cho best/n mean 1,259/1,134/1,106/1,044 ở n=16 và 1,295/1,170/1,130/1,080 ở n=20, vẫn thua NN+2-opt một start. Walk gấp đôi cây DFS tỉ lệ 1,80–1,875 trên cubic ngẫu nhiên nhưng tối ưu đúng trên cây.
- **Cầu và đỉnh bậc 2 mới là nơi OPT/n lớn**: cây nhị phân OPT = 2n−2 chạm cận cầu; cactus chuỗi t tam giác OPT = 5t−2 (OPT/n → 5/3) trong khi cận cầu chỉ 4t−2, khoảng cách đúng t; hai khối Petersen nối một cầu OPT 26 so cận 22 (thành phần không Hamiltonian tự cộng thêm). Subdivide mỗi cạnh Petersen s lần: construction 11+21s trên n=10+15s, oracle xác nhận chặt tại s=1 (32/25 = 1,280), tỉ lệ tiến tới 1,4 khi s lớn — đỉnh bậc 2 ép walk phải trả detour cho cạnh không dùng.
- **Subcubic ngẫu nhiên**: thêm cạnh với xác suất 0,3/1,0 vào cây bậc ≤3 đưa OPT/n mean từ 1,857 (cây thuần) xuống 1,089/1,014, OPT vượt cận cầu mean 0,90/0,20; mọi heuristic trừ DFS gấp đôi đều tối ưu đúng trên cây thuần.

Giới hạn: oracle DP chỉ tới n≈16 (riêng Petersen subdivided n=25 chạy được vì BFS trạng thái hẹp), matching T-join chính xác bằng DP tập con khi tập đỉnh lẻ ≤ 20, lớn hơn dùng greedy + hoán đổi cặp nên số quy mô lớn là của bản greedy; tỉ lệ quy mô lớn lấy OPT = n theo tính Hamiltonian gần như chắc chắn của cubic ngẫu nhiên, không chứng minh từng instance; construction subdivided s≥2 chưa có oracle xác nhận chặt. Benchmark `bench_graphic_tsp.py` 7 phần chạy khoảng 47 giây.

## v1.4.0 — Hegselmann–Krause: freezing cubic, cell settle lần lượt và hằng số tip ở cỡ hữu hạn (mô phỏng arXiv:2612.23998)

Paper "A Hegselmann-Krause Chain with Cubic Freezing Time" (Ye & Goel, nộp 2026-12-15): agent 1D mỗi vòng nhảy tới trung bình các agent trong khoảng cách 1; freezing O(n^3) đã biết, cận dưới cũ Omega(n^2), paper đóng khoảng hở bằng chain đối xứng — tip nặng bò vào rất chậm, buffer hai lớp giữ tension, các cell (1, 2q, 1) span hơi trên 1 settle lần lượt từ ngoài vào, mỗi cell cách nhau Theta(n^2) vòng vì endpoint phải bò vào đúng phần phòng 1/(q+1) mà cell vừa giải phóng. Bản mô phỏng dựng lại construction từ mục 4 của paper (khối lượng Table 1, reference tension mục 4.3) với hằng số tip C tổng quát hóa thay cho 100 của bản tiệm cận, cộng oracle naive, bản two-pointer O(n), tension, và các họ cấu hình thường để đối chứng.

Số liệu:

- **Cấu hình "tự nhiên" đều đóng băng tuyến tính hoặc nhanh hơn**: chuỗi cách đều spacing 0,51/0,9/1,0 cho t tại n=20/40/80/160 là 11/21/41/81, 13/28/53/108, 16/35/66/135 (slope log-log 0,96–1,02); vị trí uniform trên đoạn dài 20 mean chỉ 3,5–6,5 vòng, gap U[0,1] mean 6,0–9,6, riêng gap U[0,5,1] (mọi agent chỉ thấy hàng xóm kề) mới tuyến tính thật: mean 16,2/32,6/65,4 tại n=20/40/80. Tìm kiếm ngẫu nhiên/leo đồi vị trí n<=20 không vượt quá 14 vòng — cubic không nằm ở cấu hình generic, nó nằm ở cơ chế cell + tip nặng.
- **Khối lượng là quán tính, không phải độ chậm**: cầu nối hai cụm ngưỡng sắc đúng d=2 (d<=2 đồng thuận, d=2,1 đóng băng ngay ở 3 cụm), cụm càng nặng càng lâu (d=1,9: m=1/5/10 cho t=2/5/8); nhưng profile khối lượng lũy thừa 2 spacing 0,9 với n=65.535 agent đóng băng trong 19 vòng — agent nặng tự nó không tạo độ chậm, nó chỉ hữu ích khi đặt ở tip để giới hạn tốc độ bò vào của cả chain.
- **Chain của paper chạy đúng cơ chế ở cỡ rất nhỏ**: q=8, C=5, m=1..4 (n=341..1.273) cell settle lần lượt đúng thứ tự ngoài-vào, gap giữa hai cell liên tiếp 746 (m=2), 1.516/1.402 (m=3), 2.503/2.373/2.207 (m=4), freeze 646/2.712/6.232/11.673, slope log-log freeze theo n là 2,19 — chưa phải 3 vì m còn nhỏ và freeze sau cell cuối vẫn dài (q=15, m=3: cell cuối settle vòng 14.779 nhưng freeze tận 48.448). Endpoint creep đo được 1,670e-4 so s=q/(M(M+1))=1,716e-4 (tỉ lệ 0,973), tension identity F_j-F_{j-1}=mu_j sigma_j s_j khớp tới 2,7e-14.
- **Hằng số tip C=100 của paper phá cơ chế ở cỡ hữu hạn**: q=15, m=3, C=2/5/20 cho settle cell cuối 27.401/14.779/7.028 với interaction graph đầu là chain thật (max degree 2), nhưng C=100 làm max degree đầu thành 3 (tip thấy agent thứ hai, endpoint tăng tốc) và cell settle gần như cùng lúc tại 261/269/328. Paper lấy q lớn trước, m lớn sau nên hằng số 100 vô hại tiệm cận; mô phỏng cỡ nhỏ phải hạ C xuống ~5 mới thấy cơ chế — đây là khoảng cách giữa construction chứng minh và construction chạy được.
- **Chi phí mô phỏng và tính đồng bộ**: two-pointer O(n) mỗi vòng nhanh hơn naive O(n^2) khoảng 180 lần tại n=2.000 (1,31 ms so 236,7 ms/vòng); bản Fraction chính xác spacing 1/2 n=9 mẫu số phình 2→12 bit rồi sụp về 1 khi đồng thuận; cập nhật bất đồng bộ (quét tuần tự tại chỗ) chậm hơn đồng bộ rõ rệt trên chuỗi cách đều n=40 (33–44 lượt quét so 21–35 vòng) — freezing time là tính chất của mô hình đồng bộ, không chuyển nguyên sang bản bất đồng bộ.

Giới hạn: builder là bản dựng lại từ mô tả paper với hằng số C tổng quát hóa và reference tension chuẩn hóa để tổng tăng đúng C*d, không phải nguyên văn mọi lựa chọn kỹ thuật trong phụ lục; q+1 phải chính phương và q, m còn nhỏ nên slope 2,19 là hành vi cỡ hữu hạn, không kiểm chứng được hệ số của Omega(n^3); freeze đo bằng dung sai float 1e-12 (bản Fraction chỉ cho n nhỏ). Benchmark `bench_hegselmann_krause.py` 7 phần chạy khoảng 15 giây.

## v1.5.0 — Minimum enclosing ball: ngưỡng streaming 2/sqrt(e) và các bản tóm tắt cổ điển đứng ở đâu (mô phỏng arXiv:2612.12054)

Paper "Minimum Enclosing Balls in High Dimensions: Optimal Approximation Across Models" (Giliberti, Hajiaghayi & Monemizadeh, nộp 2026-12-07, sửa 2026-12-09): ngưỡng xấp xỉ tối ưu cho MEB streaming một lượt và sliding window là 2/sqrt(e) ≈ 1,213061 với bộ nhớ tuyến tính theo chiều; dưới ngưỡng đó mọi thuật toán ngẫu nhiên cần bộ nhớ đa thức kể cả khi chỉ ước lượng bán kính, đóng khoảng hở giữa cận dưới (1+sqrt(2))/2 ≈ 1,207 của Agarwal–Sharathkumar và cận trên 1,22 của Chan–Pathak. Fully dynamic đạt cùng hệ số với update O(d eps^-3 log n). Abstract không nêu construction nên bản mô phỏng không tái hiện thuật toán của paper; thay vào đó đo các bản tóm tắt cổ điển so với hai mốc đó bằng oracle chính xác liệt kê tập con tối đa d+1 điểm (circumball qua hệ Gram + barycentric không âm + bao hết), Badoiu–Clarkson offline, streaming O(d) (expand-ball kiểu Ritter và tổng quát hóa alpha, trung bình chạy, BC chỉ bước khi điểm ngoài, bước cố định), tóm tắt mergeable binary counter hợp quả cầu, coreset farthest-point/reservoir/online theo ngưỡng, ước lượng bán kính bằng moment, sliding window theo khối và xóa điểm support.

Số liệu:

- **Expand-ball một lượt thua ngưỡng paper vì thứ tự đến, không vì chiều**: vòng tròn đơn vị thứ tự góc tỉ lệ 1,436/1,484/1,496/1,499 tại n=16/64/256/1.024 — tiến tới 3/2, xa trên 1,213; even-odd 1,468, xáo trộn 1,375. Trên mặt cầu n=2.000 thứ tự ngẫu nhiên cho 1,204 (d=2), 1,199 (d=5), 1,273 (d=20) nhưng sắp theo tọa độ x vọt lên 1,499/1,489/1,393 — cùng một tập điểm, chỉ đổi thứ tự là từ dưới ngưỡng thành gần 3/2. Hệ số dịch tâm alpha=1/2 (Ritter) là tối ưu cục bộ thật: alpha=0,1/0,25/0,4 cho 1,900/1,749/1,598 trên circle512, alpha=0,6/0,9 quay lại 1,499 — không chỉnh alpha nào cứu được bẫy thứ tự. Cross-polytope thì expand đúng tuyệt đối 1,000 mọi d tới 32.
- **Các tâm O(d) khác cũng đứng ngoài ngưỡng theo cách riêng**: trung bình chạy đúng tuyệt đối trên cấu hình đối xứng (circle64: 1,000) và gauss512 chỉ 1,040, nhưng 99 bản sao tại một cực trị kéo tỉ lệ lên đúng 1,98 — trung bình đếm trùng lặp, MEB thì không. BC chỉ-bước-khi-ngoài trên circle64 đạt 1,231, gần ngưỡng 1,213 nhất trong các bản O(d) đã thử nhưng vẫn trên; bước cố định EMA tệ nhất (eta=0,01: 1,530, eta=0,1: 1,732) vì tâm đuổi theo điểm mới nhất.
- **Hợp quả cầu mergeable mất hình học và lỗi hợp thành theo tầng**: binary counter hợp hai quả cầu bằng quả cầu nhỏ nhất chứa cả hai cho R=1,988/2,024/2,033 trên vòng tròn n=64/256/1.024 bất kể block 1 hay 16 (peak chỉ 6–10 quả cầu) — tóm tắt bằng quả cầu quên mất điểm nằm ở đâu trong quả cầu nên mỗi tầng merge lại phình. Trên gauss512 mergeable đỡ hơn (1,062–1,185 tùy block, block lớn tốt hơn) nhưng vẫn thua expand một lượt 1,012 trên cùng dữ liệu: mergeable mua tính hợp được bằng tỉ lệ, và giá đắt nhất đúng ở cấu hình đối xứng mà streaming thường dễ.
- **Coreset điểm thắng tóm tắt quả cầu, nhưng chọn điểm phải theo hình học**: farthest-point sampling k=10 cho tỉ lệ 1,001 (circle512), 1,001 (gauss2, k=5 còn 1,093, k=3 là 1,370), 1,001 (sphere5), 1,063 (sphere20, k=20: 1,019, k=50: 1,001) — cỡ coreset cần thiết tăng theo chiều. Reservoir cùng k thua rõ: gauss2 k=50 mean 1,162 max 1,289 (mẫu đều bỏ sót cực trị Gaussian), sphere20 k=10 mean 1,169. Online theo ngưỡng tau giữ tỉ lệ ~1,000 nhưng số điểm giữ phình theo chiều: tau=0,5 giữ 12 điểm trên circle512, 54 trên gauss2, 149/500 trên sphere5 và 500/500 trên sphere20 — không biết thang đo/chiều thì ngưỡng cố định hoặc giữ hết hoặc bỏ sót.
- **Chỉ ước lượng bán kính cũng khó đúng như paper cảnh báo**: moment sqrt(mean |p-mean|^2) bằng đúng R_opt trên circle64 nhưng sụp còn 0,045 R_opt khi hai cực trị bị 998 bản sao tại gốc pha loãng (dạng đóng sqrt(2/1000)); reservoir trên stream 990 gốc + 10 cực trị bỏ sót mọi cực trị 89,5%/62,5%/32,5% số lần tại k=10/50/100, và nghịch lý là mẫu lớn hơn cho bán kính thật trung bình tệ hơn (1,050 → 1,160 → 1,262) vì bắt đúng một phía cực trị kéo tâm lệch mà không thấy phía kia.
- **Sliding window và xóa điểm: không co lại được là lỗi không bị chặn**: cụm trôi 0,1/bước trong 200 bước, cửa sổ 20: expand không bao giờ co cho R=10,45 trong khi bản theo khối (block 1–20) cho đúng 1,450 với 1–20 quả cầu. Xóa điểm ngoài support giữ nguyên R_opt tuyệt đối; xóa một trong hai điểm support của gauss14 làm R_opt sụt còn 0,789/0,918 lần cũ và tâm cũ lười biếng đứng ở tỉ lệ 1,268/1,089 so tối ưu mới — fully dynamic phải phát hiện đúng lúc support bị xóa, đúng chỗ paper phải trả O(d eps^-3 log n) mỗi update.
- **Badoiu–Clarkson offline là trung bình các điểm xa nhất đã thăm**: tâm sau t vòng bằng trung bình của điểm đầu cộng t điểm xa nhất đã chọn, nên thăm đủ support đúng một lượt là chạm tâm tối ưu (circle chẵn 1 vòng, simplex8 đúng 8 vòng) và trước đó lệch rõ (simplex8 t=4 tỉ lệ trên 1,05). Ngoài các ca chạm đúng đó, tỉ lệ giảm như 1+O(1/t): circle65 1,082/1,007/1,0005 tại t=10/100/1.000 (eps=0,001 cần 496 vòng), gauss200 cần 1/16/93 vòng cho eps=0,1/0,01/0,001. Simplex đều chạm bound Jung R_opt/D=sqrt(d/(2(d+1))) mọi d, tâm điểm-giữa-cạnh tỉ lệ 1,500 (d=2) giảm dần 1,255 (d=20), expand trên simplex 1,183–1,230 ở d=2–5 rồi giảm 1,156 ở d=20. Tốc độ: expand n=20.000 d=20 tốn 68 ms một lượt, BC 100 vòng cùng dữ liệu 6,9 giây — offline chính xác đắt gấp trăm lần streaming, đúng đánh đổi paper định lượng.

Giới hạn: oracle liệt kê tập con chỉ cho n nhỏ (tối đa d+1 điểm support); tỉ lệ quy mô lớn lấy R_opt dạng đóng của họ cấu trúc (vòng tròn/mặt cầu/simplex/cross-polytope) hoặc BC chạy dài làm mốc trên cho gauss; các bản streaming ở đây là tóm tắt cổ điển, không phải thuật toán 2/sqrt(e)+eps của paper, và mô phỏng không kiểm chứng cận dưới bộ nhớ đa thức — nó chỉ cho thấy các bản tóm tắt rẻ quen thuộc đứng ở đâu so với ngưỡng đó và vì sao (thứ tự đến, trùng lặp, hợp quả cầu, cực trị hiếm). Benchmark `bench_minimum_enclosing_ball.py` 7 phần chạy khoảng 31 giây.


## Giấy phép

MIT — xem [LICENSE](LICENSE).
