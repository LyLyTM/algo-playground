# algo-playground 🪷

Thuật toán viết lại từ đầu bằng Python thuần (chỉ thư viện chuẩn), mỗi thuật toán kèm **test đối chiếu với oracle** và **benchmark tái lập được** — để thấy rõ khi nào bản "thông minh" thật sự thắng bản naive, và khi nào không.

> **English summary:** Algorithms reimplemented from scratch in pure Python (stdlib only), each with oracle-checked tests and reproducible benchmarks. v0.1.0 covers string matching (naive, KMP, Boyer–Moore–Horspool, Rabin–Karp, Aho–Corasick); v0.2.0 adds cache replacement policies (FIFO, LRU, LFU, CLOCK, SIEVE, Belady oracle, two-tier exclusive cache); v0.3.0 adds W-TinyLFU admission policy (Count-Min Sketch frequency sketch with aging) that fixes the loop blind spot: 0% -> 79.25% hit-rate, near the 79.76% Belady ceiling.

## v0.1.0 — Tìm chuỗi (string matching)

Mọi hàm trả về vị trí bắt đầu của **mọi** lần xuất hiện, kể cả chồng lấn. Pattern rỗng → `ValueError`. Hỗ trợ cả `str` (Unicode) và `bytes`.

| Thuật toán | Độ phức tạp | Khi nào dùng |
|---|---|---|
| `naive_search` | O(n·m) | Oracle kiểm chứng; text/pattern rất ngắn |
| `kmp_search` | O(n+m) | Pattern tự lặp nhiều; cần bảo đảm tuyến tính |
| `horspool_search` | ~O(n/m) trung bình, O(n·m) xấu nhất | Văn bản tự nhiên, bảng chữ cái lớn |
| `rabin_karp_search` | O(n+m) trung bình | Lọc bằng rolling hash; nền cho tìm nhiều pattern cùng độ dài |
| `AhoCorasick` | O(n + Σ\|pattern\| + kết quả) | **Nhiều pattern** trong một lượt quét: lọc từ khóa, quét log, motif DNA |

```python
from algo_playground import kmp_search, AhoCorasick

kmp_search("ababab", "abab")            # [0, 2]  (chồng lấn)
ac = AhoCorasick(["he", "she", "hers"])
ac.search("ushers")                     # [(1, 1), (2, 0), (2, 3)]
```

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

```python
from algo_playground import SieveCache, TieredCache, simulate

cache = SieveCache(capacity=128)
simulate(cache, trace)          # -> hit-rate
tiered = TieredCache(32, 512, cost_l1=1, cost_l2=10, cost_miss=100)
tiered.access(key)              # 'l1' | 'l2' | 'miss'
```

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

```python
from algo_playground import WindowTinyLFUCache, simulate

cache = WindowTinyLFUCache(capacity=128)
simulate(cache, trace)          # cache.rejections = số ứng viên bị từ chối
```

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

## Chạy test

```bash
python -m unittest discover -s tests -v   # 26 test: 1.100 ca tìm chuỗi + 300 trace cache đối chiếu oracle, Belady là trần trên 200 trace, sketch/W-TinyLFU
```

## Lộ trình

- [ ] Sắp xếp: introsort, radix sort, timsort thu nhỏ — benchmark theo phân phối dữ liệu
- [ ] Đồ thị: Dijkstra + binary heap vs Fibonacci heap thực tế, A* với heuristic
- [x] Cache phân tầng (FIFO/LRU/LFU/CLOCK/SIEVE/Belady) mô phỏng nạp weight SSD→RAM→VRAM — v0.2.0
- [x] Admission policy chống loop (W-TinyLFU + Count-Min Sketch) — v0.3.0, loop 0% → 79,25%
- [ ] Tự chỉnh tỉ lệ window (hill-climbing như Caffeine), LIRS/ARC so sánh
- [ ] Cấu trúc xác suất: Bloom filter, Count–Min Sketch, HyperLogLog kèm sai số đo thật

## Giấy phép

MIT — xem [LICENSE](LICENSE).
