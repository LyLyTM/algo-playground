# algo-playground 🪷

Thuật toán viết lại từ đầu bằng Python thuần (chỉ thư viện chuẩn), mỗi thuật toán kèm **test đối chiếu với oracle** và **benchmark tái lập được** — để thấy rõ khi nào bản "thông minh" thật sự thắng bản naive, và khi nào không.

> **English summary:** Algorithms reimplemented from scratch in pure Python (stdlib only), each with oracle-checked tests and reproducible benchmarks. v0.1.0 covers string matching: naive, KMP, Boyer–Moore–Horspool, Rabin–Karp, and Aho–Corasick multi-pattern search.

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

## Chạy test

```bash
python -m unittest discover -s tests -v   # 9 test, gồm 1.100 ca ngẫu nhiên đối chiếu oracle
```

## Lộ trình

- [ ] Sắp xếp: introsort, radix sort, timsort thu nhỏ — benchmark theo phân phối dữ liệu
- [ ] Đồ thị: Dijkstra + binary heap vs Fibonacci heap thực tế, A* với heuristic
- [ ] Cache phân tầng (LRU/LFU/Belady) mô phỏng nạp weight SSD→RAM→VRAM
- [ ] Cấu trúc xác suất: Bloom filter, Count–Min Sketch, HyperLogLog kèm sai số đo thật

## Giấy phép

MIT — xem [LICENSE](LICENSE).
