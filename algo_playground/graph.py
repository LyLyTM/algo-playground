"""Đường ngắn nhất trên đồ thị có trọng số — viết từ đầu.

Năm thuật toán cho năm tình huống khác nhau, cùng một định dạng đồ thị:
``graph`` là mapping ``node -> iterable[(neighbor, weight)]``. Node chỉ xuất
hiện ở phía neighbor (không có khóa riêng) được hiểu là không có cạnh ra.

- :func:`dijkstra` — trọng số không âm, một nguồn tới mọi đỉnh (binary heap).
- :func:`a_star` — một nguồn một đích, heuristic admissible dẫn đường.
- :func:`bidirectional_dijkstra` — một nguồn một đích, hai frontier gặp nhau.
- :func:`zero_one_bfs` — trọng số chỉ 0/1, deque thay heap: O(V + E).
- :func:`bellman_ford` — trọng số âm được, phát hiện chu trình âm tới được.

Mỗi hàm đếm số đỉnh đã "mở" (expanded: lấy ra khỏi hàng đợi và xử lý) để
benchmark so sánh công bằng phần việc thật, không chỉ thời gian.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from typing import Callable, Hashable, Iterable, Mapping, NamedTuple, Optional

Node = Hashable
Graph = Mapping[Node, Iterable[tuple[Node, float]]]


class NegativeCycleError(ValueError):
    """Đồ thị có chu trình âm tới được từ nguồn — đường ngắn nhất không tồn tại."""


class ShortestPaths(NamedTuple):
    distances: dict[Node, float]
    previous: dict[Node, Optional[Node]]
    expanded: int


class PathResult(NamedTuple):
    path: Optional[list[Node]]  # None nếu không tới được
    cost: float  # math.inf nếu không tới được
    expanded: int


def _nodes(graph: Graph, source: Node) -> set[Node]:
    nodes = {source}
    for u, edges in graph.items():
        nodes.add(u)
        for v, _ in edges:
            nodes.add(v)
    return nodes


def _check_non_negative(graph: Graph, who: str) -> None:
    for u, edges in graph.items():
        for v, w in edges:
            if w < 0:
                raise ValueError(
                    f"{who} không nhận trọng số âm (cạnh {u!r} -> {v!r} = {w}); "
                    "dùng bellman_ford"
                )


def reconstruct_path(
    previous: Mapping[Node, Optional[Node]], target: Node
) -> Optional[list[Node]]:
    """Dựng lại đường từ bảng ``previous``; None nếu target không tới được."""
    if target not in previous:
        return None
    path = []
    node: Optional[Node] = target
    while node is not None:
        path.append(node)
        node = previous[node]
    path.reverse()
    return path


def dijkstra(
    graph: Graph, source: Node, target: Optional[Node] = None
) -> ShortestPaths:
    """Dijkstra với binary heap + lazy deletion. O((V + E) log V).

    Nếu có ``target`` thì dừng sớm khi target được chốt (lấy khỏi heap).
    Đỉnh không tới được có khoảng cách ``math.inf`` và không nằm trong
    ``previous`` (trừ nguồn, ``previous[source] is None``).
    """
    _check_non_negative(graph, "dijkstra")
    dist: dict[Node, float] = {source: 0.0}
    prev: dict[Node, Optional[Node]] = {source: None}
    counter = itertools.count()  # phá hòa, tránh so sánh node không thứ tự
    heap: list[tuple[float, int, Node]] = [(0.0, next(counter), source)]
    settled: set[Node] = set()
    expanded = 0
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in settled:
            continue  # bản sao cũ trong heap (lazy deletion)
        settled.add(u)
        expanded += 1
        if u == target:
            break
        for v, w in graph.get(u, ()):
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, next(counter), v))
    for node in _nodes(graph, source):
        dist.setdefault(node, math.inf)
    return ShortestPaths(dist, prev, expanded)


def a_star(
    graph: Graph,
    source: Node,
    target: Node,
    heuristic: Callable[[Node], float],
) -> PathResult:
    """A* một nguồn một đích. ``heuristic(node)`` ước lượng chi phí còn lại
    tới target; phải admissible (không ước lượng quá) để đường tối ưu.

    Heuristic càng sát thật, càng ít đỉnh phải mở; heuristic = 0 thì A*
    thoái hóa thành Dijkstra dừng sớm ở target.
    """
    _check_non_negative(graph, "a_star")
    if source == target:
        return PathResult([source], 0.0, 0)
    g: dict[Node, float] = {source: 0.0}
    prev: dict[Node, Optional[Node]] = {source: None}
    counter = itertools.count()
    # Phá hòa f bằng g lớn hơn (đỉnh sâu hơn, gần đích hơn): trên lưới mở
    # việc này cắt phần lớn đỉnh có cùng f = tối ưu mà thứ tự FIFO sẽ mở hết.
    heap: list[tuple[float, float, int, Node]] = [
        (heuristic(source), 0.0, next(counter), source)
    ]
    settled: set[Node] = set()
    expanded = 0
    while heap:
        _, neg_gu, _, u = heapq.heappop(heap)
        gu = -neg_gu
        if u in settled or gu > g.get(u, math.inf):
            continue
        settled.add(u)
        expanded += 1
        if u == target:
            return PathResult(reconstruct_path(prev, target), gu, expanded)
        for v, w in graph.get(u, ()):
            ng = gu + w
            if ng < g.get(v, math.inf):
                g[v] = ng
                prev[v] = u
                heapq.heappush(heap, (ng + heuristic(v), -ng, next(counter), v))
    return PathResult(None, math.inf, expanded)


def bidirectional_dijkstra(
    graph: Graph, source: Node, target: Node
) -> PathResult:
    """Dijkstra hai chiều: frontier xuôi từ nguồn, frontier ngược từ đích
    trên đồ thị đảo cạnh. Dừng khi tổng hai đỉnh heap >= đường tốt nhất đã
    thấy đi qua điểm gặp (mu) — dừng ở lần chạm nhau đầu tiên là sai kinh điển.
    """
    _check_non_negative(graph, "bidirectional_dijkstra")
    if source == target:
        return PathResult([source], 0.0, 0)
    reverse: dict[Node, list[tuple[Node, float]]] = {}
    for u, edges in graph.items():
        for v, w in edges:
            reverse.setdefault(v, []).append((u, w))

    counter = itertools.count()
    dist_f: dict[Node, float] = {source: 0.0}
    dist_b: dict[Node, float] = {target: 0.0}
    prev_f: dict[Node, Optional[Node]] = {source: None}
    prev_b: dict[Node, Optional[Node]] = {target: None}  # prev_b[x] = đỉnh kế tiếp về phía target
    heap_f: list[tuple[float, int, Node]] = [(0.0, next(counter), source)]
    heap_b: list[tuple[float, int, Node]] = [(0.0, next(counter), target)]
    settled_f: set[Node] = set()
    settled_b: set[Node] = set()
    mu = math.inf
    meet: Optional[Node] = None
    expanded = 0

    def top(heap, dist, settled):
        while heap and (heap[0][2] in settled or heap[0][0] > dist.get(heap[0][2], math.inf)):
            heapq.heappop(heap)
        return heap[0][0] if heap else math.inf

    while heap_f and heap_b:
        top_f = top(heap_f, dist_f, settled_f)
        top_b = top(heap_b, dist_b, settled_b)
        if top_f + top_b >= mu:
            break
        # Mở phía có frontier rẻ hơn để hai vùng gặp nhau cân bằng.
        if top_f <= top_b:
            d, _, u = heapq.heappop(heap_f)
            if u in settled_f or d > dist_f.get(u, math.inf):
                continue
            settled_f.add(u)
            expanded += 1
            if u in dist_b and d + dist_b[u] < mu:
                mu, meet = d + dist_b[u], u
            for v, w in graph.get(u, ()):
                nd = d + w
                if nd < dist_f.get(v, math.inf):
                    dist_f[v] = nd
                    prev_f[v] = u
                    heapq.heappush(heap_f, (nd, next(counter), v))
                if v in dist_b and nd + dist_b[v] < mu:
                    mu, meet = nd + dist_b[v], v
        else:
            d, _, u = heapq.heappop(heap_b)
            if u in settled_b or d > dist_b.get(u, math.inf):
                continue
            settled_b.add(u)
            expanded += 1
            if u in dist_f and d + dist_f[u] < mu:
                mu, meet = d + dist_f[u], u
            for v, w in reverse.get(u, ()):  # cạnh gốc v -> u
                nd = d + w
                if nd < dist_b.get(v, math.inf):
                    dist_b[v] = nd
                    prev_b[v] = u
                    heapq.heappush(heap_b, (nd, next(counter), v))
                if v in dist_f and nd + dist_f[v] < mu:
                    mu, meet = nd + dist_f[v], v

    if meet is None or mu == math.inf:
        return PathResult(None, math.inf, expanded)
    left = reconstruct_path(prev_f, meet) or [meet]
    right = []
    node: Optional[Node] = prev_b.get(meet)
    while node is not None:
        right.append(node)
        node = prev_b.get(node)
    return PathResult(left + right, mu, expanded)


def zero_one_bfs(graph: Graph, source: Node) -> ShortestPaths:
    """0-1 BFS: trọng số chỉ 0 hoặc 1, deque hai đầu thay heap — O(V + E).

    Cạnh 0 đẩy vào đầu deque, cạnh 1 đẩy vào cuối; đỉnh lấy ra theo thứ tự
    khoảng cách không giảm như Dijkstra nhưng không tốn log V mỗi cạnh.
    """
    dist: dict[Node, float] = {source: 0.0}
    prev: dict[Node, Optional[Node]] = {source: None}
    dq: deque[Node] = deque([source])
    in_queue: set[Node] = {source}
    expanded = 0
    while dq:
        u = dq.popleft()
        in_queue.discard(u)
        expanded += 1
        for v, w in graph.get(u, ()):
            if w not in (0, 1):
                raise ValueError(
                    f"zero_one_bfs chỉ nhận trọng số 0/1 (cạnh {u!r} -> {v!r} = {w})"
                )
            nd = dist[u] + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                if w == 0:
                    dq.appendleft(v)
                else:
                    dq.append(v)
                in_queue.add(v)
    for node in _nodes(graph, source):
        dist.setdefault(node, math.inf)
    return ShortestPaths(dist, prev, expanded)


def bellman_ford(graph: Graph, source: Node) -> ShortestPaths:
    """Bellman–Ford: nhận trọng số âm, O(V·E). Ném :class:`NegativeCycleError`
    nếu có chu trình âm tới được từ nguồn. Chu trình âm không tới được thì
    không ảnh hưởng kết quả và không báo lỗi.
    """
    nodes = _nodes(graph, source)
    dist: dict[Node, float] = {node: math.inf for node in nodes}
    dist[source] = 0.0
    prev: dict[Node, Optional[Node]] = {source: None}
    edges = [(u, v, w) for u, es in graph.items() for v, w in es]
    expanded = 0
    for _ in range(len(nodes) - 1):
        changed = False
        for u, v, w in edges:
            expanded += 1
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                changed = True
        if not changed:
            break  # hội tụ sớm: các vòng sau không đổi gì nữa
    for u, v, w in edges:
        if dist[u] != math.inf and dist[u] + w < dist[v]:
            raise NegativeCycleError(
                f"chu trình âm tới được từ {source!r} (cạnh {u!r} -> {v!r} vẫn nới được)"
            )
    return ShortestPaths(dist, prev, expanded)
