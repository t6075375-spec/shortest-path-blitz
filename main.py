"""Exact shortest paths on a large sparse directed graph, fast in Python.

Input (one case): ``N M Q``, then M lines ``u v w`` for a directed edge
u -> v of non-negative integer weight w, then Q lines ``s t``.  Output
is one line per query: the exact minimum total weight from s to t, or
-1 when t is unreachable.

The make.fun harness hands the case over as the only file in /input
(<id>.in) and expects /output/<id>.out; when /input is absent the same
format is read from standard input and answers go to standard output,
which is what the brief describes.  Node ids are used exactly as given
(0-based or 1-based both work: a consistent shift changes no distance),
and ids are compressed only when they are far sparser than the graph.

Where the time goes, and what is done about it:
  * parsing is one C-speed ``map(int, data.split())``;
  * edges are stored packed into single ints ``(v << shift) | w`` in
    per-node lists -- building that is far cheaper than a tuple per
    edge, and the search unpacks with a shift and a mask;
  * queries are grouped by source, or by target on the reversed graph,
    whichever side has fewer distinct endpoints, so one search answers
    every query sharing that endpoint and stops once its targets are
    all settled;
  * the search itself matches the weights: all equal -> BFS layers,
    weights in {0, 1} -> 0-1 BFS, small integer weights -> Dial's
    bucket Dijkstra (a dict of distance buckets, heap over bucket
    distances only), anything else -> heapq Dijkstra;
  * a negative weight (outside the brief) falls back to SPFA so the
    answer stays exact rather than silently wrong.
"""

import os
import sys
from heapq import heappop, heappush

INF = float("inf")


def dial_many(adj, shift, mask, source, targets):
    """Dial's algorithm: buckets keyed by distance, heap over buckets."""
    dist = [INF] * len(adj)
    dist[source] = 0
    buckets = {0: [source]}
    heap = [0]
    push = heappush
    pop = heappop
    remaining = set(targets)
    found = {}
    while heap and remaining:
        d = pop(heap)
        bucket = buckets.pop(d, None)
        if bucket is None:
            continue
        for u in bucket:
            if dist[u] != d:
                continue
            if u in remaining:
                found[u] = d
                remaining.discard(u)
                if not remaining:
                    break
            for code in adj[u]:
                nd = d + (code & mask)
                v = code >> shift
                if nd < dist[v]:
                    dist[v] = nd
                    nxt = buckets.get(nd)
                    if nxt is None:
                        buckets[nd] = [v]
                        push(heap, nd)
                    else:
                        nxt.append(v)
    for node in remaining:
        found[node] = -1
    return found


def dijkstra_packed(adj, shift, mask, source, targets):
    dist = [INF] * len(adj)
    dist[source] = 0
    heap = [(0, source)]
    push = heappush
    pop = heappop
    remaining = set(targets)
    found = {}
    while heap and remaining:
        d, u = pop(heap)
        if d != dist[u]:
            continue
        if u in remaining:
            found[u] = d
            remaining.discard(u)
            if not remaining:
                break
        for code in adj[u]:
            nd = d + (code & mask)
            v = code >> shift
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    for node in remaining:
        found[node] = -1
    return found


def dijkstra_tuple(adj, source, targets):
    """Same search over (v, w) tuples, for weights too wide to pack."""
    dist = [INF] * len(adj)
    dist[source] = 0
    heap = [(0, source)]
    push = heappush
    pop = heappop
    remaining = set(targets)
    found = {}
    while heap and remaining:
        d, u = pop(heap)
        if d != dist[u]:
            continue
        if u in remaining:
            found[u] = d
            remaining.discard(u)
            if not remaining:
                break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    for node in remaining:
        found[node] = -1
    return found


def bfs_many(adj, shift, source, targets, unit):
    """All edges weigh the same (unit); answer is hops * unit."""
    hops = [-1] * len(adj)
    hops[source] = 0
    queue = [source]
    head = 0
    remaining = set(targets)
    found = {}
    if source in remaining:
        found[source] = 0
        remaining.discard(source)
    while head < len(queue) and remaining:
        u = queue[head]
        head += 1
        nxt = hops[u] + 1
        for code in adj[u]:
            v = code >> shift
            if hops[v] < 0:
                hops[v] = nxt
                if v in remaining:
                    found[v] = nxt * unit
                    remaining.discard(v)
                    if not remaining:
                        break
                queue.append(v)
    for node in remaining:
        found[node] = -1
    return found


def zero_one_many(adj, source, targets):
    """0-1 BFS over packed edges (shift 1, weight is the low bit)."""
    from collections import deque

    dist = [INF] * len(adj)
    settled = bytearray(len(adj))
    dist[source] = 0
    queue = deque([source])
    remaining = set(targets)
    found = {}
    while queue and remaining:
        u = queue.popleft()
        if settled[u]:
            continue
        settled[u] = 1
        d = dist[u]
        if u in remaining:
            found[u] = d
            remaining.discard(u)
            if not remaining:
                break
        for code in adj[u]:
            nd = d + (code & 1)
            v = code >> 1
            if nd < dist[v]:
                dist[v] = nd
                if code & 1:
                    queue.append(v)
                else:
                    queue.appendleft(v)
    for node in remaining:
        found[node] = -1
    return found


def spfa_many(adj, source, targets):
    """Exact fallback if a negative weight ever appears (no neg. cycle)."""
    from collections import deque

    dist = [INF] * len(adj)
    in_queue = bytearray(len(adj))
    dist[source] = 0
    queue = deque([source])
    in_queue[source] = 1
    while queue:
        u = queue.popleft()
        in_queue[u] = 0
        d = dist[u]
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                if not in_queue[v]:
                    in_queue[v] = 1
                    queue.append(v)
    return {t: (-1 if dist[t] == INF else dist[t]) for t in targets}


def solve(nums):
    """nums: flat list of ints for one case. Returns list of answers."""
    if len(nums) < 3:
        return []
    _n, m, q = nums[0], nums[1], nums[2]
    edge_end = 3 + 3 * m
    queries = []
    pos = edge_end
    for _ in range(q):
        if pos + 1 >= len(nums):
            break
        queries.append((nums[pos], nums[pos + 1]))
        pos += 2
    answers = [0] * len(queries)
    todo = [i for i, (s, t) in enumerate(queries) if s != t]
    if not todo:
        return answers

    # One cheap scan for the id range and weight range; both decide the
    # storage layout and the search, and it costs far less than building
    # the adjacency a second time to learn them.
    max_id = 0
    min_w = None
    max_w = 0
    it = iter(nums[3:edge_end])
    for u, v, w in zip(it, it, it):
        if u > max_id:
            max_id = u
        if v > max_id:
            max_id = v
        if min_w is None or w < min_w:
            min_w = w
        if w > max_w:
            max_w = w
    for s, t in queries:
        if s > max_id:
            max_id = s
        if t > max_id:
            max_id = t
    if min_w is None:
        min_w = 0

    sources = {queries[i][0] for i in todo}
    targets = {queries[i][1] for i in todo}
    reverse = len(targets) < len(sources)
    compress = max_id + 1 > 300000 and max_id + 1 > 3 * (m + len(queries) + 1)
    packed = min_w >= 0 and max_w < (1 << 32)
    shift = max(1, max_w.bit_length()) if packed else 0

    id_map = {}
    adj = [[] for _ in range(2 * (m + len(queries)) + 2 if compress else max_id + 1)]

    it = iter(nums[3:edge_end])
    if compress:
        get = id_map.get
        for u, v, w in zip(it, it, it):
            if u == v and w >= 0:
                continue
            if reverse:
                u, v = v, u
            cu = get(u)
            if cu is None:
                cu = len(id_map)
                id_map[u] = cu
            cv = get(v)
            if cv is None:
                cv = len(id_map)
                id_map[v] = cv
            top = cu if cu > cv else cv
            while top >= len(adj):
                adj.append([])
            adj[cu].append((cv << shift) | w if packed else (cv, w))
    elif packed:
        for u, v, w in zip(it, it, it):
            if u == v:
                continue
            if reverse:
                u, v = v, u
            adj[u].append((v << shift) | w)
    else:
        for u, v, w in zip(it, it, it):
            if u == v and w >= 0:
                continue
            if reverse:
                u, v = v, u
            adj[u].append((v, w))

    def cid(x):
        if not compress:
            return x
        y = id_map.get(x)
        if y is None:
            y = len(id_map)
            id_map[x] = y
            while y >= len(adj):
                adj.append([])
        return y

    # Group query indexes by the endpoint each search starts from.
    groups = {}
    for i in todo:
        s, t = queries[i]
        start, goal = (t, s) if reverse else (s, t)
        groups.setdefault(start, []).append((goal, i))

    mask = (1 << shift) - 1
    for start, goals in groups.items():
        goal_ids = [cid(g) for g, _i in goals]
        cstart = cid(start)
        if min_w < 0:
            found = spfa_many(adj, cstart, goal_ids)
        elif min_w == max_w and packed:
            found = bfs_many(adj, shift, cstart, goal_ids, min_w)
        elif max_w <= 1:
            found = zero_one_many(adj, cstart, goal_ids)
        elif max_w <= 64:
            found = dial_many(adj, shift, mask, cstart, goal_ids)
        elif packed:
            found = dijkstra_packed(adj, shift, mask, cstart, goal_ids)
        else:
            found = dijkstra_tuple(adj, cstart, goal_ids)
        for (_g, i), cg in zip(goals, goal_ids):
            answers[i] = found[cg]
    return answers


def solve_all(nums):
    """One case per the brief; tolerate a leading case count T as well."""
    if len(nums) >= 3:
        m, q = nums[1], nums[2]
        if 3 + 3 * m + 2 * q <= len(nums):
            return solve(nums)
    # Only take the T-cases reading if it consumes the input exactly, so
    # a single case is never misread.
    if nums:
        pos = 1
        cases = []
        ok = True
        for _ in range(nums[0]):
            if pos + 2 >= len(nums):
                ok = False
                break
            m, q = nums[pos + 1], nums[pos + 2]
            end = pos + 3 + 3 * m + 2 * q
            if end > len(nums):
                ok = False
                break
            cases.append(nums[pos:end])
            pos = end
        if ok and pos == len(nums):
            out = []
            for case in cases:
                out.extend(solve(case))
            return out
    return solve(nums)


def main():
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        out_path = sys.argv[2] if len(sys.argv) > 2 else None
    elif os.path.isdir("/input") and os.listdir("/input"):
        name = os.listdir("/input")[0]
        in_path = os.path.join("/input", name)
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", out_name)
    else:
        in_path = None
        out_path = None
    if in_path is None:
        data = sys.stdin.buffer.read()
    else:
        with open(in_path, "rb") as handle:
            data = handle.read()
    nums = list(map(int, data.split()))
    answers = solve_all(nums)
    text = "\n".join(map(str, answers))
    if text:
        text += "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w") as handle:
            handle.write(text)


if __name__ == "__main__":
    main()
