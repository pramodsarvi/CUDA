#!/usr/bin/env python3
"""Reproduces every hand-traced number in the README using plain Python.
Run: python3 trace_examples.py     (no GPU, no dependencies)
Uses synchronous (Jacobi / double-buffered) semantics, matching the README traces.
"""
import heapq

# ---- tiny undirected weighted graph
E = [(0, 1, 4), (0, 2, 1), (1, 3, 1), (2, 3, 5), (3, 4, 2), (4, 5, 3)]
n = 6
adj = [[] for _ in range(n)]
for u, v, w in E:
    adj[u].append((v, w)); adj[v].append((u, w))
for a in adj:
    a.sort()
row, col = [0], []
for a in adj:
    col += [v for v, _ in a]; row.append(len(col))
print("row_ptr", row); print("col_idx", col)

print("\n== BFS levels (top-down), edges examined per level")
dist = [-1] * n; dist[0] = 0; fr = [0]; lvl = 0; tot = 0
while fr:
    ex = sum(len(adj[u]) for u in fr); tot += ex
    nxt = []
    for u in fr:
        for v, _ in adj[u]:
            if dist[v] < 0:
                dist[v] = lvl + 1; nxt.append(v)
    print(f"level {lvl}: frontier={fr} edges examined={ex} -> next={nxt}")
    fr = nxt; lvl += 1
print("dist", dist, "total edges examined", tot)

print("\n== Bottom-up at level 1 (frontier {1,2}): who is unvisited and what they scan")
dist = [0, 1, 1, -1, -1, -1]
for v in range(n):
    if dist[v] == -1:
        looked = 0; hit = None
        for u, _ in adj[v]:
            looked += 1
            if dist[u] == 1:
                hit = u; break
        print(f" v={v}: looked at {looked} neighbours, parent={hit}")

print("\n== SSSP: Dijkstra vs synchronous Bellman-Ford rounds")
INF = 10**9
d = [INF] * n; d[0] = 0; pq = [(0, 0)]
while pq:
    du, u = heapq.heappop(pq)
    if du > d[u]: continue
    for v, w in adj[u]:
        if du + w < d[v]:
            d[v] = du + w; heapq.heappush(pq, (d[v], v))
print("dijkstra", d)
dd = [INF] * n; dd[0] = 0; fr = [0]; r = 0
while fr:
    new = dd[:]; nxt = set()
    for u in fr:
        for v, w in adj[u]:
            if dd[u] + w < new[v]:
                new[v] = dd[u] + w; nxt.add(v)
    r += 1; dd = new; fr = sorted(nxt)
    print(f"round {r}: dist={['inf' if x==INF else x for x in dd]} next frontier={fr}")

print("\n== Connected components: 8 vertices (extra edge 6-7)")
n2 = 8
adj2 = [[] for _ in range(n2)]
for u, v, w in E + [(6, 7, 1)]:
    adj2[u].append(v); adj2[v].append(u)
L = list(range(n2)); r = 0
while True:
    new = [min([L[v]] + [L[u] for u in adj2[v]]) for v in range(n2)]
    r += 1
    print(f"LP round {r}: {new}")
    if new == L: break
    L = new
print("LP rounds incl. confirming round:", r)

p = list(range(n2))
dirE = [(u, v) for u in range(n2) for v in adj2[u]]
newp = p[:]
for u, v in dirE:                       # hook, synchronous reads of p
    pu, pv = p[u], p[v]
    if pu < pv: newp[pv] = min(newp[pv], pu)
p = newp; print("after hook 1:", p)
j = 0
while True:
    q = [p[p[v]] for v in range(n2)]; j += 1
    print(f" jump {j}: {q}")
    if q == p: break
    p = q
newp = p[:]
for u, v in dirE:
    pu, pv = p[u], p[v]
    if pu < pv: newp[pv] = min(newp[pv], pu)
print("hook 2 changes anything?", newp != p)

print("\n== PageRank, 4 vertices, d=0.85")
edges = [(0, 1), (0, 2), (1, 2), (2, 0), (3, 2)]
N = 4; od = [0] * N
for u, v in edges: od[u] += 1
inn = [[u for u, v in edges if v == t] for t in range(N)]
print("outdeg", od, "in-neighbours", inn)
r_ = [0.25] * N
for it in range(1, 3):
    r_ = [0.15 / N + 0.85 * sum(r_[u] / od[u] for u in inn[v]) for v in range(N)]
    print(f"iter {it}: {[round(x, 7) for x in r_]} sum={sum(r_):.7f}")
