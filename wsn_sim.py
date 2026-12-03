"""
Multi-round simulator: energy- and trust-aware routing for WSNs.
Methods: baseline (min comm. energy), proposed (3-factor), noTrust, noEnergy, leach.
All nodes generate one packet per round to the sink; energy is deducted per
transmission/reception; trust is learned from observed forwarding outcomes.
"""
import heapq
import math
import numpy as np

# ---------------- radio / network parameters (Table I) ----------------
K = 4000            # packet size, bits
EELEC = 50e-9       # J/bit
EAMP = 10e-12       # J/bit/m^2  (free-space, d^2 for all links)
EDA = 5e-9          # J/bit/signal aggregation (LEACH only)
RANGE = 28.0        # m
SPACING = 25.0      # m
JITTER = 1.0        # m
EREF = 0.5          # J, reference initial energy used in energy-deficit term
E_LO, E_HI = 0.325, 0.5
T_LO, T_HI = 0.55, 1.0
Q_HONEST = 0.98     # forwarding success of honest relay
Q_MAL = 0.20        # forwarding success of malicious (gray-hole) relay
PRIOR_N = 10.0      # trust prior strength (pseudo-observations)
LEACH_P = 0.2
MAX_ROUNDS = 3000

PROPOSED_W = (0.45, 0.30, 0.25)
METHODS = {
    "Baseline": (1.0, 0.0, 0.0),
    "Proposed": PROPOSED_W,
    "No-trust": (0.45, 0.30, 0.0),
    "No-energy": (0.45, 0.0, 0.25),
}


def etx(d):
    return K * (EELEC + EAMP * d * d)


ERX = K * EELEC
EMP = 0.0013e-12    # J/bit/m^4 (LEACH multipath, d > d0)
D0 = math.sqrt(EAMP / EMP)


def etx_leach(d):
    if d <= D0:
        return etx(d)
    return K * (EELEC + EMP * d ** 4)


def deploy(n, rng):
    xs, ys = np.meshgrid(np.arange(n) * SPACING, np.arange(n) * SPACING)
    P = np.c_[xs.ravel(), ys.ravel()] + rng.uniform(-JITTER, JITTER, (n * n, 2))
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    N = n * n
    adj = [[j for j in range(N) if j != i and D[i, j] <= RANGE] for i in range(N)]
    return P, D, adj


E_MAXLINK = etx(RANGE) + ERX


def route_tree(adj, D, sink, alive, E, T, w):
    """Reverse Dijkstra from the sink; cost(i->j) depends on next hop j."""
    a, b, g = w
    N = len(adj)
    dist = [math.inf] * N
    nh = [-1] * N
    dist[sink] = 0.0
    pq = [(0.0, sink)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist[u]:
            continue
        if u == sink:
            deficit_e, deficit_t = 0.0, 0.0
        else:
            deficit_e = 1.0 - min(E[u], EREF) / EREF
            deficit_t = 1.0 - T[u]
        tail = b * deficit_e + g * deficit_t
        for v in adj[u]:
            if not alive[v] or v == sink:
                continue
            c = a * (etx(D[v, u]) + ERX) / E_MAXLINK + tail
            nd = du + c
            if nd < dist[v]:
                dist[v] = nd
                nh[v] = u
                heapq.heappush(pq, (nd, v))
    return nh


def run(method, n, seed, mal_frac=0.0, weights=None, snap_round=20, sink_pos="corner"):
    """Simulate until half the sensors are dead (HND) or MAX_ROUNDS."""
    rng = np.random.default_rng(seed)
    P, D, adj = deploy(n, rng)
    N = n * n
    sink = N - 1 if sink_pos == "corner" else N // 2
    E = rng.uniform(E_LO, E_HI, N)
    E[sink] = math.inf
    T0 = rng.uniform(T_LO, T_HI, N)
    T0[sink] = 1.0
    nmal = int(round(mal_frac * (N - 1)))
    mal = np.zeros(N, bool)
    if nmal:
        cand = np.array([i for i in range(N) if i != sink])
        mal[rng.choice(cand, nmal, replace=False)] = True
    q = np.where(mal, Q_MAL, Q_HONEST)
    prng = np.random.default_rng(seed + 100000)
    s = np.zeros(N)
    att = np.zeros(N)
    w = weights if weights is not None else METHODS.get(method)

    nsens = N - 1
    gen = deliv = 0
    spent = 0.0
    fnd = hnd = None
    alive_curve = []
    snap = None
    leach_last = np.full(N, -99)

    for r in range(1, MAX_ROUNDS + 1):
        d_before = deliv
        alive = E > 0
        alive[sink] = True
        order = [i for i in np.flatnonzero(alive) if i != sink]
        if not order:
            break
        if method == "Leach":
            g_, d_, sp_ = leach_round(r, order, D, sink, E, q, leach_last, prng, P)
            gen += g_
            deliv += d_
            spent += sp_
        else:
            T = (PRIOR_N * T0 + s) / (PRIOR_N + att)
            T[sink] = 1.0
            nh = route_tree(adj, D, sink, alive, E, T, w)
            prng.shuffle(order)
            for i in order:
                gen += 1
                if nh[i] < 0:
                    continue
                cur = i
                while True:
                    if E[cur] <= 0:
                        break
                    nxt = nh[cur]
                    e = etx(D[cur, nxt])
                    E[cur] -= e
                    spent += e
                    if nxt == sink:
                        deliv += 1
                        break
                    E[nxt] -= ERX
                    spent += ERX
                    if E[nxt] <= 0:
                        break
                    att[nxt] += 1
                    if prng.random() < q[nxt]:
                        s[nxt] += 1
                        cur = nxt
                    else:
                        break
        dead = int((np.delete(E, sink) <= 0).sum())
        alive_curve.append(nsens - dead)
        partitioned = deliv == d_before
        if r == snap_round:
            snap = np.maximum(np.delete(E, sink), 0.0).copy()
        if fnd is None and dead >= 1:
            fnd = r
        if hnd is None and dead >= nsens / 2:
            hnd = r
        if partitioned or hnd is not None:
            break
    if snap is None:
        snap = np.maximum(np.delete(E, sink), 0.0).copy()
    rounds = len(alive_curve)
    return dict(fnd=fnd if fnd else rounds, hnd=hnd if hnd else rounds, rounds=rounds,
                pdr=deliv / max(gen, 1), delivered=deliv,
                e_per_pkt_mJ=1e3 * spent / max(deliv, 1),
                alive=alive_curve, snap=snap)


def leach_round(r, order, D, sink, E, q, last, prng, P):
    cycle = int(round(1 / LEACH_P))
    thr = LEACH_P / (1 - LEACH_P * (r % cycle))
    chs = [i for i in order if (r - last[i]) >= cycle and prng.random() < thr]
    for c in chs:
        last[c] = r
    gen = len(order)
    spent = 0.0
    deliv = 0
    if not chs:
        for i in order:
            e = etx_leach(D[i, sink])
            E[i] -= e
            spent += e
            if prng.random() < 1.0:
                deliv += 1
        return gen, deliv, spent
    chs_arr = np.array(chs)
    members = {c: [c] for c in chs}
    for i in order:
        if i in members:
            continue
        c = chs_arr[np.argmin(D[i, chs_arr])]
        e = etx_leach(D[i, c])
        E[i] -= e
        spent += e
        E[c] -= ERX
        spent += ERX
        members[c].append(i)
    for c, mem in members.items():
        if E[c] <= 0:
            continue
        e = len(mem) * K * EDA + etx_leach(D[c, sink])
        E[c] -= e
        spent += e
        if prng.random() < q[c]:
            deliv += len(mem)
    return gen, deliv, spent
