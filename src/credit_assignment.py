"""Credit assignment arms and advantages (abstract's four strategies, with review fixes M2, M5, M6, S2).

    S1 terminal   x_t = G_0 = sum_k gamma^k r_k  (the episode return, copied to every turn; M2)
    S2 immediate  x_t = r_t
    S3 RTG        x_t = sum_{k>=t} gamma^(k-t) r_k      (observed return-to-go)
    S4 MC-RTG     x_t = r_t + gamma * mean(G_obs_{t+1}, G^(1..K)_{t+1})   (fresh futures branched after a_t; M6)

Every arm uses the same baseline (M6): the leave-one-out mean of x over the other plays of the same scenario that
are still running at turn t (S2). S1's x is defined for every play at every turn, so its peers are the whole group.
Fallback when no peer exists: the same turn and scenario kind in other groups of the batch.
    A_t = (x_t - baseline_t) / s,  s = one batch-wide scale per run (EMA of the batch std, floored; M5).
Identities (tests/test_core.py): S3(gamma=0) == S2; S4 with no fresh futures == S3; S1 == S3 at t = 0.
"""
import math

ARMS = ("S1", "S2", "S3", "S4")


def returns_to_go(r, gamma):
    out, run = [0.0] * len(r), 0.0
    for t in reversed(range(len(r))):
        run = r[t] + gamma * run
        out[t] = run
    return out


def x_values(arm, r, gamma=1.0, cont=None):
    """Per-turn credit targets for one episode with (post-termination) rewards r[0..T-1].

    cont[t] (S4 only) = list of fresh future returns G_{t+1} from futures that branched after a_t.
    """
    T = len(r)
    if T == 0:
        return []
    if arm == "S1":
        return [returns_to_go(r, gamma)[0]] * T
    if arm == "S2":
        return [float(v) for v in r]
    if arm == "S3":
        return returns_to_go(r, gamma)
    if arm == "S4":
        rtg = returns_to_go(r, gamma)
        out = []
        for t in range(T):
            if t == T - 1:
                out.append(float(r[t]))
                continue
            samples = [rtg[t + 1]] + list((cont or {}).get(t, []))
            out.append(r[t] + gamma * sum(samples) / len(samples))
        return out
    raise ValueError(f"unknown arm {arm!r}")


def loo_baselines(arm, xs, groups, kinds):
    """Leave-one-out baselines. xs[i] = per-turn targets of episode i (length T_i)."""
    n = len(xs)
    base = [[0.0] * len(x) for x in xs]
    for i in range(n):
        for t in range(len(xs[i])):
            if arm == "S1":
                vals = [xs[j][0] for j in range(n) if j != i and groups[j] == groups[i] and xs[j]]
                if not vals:
                    vals = [xs[j][0] for j in range(n) if groups[j] != groups[i] and kinds[j] == kinds[i] and xs[j]]
            else:
                vals = [xs[j][t] for j in range(n) if j != i and groups[j] == groups[i] and len(xs[j]) > t]
                if not vals:
                    vals = [xs[j][t] for j in range(n)
                            if groups[j] != groups[i] and kinds[j] == kinds[i] and len(xs[j]) > t]
            base[i][t] = sum(vals) / len(vals) if vals else xs[i][t]
    return base


class BatchScale:
    """s = EMA(decay) of the batch std of centred values, floored at floor_frac * s_0 (M5)."""

    def __init__(self, decay=0.9, floor_frac=0.05):
        self.decay, self.floor_frac, self.s, self.s0 = decay, floor_frac, None, None

    def update(self, centred):
        vals = [v for row in centred for v in row]
        if not vals:
            return self.value()
        m = sum(vals) / len(vals)
        std = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        if self.s is None:
            if std <= 1e-8:
                return 1.0                       # wait for a batch with signal before initialising
            self.s = self.s0 = std
        else:
            self.s = self.decay * self.s + (1 - self.decay) * std
        return self.value()

    def value(self):
        if self.s is None:
            return 1.0
        return max(self.s, self.floor_frac * self.s0)

    def state(self):
        return {"s": self.s, "s0": self.s0, "decay": self.decay, "floor_frac": self.floor_frac}

    def load(self, state):
        self.s, self.s0 = state.get("s"), state.get("s0")
        self.decay = state.get("decay", self.decay)
        self.floor_frac = state.get("floor_frac", self.floor_frac)


def advantages(arm, eps, gamma=1.0, conts=None, scaler=None):
    """Returns (A, x, baseline, s) for a batch of rewarded episodes (uses ep.r, ep.group, ep.kind)."""
    xs = [x_values(arm, e.r[:e.T] if e.T else e.r, gamma, (conts or {}).get(i)) for i, e in enumerate(eps)]
    groups = [e.group for e in eps]
    kinds = [e.kind for e in eps]
    base = loo_baselines(arm, xs, groups, kinds)
    centred = [[x - b for x, b in zip(xr, br)] for xr, br in zip(xs, base)]
    if scaler is None:
        vals = [v for row in centred for v in row]
        m = sum(vals) / max(1, len(vals))
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals))) or 1.0
    else:
        s = scaler.update(centred)
    A = [[v / s for v in row] for row in centred]
    return A, xs, base, s


def tied_groups(eps, A, tol=1e-6):
    """Groups whose advantages are all ~0 (no learning signal). They are skipped, never refilled (S1)."""
    by = {}
    for e, a in zip(eps, A):
        by.setdefault(e.group, []).extend(abs(v) for v in a[e.prefix:])
    return {g for g, vals in by.items() if not vals or max(vals) <= tol}
