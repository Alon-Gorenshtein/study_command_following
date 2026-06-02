"""Pure-numpy competing-risks tools: Aalen-Johansen cumulative incidence, bootstrap CIs,
permutation test for a between-group CIF difference at a horizon. No survival-package dependency."""
import numpy as np


def aalen_johansen(time, event, causes, grid):
    """time: float array (>0); event: 0=censored else cause code. Returns dict cause-> CIF at grid."""
    time = np.asarray(time, float); event = np.asarray(event, int)
    uniq = np.unique(time[event != 0])
    S = 1.0
    tgrid = []; series = {c: [] for c in causes}; cif = {c: 0.0 for c in causes}
    for ut in uniq:
        nr = np.sum(time >= ut)
        if nr == 0:
            continue
        d_all = np.sum((time == ut) & (event != 0))
        for c in causes:
            dc = np.sum((time == ut) & (event == c))
            cif[c] += S * (dc / nr)
        tgrid.append(ut)
        for c in causes:
            series[c].append(cif[c])
        S *= (1 - d_all / nr)
    tgrid = np.array(tgrid)
    res = {}
    for c in causes:
        arr = np.array(series[c]) if len(series[c]) else np.array([])
        res[c] = np.array([arr[tgrid <= g][-1] if (len(tgrid) and np.any(tgrid <= g)) else 0.0
                           for g in grid])
    return res


def cif_bootstrap(time, event, causes, grid, cause, B=500, seed=0):
    time = np.asarray(time, float); event = np.asarray(event, int)
    rng = np.random.default_rng(seed); n = len(time); est = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        est.append(aalen_johansen(time[idx], event[idx], causes, grid)[cause])
    est = np.vstack(est)
    return np.percentile(est, 2.5, 0), np.percentile(est, 97.5, 0)


def cif_perm_test(time, event, group, causes, cause, horizon, B=2000, seed=0):
    """Two-sided permutation test on CIF(cause) at `horizon` between the two groups in `group`."""
    time = np.asarray(time, float); event = np.asarray(event, int); g = np.asarray(group)
    levels = np.unique(g)
    rng = np.random.default_rng(seed)

    def stat(gg):
        a = gg == levels[0]
        ca = aalen_johansen(time[a], event[a], causes, [horizon])[cause][0]
        cb = aalen_johansen(time[~a], event[~a], causes, [horizon])[cause][0]
        return ca - cb

    obs = stat(g); cnt = 0
    for _ in range(B):
        if abs(stat(rng.permutation(g))) >= abs(obs):
            cnt += 1
    return obs, (cnt + 1) / (B + 1)
