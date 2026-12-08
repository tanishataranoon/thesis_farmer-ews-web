"""Hazard-structured outputs ("hs"): forecast the WEATHER, then apply the official hazard rules.

Instead of learning "drought yes/no" directly, a model forecasts the distribution of
the two physical drivers of next week, as 21 quantiles (1% ... 99%):

    rain7  = total rain on days t+1 .. t+7              (modelled as log(1 + mm))
    tmax7  = hottest daily Tmax on days t+1 .. t+7      (deg C)

The hazards then follow EXACTLY from their definitions:

    drought  (SPI-30 at t+7 <= -1)  <=>  rain7 <= rain_needed      (rain_needed known on the issue day:
                                          the gamma SPI fit inverted, minus the rain already fallen;
                                          tests/test_no_leakage.py checks the equivalence on the data)
        P(drought)   = P(rain7 <= rain_needed)        (0 when rain_needed <= 0: no drought possible)
    heat class (BMD) from the 36 / 40 deg C edges
        P(class 0)   = P(tmax7 < 36),  P(class 1) = P(36 <= tmax7 < 40),  P(class 2) = P(tmax7 >= 40)
    compound (drought AND heat class >= 1)
        P(compound)  = P(drought) * P(tmax7 >= 36)    (the two drivers' uncertainties treated as
                                                       independent GIVEN the forecast)

So the model only has to learn what is genuinely unknown (next week's weather); the
SPI gamma transform and the thresholds are not re-learned from rare labels. The
same rule is used by every model (deep or GBM), so comparisons stay fair, and the
farmer bulletin reads the same numbers ("you need X mm; expected Y-Z mm").
"""

import numpy as np

# quantile levels: dense in both tails (drought = low rain tail, heat = high Tmax tail)
LEVELS = np.array([0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                   0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99])
N_LEVELS = len(LEVELS)


def rain_transform(mm):
    return np.log1p(np.clip(np.asarray(mm, float), 0.0, None))


def rain_inverse(z):
    return np.expm1(np.clip(np.asarray(z, float), 0.0, None))


def structured_targets(idx) -> np.ndarray:
    """(N, 2): [log(1 + rain on t+1..t+7), hottest Tmax on t+1..t+7]. Targets only, never inputs."""
    return np.stack([rain_transform(idx["rain7_future"].values), idx["tmax_future"].values], axis=1).astype(np.float32)


# ----------------------------------------------------------------------
# Quantiles -> probabilities (numpy; used after training, by every model)
# ----------------------------------------------------------------------
def cdf_from_quantiles(Q: np.ndarray, x, levels: np.ndarray = LEVELS) -> np.ndarray:
    """P(Y <= x) for each row, from sorted quantiles Q (N, K).

    Linear between quantiles; exponential tails outside [Q_1%, Q_99%] so far-off values
    still get small, ordered probabilities (no ties at exactly 0 or 1).
    """
    Q = np.maximum.accumulate(np.asarray(Q, float), axis=1)      # guard: sorted
    x = np.broadcast_to(np.asarray(x, float), (Q.shape[0],)).copy()
    N, K = Q.shape
    tau = np.asarray(levels, float)
    eps = 1e-6
    p = np.empty(N)
    k = (Q < x[:, None]).sum(1)                                 # how many quantiles are below x
    lo, hi = k == 0, k == K
    mid = ~(lo | hi)
    # interior: linear between Q[k-1] and Q[k]
    km = k[mid]
    r = np.where(mid)[0]
    q0, q1 = Q[r, km - 1], Q[r, km]
    w = np.clip((x[mid] - q0) / np.maximum(q1 - q0, eps), 0, 1)
    p[mid] = tau[km - 1] + w * (tau[km] - tau[km - 1])
    # lower tail: tau0 * exp((x - Q0) / s),  s matches the slope between the first two quantiles
    s_lo = np.maximum(Q[lo, 1] - Q[lo, 0], eps) / np.log(tau[1] / tau[0])
    p[lo] = tau[0] * np.exp(np.clip((x[lo] - Q[lo, 0]) / s_lo, -50, 0))
    # upper tail: 1 - (1 - tauK) * exp(-(x - QK) / s)
    s_hi = np.maximum(Q[hi, -1] - Q[hi, -2], eps) / np.log((1 - tau[-2]) / (1 - tau[-1]))
    p[hi] = 1 - (1 - tau[-1]) * np.exp(-np.clip((x[hi] - Q[hi, -1]) / s_hi, 0, 50))
    return np.clip(p, 0.0, 1.0)


def hazard_probabilities(rain_q, tmax_q, rain_needed, heat_edges, compound_min_class=1) -> dict:
    """rain_q: (N, K) quantiles of log(1 + rain7); tmax_q: (N, K) quantiles of tmax7 in deg C;
    rain_needed: (N,) mm. Returns p_drought, p_heat (N, 3), p_compound, p_heat_ge (N,)."""
    need = np.asarray(rain_needed, float)
    ok = np.isfinite(need)
    p_d = np.full(len(need), np.nan)
    p_d[ok] = cdf_from_quantiles(rain_q[ok], rain_transform(need[ok]))
    p_d[ok & (need <= 0)] = 0.0                                   # would need negative rain: no drought
    e1, e2 = float(heat_edges[0]), float(heat_edges[1])
    # class edges are ">= edge" (np.digitize): P(class >= 1) = 1 - P(Y < e1)
    F1, F2 = cdf_from_quantiles(tmax_q, e1), cdf_from_quantiles(tmax_q, e2)
    p_heat = np.stack([F1, np.clip(F2 - F1, 0, 1), 1 - F2], axis=1)
    p_heat = p_heat / p_heat.sum(1, keepdims=True)
    p_ge = 1 - F1 if int(compound_min_class) <= 1 else 1 - F2
    return {"p_drought": p_d, "p_heat": p_heat, "p_compound": p_d * p_ge, "p_heat_ge": p_ge}


def summary_columns(rain_q, tmax_q) -> dict:
    """All forecast quantiles in physical units: rain7_q01 ... rain7_q99 (mm) and tmax7_q01 ... tmax7_q99
    (deg C). The bulletin uses q10 / q50 / q90; the crop advisory uses all 21 (crop heat limits)."""
    out = {}
    for i, q in enumerate(LEVELS):
        k = int(round(float(q) * 100))
        out[f"rain7_q{k:02d}"] = rain_inverse(rain_q[:, i])
        out[f"tmax7_q{k:02d}"] = tmax_q[:, i]
    return out


# ----------------------------------------------------------------------
# Torch parts (imported lazily so baselines do not need torch)
# ----------------------------------------------------------------------
def make_torch_parts():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.stats import norm

    class MonotoneQuantiles(nn.Module):
        """Raw (B, K) -> sorted quantiles: q_1 = base, q_k = q_{k-1} + softplus(.) (never cross).

        Offsets are set so that raw = 0 gives the quantiles of a standard normal, i.e. the
        model starts from 'the training climatology' of the (standardized) target."""

        def __init__(self, levels=LEVELS):
            super().__init__()
            z = norm.ppf(np.asarray(levels, float))
            gaps = np.diff(z)
            self.register_buffer("base0", torch.tensor(float(z[0])))
            self.register_buffer("gap0", torch.tensor(np.log(np.expm1(gaps)), dtype=torch.float32))

        def forward(self, raw):
            first = raw[:, :1] + self.base0
            steps = F.softplus(raw[:, 1:] + self.gap0)
            return torch.cat([first, first + torch.cumsum(steps, dim=1)], dim=1)

    def pinball_loss(q, y, levels_t):
        """Mean quantile (pinball) loss; rows with a missing target are ignored."""
        ok = torch.isfinite(y)
        if not ok.any():
            return q.sum() * 0.0
        d = y[ok].unsqueeze(1) - q[ok]
        return torch.maximum(levels_t * d, (levels_t - 1) * d).mean()

    return MonotoneQuantiles, pinball_loss


def to_physical(rain_q_std, tmax_q_std, q_scaler):
    """Undo the target standardization: rain -> log(1 + mm), Tmax -> deg C."""
    m, s = np.asarray(q_scaler.mean_, float), np.asarray(q_scaler.std_, float)
    return rain_q_std * s[0] + m[0], tmax_q_std * s[1] + m[1]


def probabilities_for_rows(rain_q_phys, tmax_q_phys, idx_rows, cfg) -> dict:
    """hazard_probabilities with the edges from the config and rain_needed from the sample index."""
    return hazard_probabilities(rain_q_phys, tmax_q_phys, idx_rows["rain_needed"].values,
                                cfg["targets"]["heat"]["class_edges"],
                                int(cfg["targets"].get("compound", {}).get("heat_class_min", 1)))
