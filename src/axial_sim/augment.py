"""Optional: how axial turns simulated seasons into training examples. Not needed to use the simulator.

Copied from axial (src/axial/tfm/simdata.py) without its network-specific encoding, so the
arrays are the raw values axial's encoder receives. Settings, all fixed a priori in axial:

  cut              each example sees weeks 0..t0, t0 ~ U{6..44} (real forecast dates span ~9-42),
                   and targets the next 4 weeks
  reporting noise  per-nation bias ~ U(-0.1, 0.1) on the log scale; the newest week gets
                   bias + N(0, 0.1^2), the week before half of both
  missing values   1% of input values, never the newest week
  ED availability  whole nation without ED 15%; newest week not yet public 40%; a stale feed of
                   2-6 weeks 5%; one location missing 3%; newest ED values run low
  gaps (optional)  after the above, on admissions only, from their own stream:
                   - dropouts: each location with probability 2% has its newest week cut to
                     U(5%, 30%) of its true count, and the aggregate loses the difference
                   - trailing gaps: each location with probability 15% misses its newest 1-3 weeks
                     (the aggregate keeps its value, as NHSN's US row does)
                   - late release: with probability 5% per nation, every series misses the newest week
Targets are the simulated values without reporting noise. Each nation gets its sum (admissions) or
population-weighted mean (ED%) as an extra first location, as the US comes first in real data.
"""
import numpy as np
import pandas as pd

from axial_sim import priors
from axial_sim.api import populations as us_populations
from axial_sim.seir import SimConfig, simulate

NATION_SIZES = (10, 20, 35, 52)
T0_RANGE = (6, 44)
HORIZONS = 4
REPORT_BIAS = 0.10
REPORT_SD = 0.10
P_MISSING = 0.01
ED_P_NONE, ED_P_LAG1, ED_P_STALE, ED_P_LOC = 0.15, 0.4, 0.05, 0.03
GAP_SHARE, GAP_MAX, GAP_P_ALL = 0.15, 3, 0.05
DROPOUT_P, DROPOUT_RANGE = 0.02, (0.05, 0.30)


def _ed_inputs(ed: np.ndarray, pop: np.ndarray, t0: int, rng: np.random.Generator):
    """ed (B, 52, L) true ED% for the locations (no aggregate); pop (B, L) without aggregate.
    Returns (inputs (B, t0+1, L+1), future (B, H, L+1)) with the pop-weighted aggregate first."""
    B, L = pop.shape

    def with_agg(e):
        w = np.where(np.isnan(e), 0.0, pop[:, None, :])
        agg = np.nansum(np.nan_to_num(e) * w, axis=2, keepdims=True) / np.where(w.sum(2, keepdims=True) > 0, w.sum(2, keepdims=True), np.nan)
        return np.concatenate([agg, e], axis=2)
    future = with_agg(ed[:, t0 + 1:t0 + 1 + HORIZONS])
    e = ed[:, :t0 + 1].copy()
    k = np.where(rng.random(B) < ED_P_LAG1, 1, 0)
    k = np.where(rng.random(B) < ED_P_STALE, rng.integers(2, 7, B), k)
    for b in range(B):
        if k[b]:
            e[b, t0 + 1 - k[b]:] = np.nan
        newest = t0 - k[b]
        e[b, newest] *= np.exp(-np.abs(rng.normal(0.03, 0.06, L)))           # first reports run low
        e[b, newest - 1] *= np.exp(-np.abs(rng.normal(0.01, 0.02, L)))
    e[rng.random((B, 1, L)).repeat(t0 + 1, 1) < ED_P_LOC] = np.nan
    e[rng.random(e.shape) < P_MISSING] = np.nan
    e[rng.random(B) < ED_P_NONE] = np.nan
    return with_agg(e), future


def add_gaps(inputs: np.ndarray, true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """inputs (B, T, L+1) with the aggregate first, true (B, T, L+1) the noise-free counts.
    Returns a copy with dropouts, trailing gaps and late releases (module docstring)."""
    x = inputs.copy()
    B, T, L1 = x.shape
    drop = rng.random((B, L1 - 1)) < DROPOUT_P
    frac = rng.uniform(*DROPOUT_RANGE, (B, L1 - 1))
    new = np.where(drop, frac * true[:, -1, 1:], x[:, -1, 1:])
    x[:, -1, 0] = np.maximum(x[:, -1, 0] - np.nansum(np.where(drop, x[:, -1, 1:] - new, 0.0), axis=1), 0.0)
    x[:, -1, 1:] = new
    gap = rng.random((B, L1 - 1)) < GAP_SHARE
    k = rng.integers(1, GAP_MAX + 1, (B, L1 - 1))
    blank = (np.arange(T)[None, :, None] >= T - k[:, None, :]) & gap[:, None, :]     # (B, T, L)
    x[:, :, 1:][blank] = np.nan
    x[rng.random(B) < GAP_P_ALL, -1, :] = np.nan
    return x


def cut(admissions: np.ndarray, pops: np.ndarray, t0: int, rng: np.random.Generator,
        ed: np.ndarray | None = None, ed_rng: np.random.Generator | None = None,
        gaps_rng: np.random.Generator | None = None) -> dict:
    """One training example per nation, observed through week t0.

    admissions (52, B, L) and ed (52, B, L) as from generate(); pops (B, L).
    ed_rng     stream for the ED availability draws (default rng)
    gaps_rng   if given, add gaps to the admissions inputs from this stream
    Returns numpy float64 arrays, each with the aggregate as location 0:
      inputs     (B, t0+1, L+1) noisy admissions, NaN = missing
      targets    (B, 4, L+1) true admissions in weeks t0+1..t0+4
      pops       (B, L+1)
      ed_inputs, ed_targets  the same for ED%, when ed is given
    """
    counts = admissions.transpose(1, 0, 2).astype(np.float64)                 # (B, 52, L)
    counts = np.concatenate([counts.sum(axis=2, keepdims=True), counts], axis=2)
    out = {}
    if ed is not None:
        out["ed_inputs"], out["ed_targets"] = _ed_inputs(ed.transpose(1, 0, 2).astype(np.float64),
                                                         pops.astype(np.float64), t0, ed_rng or rng)
    B = counts.shape[0]
    inputs = counts[:, :t0 + 1].copy()
    bias = rng.uniform(-REPORT_BIAS, REPORT_BIAS, (B, 1))
    inputs[:, -1] *= np.exp(bias + rng.normal(0, REPORT_SD, inputs[:, -1].shape))
    inputs[:, -2] *= np.exp(bias / 2 + rng.normal(0, REPORT_SD / 2, inputs[:, -2].shape))
    missing = rng.random(inputs.shape) < P_MISSING
    missing[:, -1] = False
    inputs[missing] = np.nan
    if gaps_rng is not None:
        inputs = add_gaps(inputs, counts[:, :t0 + 1], gaps_rng)
    out.update(inputs=inputs, targets=counts[:, t0 + 1:t0 + 1 + HORIZONS],
               pops=np.concatenate([pops.sum(axis=1, keepdims=True), pops], axis=1).astype(np.float64))
    return out


def training_batches(seed: int, n_nations: int = 128, batch_size: int = 32, prior="v5", gaps: bool = False,
                     pops: pd.Series | None = None):
    """axial's recipe: one chunk of n_nations from `seed`, a random nation size from NATION_SIZES,
    cut into batches of batch_size, each with its own t0. Yields cut() dicts plus "t0".

    The examples are exactly axial's for the same seed, prior and gaps setting. axial trains on
    seeds from 1,000,000 up and validates on seeds 1-16. Its current model (r2) used gaps=True
    with prior v3a (members without ED) and v5 (members with ED); earlier models used gaps=False.
    """
    p = priors.get(prior)
    pops = us_populations() if pops is None else pops
    rng = np.random.default_rng([seed, 1])  # streams separate from the simulator's own
    L = int(rng.choice(NATION_SIZES))
    obs, pop, ed, _, _ = simulate(pops, SimConfig(n_nations=n_nations, n_locations=L, seed=seed, prior=p))
    rng_ed = np.random.default_rng([seed, 5])
    rng_gaps = np.random.default_rng([seed, 9]) if gaps else None
    for i in range(0, n_nations, batch_size):
        t0 = int(rng.integers(T0_RANGE[0], T0_RANGE[1] + 1))
        b = cut(obs[:, i:i + batch_size], pop[i:i + batch_size], t0, rng,
                None if ed is None else ed[:, i:i + batch_size], rng_ed, rng_gaps)
        yield {**b, "t0": t0}
