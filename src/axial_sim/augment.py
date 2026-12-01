"""Optional: turn simulated seasons into forecasting examples, with switchable reporting artifacts.

An example cuts a season at week t0: the inputs are weeks 0..t0 as a forecaster would have seen
them, and the targets are the true values of the next 4 weeks. Each nation gets its sum
(admissions) or population-weighted mean (ED%) as an extra first location, as the US comes first
in real data.

What a forecaster "would have seen" is set by a Reporting: one field per artifact, each 0 (off)
by default. Turning one artifact on or off never changes the others' draws, so the same seed
gives the same examples apart from that artifact. Presets:

  CLEAN          nothing: inputs are the simulated values (the default)
  AXIAL          what axial's current model (r2) trains with
  AXIAL_NO_GAPS  what axial's earlier models trained with (AXIAL without the three gap artifacts)

Copied from axial (src/axial/tfm/simdata.py) without its network-specific encoding. With AXIAL
or AXIAL_NO_GAPS, training_batches gives exactly axial's examples.
"""
from dataclasses import dataclass

import numpy as np

from axial_sim import priors
from axial_sim.api import _pool
from axial_sim.seir import SimConfig, simulate

NATION_SIZES = (10, 20, 35, 52)
T0_RANGE = (6, 44)
HORIZONS = 4


@dataclass(frozen=True)
class Reporting:
    """Reporting artifacts applied to the inputs (never the targets). Probabilities are per
    location unless stated; 0 turns an artifact off."""
    # Revisions: the newest two weeks are first reports, later revised to the true value.
    revision_bias: float = 0.0       # per-nation log bias of the newest week ~ U(-b, b); the week before gets b/2
    revision_sd: float = 0.0         # log noise SD of the newest week; the week before gets half
    # Missing data.
    missing: float = 0.0             # share of admissions values missing at random (never the newest week)
    dropout: float = 0.0             # newest week is a partial report, a share dropout_range of the true count
    dropout_range: tuple = (0.05, 0.30)
    trailing_gap: float = 0.0        # location misses its newest 1..trailing_gap_max weeks (the total keeps its value)
    trailing_gap_max: int = 3
    late_release: float = 0.0        # per nation: every series misses the newest week
    # ED% availability (only with an ED prior).
    ed_unavailable: float = 0.0      # per nation: no ED data at all
    ed_lag: float = 0.0              # per nation: the newest ED week isn't public yet
    ed_stale: float = 0.0            # per nation: the ED feed stopped 2-6 weeks ago
    ed_location_missing: float = 0.0  # location has no ED data at all
    ed_missing: float = 0.0          # share of ED values missing at random
    ed_first_reports_low: bool = False  # the newest two available ED values run low, as first reports do


CLEAN = Reporting()
AXIAL_NO_GAPS = Reporting(revision_bias=0.10, revision_sd=0.10, missing=0.01, ed_unavailable=0.15, ed_lag=0.40,
                          ed_stale=0.05, ed_location_missing=0.03, ed_missing=0.01, ed_first_reports_low=True)
AXIAL = Reporting(**{**AXIAL_NO_GAPS.__dict__, "dropout": 0.02, "trailing_gap": 0.15, "late_release": 0.05})


def _ed_inputs(ed: np.ndarray, pop: np.ndarray, t0: int, rng: np.random.Generator, r: Reporting):
    """ed (B, 52, L) true ED% for the locations (no aggregate); pop (B, L) without aggregate.
    Returns (inputs (B, t0+1, L+1), future (B, H, L+1)) with the pop-weighted aggregate first.
    Every draw is made whatever the settings, so switching one artifact leaves the others unchanged."""
    B, L = pop.shape

    def with_agg(e):
        w = np.where(np.isnan(e), 0.0, pop[:, None, :])
        agg = np.nansum(np.nan_to_num(e) * w, axis=2, keepdims=True) / np.where(w.sum(2, keepdims=True) > 0, w.sum(2, keepdims=True), np.nan)
        return np.concatenate([agg, e], axis=2)
    future = with_agg(ed[:, t0 + 1:t0 + 1 + HORIZONS])
    e = ed[:, :t0 + 1].copy()
    k = np.where(rng.random(B) < r.ed_lag, 1, 0)
    k = np.where(rng.random(B) < r.ed_stale, rng.integers(2, 7, B), k)
    for b in range(B):
        if k[b]:
            e[b, t0 + 1 - k[b]:] = np.nan
        newest = t0 - k[b]
        low0, low1 = np.exp(-np.abs(rng.normal(0.03, 0.06, L))), np.exp(-np.abs(rng.normal(0.01, 0.02, L)))
        if r.ed_first_reports_low:
            e[b, newest] *= low0
            e[b, newest - 1] *= low1
    e[rng.random((B, 1, L)).repeat(t0 + 1, 1) < r.ed_location_missing] = np.nan
    e[rng.random(e.shape) < r.ed_missing] = np.nan
    e[rng.random(B) < r.ed_unavailable] = np.nan
    return with_agg(e), future


def add_gaps(inputs: np.ndarray, true: np.ndarray, rng: np.random.Generator, r: Reporting = AXIAL) -> np.ndarray:
    """inputs (B, T, L+1) with the aggregate first, true (B, T, L+1) the noise-free counts. Returns a copy
    with dropouts, trailing gaps and late releases at r's rates. Locations only, never the aggregate,
    except that a dropout takes its missing count off the aggregate and a late release blanks everything."""
    x = inputs.copy()
    B, T, L1 = x.shape
    drop = rng.random((B, L1 - 1)) < r.dropout
    frac = rng.uniform(*r.dropout_range, (B, L1 - 1))
    new = np.where(drop, frac * true[:, -1, 1:], x[:, -1, 1:])
    x[:, -1, 0] = np.maximum(x[:, -1, 0] - np.nansum(np.where(drop, x[:, -1, 1:] - new, 0.0), axis=1), 0.0)
    x[:, -1, 1:] = new
    gap = rng.random((B, L1 - 1)) < r.trailing_gap
    k = rng.integers(1, r.trailing_gap_max + 1, (B, L1 - 1))
    blank = (np.arange(T)[None, :, None] >= T - k[:, None, :]) & gap[:, None, :]     # (B, T, L)
    x[:, :, 1:][blank] = np.nan
    x[rng.random(B) < r.late_release, -1, :] = np.nan
    return x


def cut(admissions: np.ndarray, pops: np.ndarray, t0: int, rng: np.random.Generator,
        ed: np.ndarray | None = None, ed_rng: np.random.Generator | None = None,
        gaps_rng: np.random.Generator | None = None, reporting: Reporting = CLEAN) -> dict:
    """One example per nation, observed through week t0.

    admissions (52, B, L) and ed (52, B, L) as from generate(); pops (B, L).
    reporting  which artifacts to apply to the inputs (default CLEAN: none)
    ed_rng     stream for the ED artifacts (default rng)
    gaps_rng   stream for dropouts, trailing gaps and late releases (default rng)
    Returns numpy float64 arrays, each with the aggregate as location 0:
      inputs     (B, t0+1, L+1) admissions as reported, NaN = missing
      targets    (B, 4, L+1) true admissions in weeks t0+1..t0+4
      pops       (B, L+1)
      ed_inputs, ed_targets  the same for ED%, when ed is given
    """
    r = reporting
    counts = admissions.transpose(1, 0, 2).astype(np.float64)                 # (B, 52, L)
    counts = np.concatenate([counts.sum(axis=2, keepdims=True), counts], axis=2)
    out = {}
    if ed is not None:
        out["ed_inputs"], out["ed_targets"] = _ed_inputs(ed.transpose(1, 0, 2).astype(np.float64),
                                                         pops.astype(np.float64), t0, ed_rng or rng, r)
    B = counts.shape[0]
    inputs = counts[:, :t0 + 1].copy()
    bias = rng.uniform(-r.revision_bias, r.revision_bias, (B, 1))
    inputs[:, -1] *= np.exp(bias + rng.normal(0, r.revision_sd, inputs[:, -1].shape))
    inputs[:, -2] *= np.exp(bias / 2 + rng.normal(0, r.revision_sd / 2, inputs[:, -2].shape))
    missing = rng.random(inputs.shape) < r.missing
    missing[:, -1] = False
    inputs[missing] = np.nan
    if r.dropout or r.trailing_gap or r.late_release:
        inputs = add_gaps(inputs, counts[:, :t0 + 1], gaps_rng or rng, r)
    out.update(inputs=inputs, targets=counts[:, t0 + 1:t0 + 1 + HORIZONS],
               pops=np.concatenate([pops.sum(axis=1, keepdims=True), pops], axis=1).astype(np.float64))
    return out


def training_batches(seed: int, n_nations: int = 128, batch_size: int = 32, prior="v3a",
                     reporting: Reporting = CLEAN, without=(), pops=None):
    """One chunk of n_nations seasons from `seed`, with a random nation size from NATION_SIZES, cut
    into batches of batch_size, each at its own t0 ~ U{6..44}. Yields cut() dicts plus "t0".

    prior, without, pops  as in generate(); ED inputs and targets come only with an ED prior
    reporting             the artifacts on the inputs (default CLEAN: none)

    With reporting=AXIAL these are exactly the examples axial's current model trains on for that
    seed and prior (v3a for members without ED, v5 with); AXIAL_NO_GAPS gives its earlier models'.
    axial trains on seeds from 1,000,000 up and validates on seeds 1-16.
    """
    p = priors.without(prior, *without)
    rng = np.random.default_rng([seed, 1])  # streams separate from the simulator's own
    L = int(rng.choice(NATION_SIZES))
    obs, pop, ed, _, _ = simulate(_pool(pops), SimConfig(n_nations=n_nations, n_locations=L, seed=seed, prior=p))
    rng_ed = np.random.default_rng([seed, 5])
    rng_gaps = np.random.default_rng([seed, 9])
    for i in range(0, n_nations, batch_size):
        t0 = int(rng.integers(T0_RANGE[0], T0_RANGE[1] + 1))
        b = cut(obs[:, i:i + batch_size], pop[i:i + batch_size], t0, rng,
                None if ed is None else ed[:, i:i + batch_size], rng_ed, rng_gaps, reporting)
        yield {**b, "t0": t0}
