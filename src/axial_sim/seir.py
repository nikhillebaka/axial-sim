"""Stochastic two-strain metapopulation SEIR simulator of flu seasons.

One simulated season is a "nation" of L locations, run daily from Aug 1 for
52 weeks. In each location and for each strain (A, and with some probability a
later B wave with independent immunity):

    S -> E -> I -> R   latent 2 days, infectious 3 days, binomial transitions
    force of infection = beta(t) * [(1 - c) * I_loc / N_loc + c * I_nation / N_nation]
                         + background importation
    beta(t) = R0 * gamma * (1 + A * cos(2 pi (t - t_peak) / 365)) * M(t)

M(t) is 1 unless the optional transmission parts are on (simulator v2):
  drift     exp(nation + location Ornstein-Uhlenbeck processes), mean one
  holidays  a multiplier on days Dec 21 - Jan 2 (school winter break),
            with the window jittered by nation and location
Optionally, expected admissions on days Dec 22 - Jan 4 (same jitter) are also
multiplied by a holiday care-seeking factor.

R0 is not drawn directly. We draw the effective reproduction number at peak
forcing, Reff = R0 * s0 * (1 + A), and solve for R0. Real seasons always take
off with moderate growth, and drawing R0 and s0 independently produces both
fizzles and explosions.

Coupling c to national prevalence and a shared seasonal driver (with location
offsets) keep locations loosely synchronized, as real states are.

Weekly admissions ~ NegBin(mean = IHR * infections, delayed one week, + an optional
constant background of sporadic admissions, size k).
The IHR has a nation-level draw (season severity) times a location multiplier.
Populations are sampled from the real jurisdictions, so small locations get
realistic count noise.

The prior (PRIOR) is the only thing tuned, and it is matched only to season-shape
summaries from seasons before 2024/25: NHSN 2022/23-2023/24 and FluSurv-NET
2010/11-2022/23. It never sees validation or test seasons.

Copied from axial (src/axial/sim/seir.py at e0ea865). Changes: the geo-mixing mode
(geo_kind, kappa) is removed, and _simulate also returns the nation-level draws. For a
given seed and prior, the output is identical to axial's (tests/test_matches_axial.py).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LATENT_DAYS, INFECTIOUS_DAYS = 2.0, 3.0
DAYS = 364


@dataclass(frozen=True)
class Prior:
    reff: tuple = (1.12, 1.45)              # uniform, strain A, Reff at peak forcing
    s0: tuple = (0.5, 0.8)                  # uniform, susceptible fraction at Aug 1
    forcing_amp: tuple = (0.1, 0.35)        # uniform
    forcing_peak_day: tuple = (128.0, 25.0)  # normal (mean, sd); day 128 ~ Dec 7
    loc_phase_sd: float = 25.0              # days, location offset of the forcing peak
    loc_r0_sd: float = 0.07                 # lognormal location heterogeneity in R0
    loc_s0_sd: float = 0.04                 # normal, on the susceptible fraction
    coupling: tuple = (0.0, 0.15)           # uniform
    import_per_100k_day: tuple = (0.002, 0.05)  # log-uniform background seeding
    loc_import_sd: float = 1.0              # lognormal location multiplier on seeding
    ihr: tuple = (0.0009, 0.0032)           # log-uniform, admissions per infection
    loc_ihr_sd: float = 0.35                # lognormal location multiplier
    nb_size: tuple = (15.0, 80.0)           # uniform negative-binomial size
    p_strain_b: float = 0.5
    reff_b: tuple = (1.03, 1.25)
    s0_b: tuple = (0.55, 0.9)
    b_delay_days: tuple = (30.0, 90.0)      # extra delay of B's seeding window
    ihr_b_factor: tuple = (0.3, 0.8)
    background_per_100k: tuple = (0.0, 0.0)  # log-uniform weekly sporadic admissions; (0, 0) = none
    loc_background_sd: float = 0.5          # lognormal location multiplier
    drift_sd_max: float = 0.0               # nation stationary SD of log beta ~ U(0, max); 0 = no drift
    drift_loc_ratio: float = 0.5            # location SD / nation SD
    drift_days: tuple = (14.0, 56.0)        # log-uniform OU correlation time
    holiday_beta: tuple = (1.0, 1.0)        # uniform beta multiplier in the winter break; (1, 1) = none
    holiday_days: tuple = (142, 154)        # Dec 21 - Jan 2, days since Aug 1 (inclusive)
    holiday_shift_days: int = 3             # nation shift ~ uniform integer in [-3, 3]
    holiday_loc_sd: float = 2.0             # location shift ~ N(0, sd^2) days, rounded
    holiday_care: tuple = (1.0, 1.0)        # uniform admissions multiplier; (1, 1) = none
    holiday_care_days: tuple = (143, 156)   # Dec 22 - Jan 4, admission days since Aug 1 (inclusive)
    # Round 7 (simulator v3). Off by default and drawn from their own stream, so v1/v2 are unchanged.
    summer_frac: float = 0.0                # share of nations whose strain A already circulates on Aug 1
    summer_i0: tuple = (1e-6, 1e-4)         # log-uniform initial infected fraction for those nations
    renewal_frac: float = 0.0               # share of nations drawn from the renewal family (_renewal_nation)
    rn_reff: tuple = (1.0, 1.6)             # uniform, R at the seasonal peak with S = s0
    rn_s0: tuple = (0.4, 0.9)
    rn_amp: tuple = (0.0, 0.35)             # seasonal cosine amplitude
    rn_peak_day: tuple = (128.0, 40.0)      # normal (mean, sd)
    rn_drift_sd: tuple = (0.0, 0.4)         # uniform nation SD of log R drift (location SD 0.5x)
    rn_drift_days: tuple = (20.0, 120.0)    # log-uniform OU correlation time
    rn_i0: tuple = (1e-8, 3e-5)             # log-uniform daily incidence (fraction) over the 14 days before Aug 1
    rn_b_reff: tuple = (1.0, 1.4)
    rn_b_s0: tuple = (0.5, 0.9)
    rn_b_start: tuple = (0.0, 150.0)        # uniform start day of the second strain's seeding
    # Round 8: an NSSP-like series, percent of ED visits for influenza (simulate_ed). Its own stream.
    ed: bool = False
    ed_scale: tuple = (0.3, 1.25)           # log-uniform nation ED% per admission per 100k (strain A)
    ed_loc_sd: float = 0.3                  # lognormal location multiplier on the scale
    ed_drift: tuple = (-1.0, 0.2)           # uniform log change of the scale from season week 10 to 35
    ed_b_factor: tuple = (0.8, 1.5)         # B's ED visits per infection relative to A's (admissions: ihr_b_factor)
    ed_lead_days: tuple = (0, 7)            # integer uniform: ED leads admissions by this many days
    ed_floor: tuple = (0.02, 0.35)          # log-uniform nation non-epidemic ED%
    ed_floor_loc_sd: float = 0.4
    ed_noise: tuple = (0.02, 0.06)          # uniform nation multiplicative noise SD, plus 0.05 sqrt(1e6 / pop)
    ed_decouple: tuple = (0.0, 0.0)         # round 8 v5c: uniform share of ED activity on its own timing; (0, 0) = none
    ed_decouple_shift: tuple = (-28, 14)    # integer uniform days that share is shifted (negative = earlier)


PRIOR = Prior()


def _u(rng, lo_hi, size):
    return rng.uniform(lo_hi[0], lo_hi[1], size)


def _logu(rng, lo_hi, size):
    return np.exp(rng.uniform(np.log(lo_hi[0]), np.log(lo_hi[1]), size))


def _holidays_on(p: Prior) -> bool:
    return tuple(p.holiday_beta) != (1.0, 1.0) or tuple(p.holiday_care) != (1.0, 1.0)


def _transmission_multiplier(rng, p: Prior, n: int, L: int, shift):
    """M(t) of shape (DAYS, n, L), or None when drift and the break multiplier are both off."""
    if p.drift_sd_max <= 0 and tuple(p.holiday_beta) == (1.0, 1.0):
        return None
    log_m = np.zeros((DAYS, n, L))
    if p.drift_sd_max > 0:
        s_nat = rng.uniform(0, p.drift_sd_max, n)[:, None]
        s_loc = p.drift_loc_ratio * s_nat
        rho = np.exp(-1 / _logu(rng, p.drift_days, n))[:, None]
        x_nat = rng.normal(0, 1, (n, 1)) * s_nat
        x_loc = rng.normal(0, 1, (n, L)) * s_loc
        for t in range(DAYS):
            log_m[t] = x_nat + x_loc
            x_nat = rho * x_nat + np.sqrt(1 - rho ** 2) * s_nat * rng.normal(0, 1, (n, 1))
            x_loc = rho * x_loc + np.sqrt(1 - rho ** 2) * s_loc * rng.normal(0, 1, (n, L))
        log_m -= (s_nat ** 2 + s_loc ** 2) / 2
    if tuple(p.holiday_beta) != (1.0, 1.0):
        m = _u(rng, p.holiday_beta, n)[:, None]
        t = np.arange(DAYS)[:, None, None]
        in_break = (t >= p.holiday_days[0] + shift) & (t <= p.holiday_days[1] + shift)
        log_m += np.where(in_break, np.log(m), 0.0)
    return np.exp(log_m)


def _run_strain(rng, pop, r0, s0, amp, peak_day, coupling, imp, start_day, mult=None, i0=None):
    """Daily stochastic SEIR for one strain. pop: (n, L) ints. mult: optional M(t), (DAYS, n, L).
    Returns daily new infections (DAYS, n, L)."""
    gamma, sigma = 1 / INFECTIOUS_DAYS, 1 / LATENT_DAYS
    S = np.round(pop * s0).astype(np.int64)
    E = np.zeros_like(S)
    I = np.zeros_like(S)
    if i0 is not None:  # round 7: already circulating on day 0 (split E/I by their mean durations)
        I = np.minimum(np.round(pop * i0 * INFECTIOUS_DAYS / (INFECTIOUS_DAYS + LATENT_DAYS)).astype(np.int64), S)
        E = np.minimum(np.round(pop * i0 * LATENT_DAYS / (INFECTIOUS_DAYS + LATENT_DAYS)).astype(np.int64), S - I)
        S = S - I - E
    nat_pop = pop.sum(axis=1, keepdims=True)
    new_inf = np.zeros((DAYS,) + pop.shape, dtype=np.int64)
    for t in range(DAYS):
        beta = r0 * gamma * (1 + amp * np.cos(2 * np.pi * (t - peak_day) / 365))
        if mult is not None:
            beta = beta * mult[t]
        prev = (1 - coupling) * I / pop + coupling * I.sum(axis=1, keepdims=True) / nat_pop
        seeding = imp * (t >= start_day)
        p_inf = 1 - np.exp(-(beta * prev + seeding))
        ni = rng.binomial(S, np.clip(p_inf, 0, 1))
        ne = rng.binomial(E, 1 - np.exp(-sigma))
        nr = rng.binomial(I, 1 - np.exp(-gamma))
        S, E, I = S - ni, E + ni - ne, I + ne - nr
        new_inf[t] = ni
    return new_inf


def _gi_weights(mean=3.6, sd=1.6, days=14) -> np.ndarray:
    """Daily generation-interval weights, gamma(mean, sd) discretized on days 1..days."""
    from scipy.stats import gamma
    k, th = (mean / sd) ** 2, sd ** 2 / mean
    w = np.diff(gamma.cdf(np.arange(0, days + 1) + 0.5, k, scale=th))[0:days]
    return w / w.sum()


def _renewal_strain(rng, pop, reff, s0, amp, peak_day, logm, imp, start_day, i0):
    """Daily stochastic renewal process with susceptible depletion for (n, L) locations.
    R_t = R0 (1 + amp cos(2 pi (t - peak)/365)) exp(logm_t) S_t / N, R0 set so R at the peak with S = s0 is reff."""
    w = _gi_weights()
    G = len(w)
    r0 = reff / (s0 * (1 + amp))
    S = np.round(pop * s0).astype(float)
    hist = np.zeros((G,) + pop.shape)
    hist[:] = pop * i0                                     # incidence over the days before Aug 1 (newest last)
    out = np.zeros((DAYS,) + pop.shape, dtype=np.int64)
    for t in range(DAYS):
        rt = r0 * (1 + amp * np.cos(2 * np.pi * (t - peak_day) / 365)) * np.exp(logm[t]) * S / pop
        lam = rt * (w[::-1, None, None] * hist).sum(axis=0) + imp * pop * (t >= start_day)
        new = np.minimum(rng.poisson(np.maximum(lam, 0)), S)
        S -= new
        out[t] = new
        hist = np.concatenate([hist[1:], new[None]])
    return out


def _ou(rng, n, L, sd_range, days_range):
    """Mean-corrected log multiplier (DAYS, n, L): nation OU plus location OU at half its SD."""
    s_nat = rng.uniform(*sd_range, n)[:, None]
    s_loc = 0.5 * s_nat
    rho = np.exp(-1 / _logu(rng, days_range, n))[:, None]
    x_nat, x_loc = rng.normal(0, 1, (n, 1)) * s_nat, rng.normal(0, 1, (n, L)) * s_loc
    out = np.zeros((DAYS, n, L))
    for t in range(DAYS):
        out[t] = x_nat + x_loc
        x_nat = rho * x_nat + np.sqrt(1 - rho ** 2) * s_nat * rng.normal(0, 1, (n, 1))
        x_loc = rho * x_loc + np.sqrt(1 - rho ** 2) * s_loc * rng.normal(0, 1, (n, L))
    return out - (s_nat ** 2 + s_loc ** 2) / 2


def _renewal_nations(rng, p: Prior, pop, imp, shift):
    """Round 7 renewal family: daily infections of strains A and B for nations pop (m, L)."""
    m, L = pop.shape
    nat = lambda d: d[:, None]
    amp = nat(_u(rng, p.rn_amp, m))
    peak = nat(rng.normal(*p.rn_peak_day, m)) + rng.normal(0, p.loc_phase_sd, (m, L))
    logm = _ou(rng, m, L, p.rn_drift_sd, p.rn_drift_days)
    if tuple(p.holiday_beta) != (1.0, 1.0) and shift is not None:
        hb = _u(rng, p.holiday_beta, m)[:, None]
        t = np.arange(DAYS)[:, None, None]
        logm = logm + np.where((t >= p.holiday_days[0] + shift) & (t <= p.holiday_days[1] + shift), np.log(hb), 0.0)
    het = lambda: np.exp(rng.normal(0, p.loc_r0_sd, (m, L)))
    s0 = np.clip(nat(_u(rng, p.rn_s0, m)) + rng.normal(0, p.loc_s0_sd, (m, L)), 0.05, 0.99)
    i0 = nat(_logu(rng, p.rn_i0, m)) * np.exp(rng.normal(0, 0.5, (m, L)))
    a = _renewal_strain(rng, pop, nat(_u(rng, p.rn_reff, m)) * het(), s0, amp, peak, logm, imp, 0, i0)
    has_b = rng.random(m) < 0.5
    s0b = np.clip(nat(_u(rng, p.rn_b_s0, m)) + rng.normal(0, p.loc_s0_sd, (m, L)), 0.05, 0.99)
    b = _renewal_strain(rng, pop, nat(_u(rng, p.rn_b_reff, m)) * het(), s0b, amp, peak, logm,
                        imp * has_b[:, None], nat(_u(rng, p.rn_b_start, m)), np.zeros((m, L)))
    return a, b


@dataclass
class SimConfig:
    n_nations: int = 10
    n_locations: int = 20
    seed: int = 0
    prior: Prior = field(default_factory=Prior)


def simulate_arrays(populations: pd.Series, cfg: SimConfig = SimConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Simulate cfg.n_nations independent seasons. Returns weekly admissions
    (52, n_nations, n_locations) and populations (n_nations, n_locations).
    Week 0 is the first week of August."""
    return _simulate(populations, cfg)[:2]


def simulate_ed(populations: pd.Series, cfg: SimConfig = SimConfig()):
    """simulate_arrays plus an NSSP-like ED% series (52, n_nations, n_locations); needs prior.ed."""
    assert cfg.prior.ed, "simulate_ed needs a prior with ed=True"
    obs, pop, ed, _ = _simulate(populations, cfg)
    return obs, pop, ed


def _ed_series(rng, p: Prior, inf, inf_b, ihr, pop):
    """Round 8: weekly ED% from daily infections. ED visits per infection follow the admission rate
    (B scaled by ed_b_factor), lead admissions by 0-7 days, and are a share of all ED visits through a
    nation scale (ED% per admission per 100k) that drifts over the season, plus a floor and noise."""
    n, L = pop.shape
    nat = lambda d: d[:, None]
    daily = (inf + nat(_u(rng, p.ed_b_factor, n)) * inf_b) * ihr                # admission-equivalent
    lead = rng.integers(p.ed_lead_days[0], p.ed_lead_days[1] + 1, n)
    shifted = np.zeros_like(daily)
    for s in np.unique(lead):                                                    # admissions lag infection 7 days
        k = 7 - s
        m = lead == s
        shifted[k:, m] = daily[:DAYS - k, m] if k else daily[:, m]
    if p.ed_decouple[1] > 0:  # v5c: part of ED activity follows its own timing (e.g. a pediatric wave)
        rho = _u(rng, p.ed_decouple, n)
        sh = rng.integers(p.ed_decouple_shift[0], p.ed_decouple_shift[1] + 1, n)
        alt = np.zeros_like(shifted)
        for i in range(n):
            s = int(sh[i])
            if s >= 0:
                alt[s:, i] = shifted[:DAYS - s, i] if s else shifted[:, i]
            else:
                alt[:DAYS + s, i] = shifted[-s:, i]
        shifted = (1 - rho)[None, :, None] * shifted + rho[None, :, None] * alt
    weekly = shifted.reshape(52, 7, n, L).sum(axis=1) / pop[None] * 1e5          # per 100k
    scale = nat(_logu(rng, p.ed_scale, n)) * np.exp(rng.normal(0, p.ed_loc_sd, (n, L)))
    tau = np.clip((np.arange(52) - 10) / 25, 0, 1)[:, None, None]
    scale = scale[None] * np.exp(nat(_u(rng, p.ed_drift, n))[None] * tau)
    floor = nat(_logu(rng, p.ed_floor, n)) * np.exp(rng.normal(0, p.ed_floor_loc_sd, (n, L)))
    sd = nat(_u(rng, p.ed_noise, n)) + 0.05 * np.sqrt(1e6 / pop)
    return (floor[None] + scale * weekly) * np.exp(rng.normal(0, 1, (52, n, L)) * sd[None])


def _simulate(populations: pd.Series, cfg: SimConfig):
    """(admissions, populations, ED% or None, params): params holds the nation-level draws, each (n,).
    Splitting draws out into params never changes the order of draws, so outputs match axial's."""
    p, rng = cfg.prior, np.random.default_rng(cfg.seed)
    n, L = cfg.n_nations, cfg.n_locations
    real_pops = populations.drop("US", errors="ignore").to_numpy()
    pop = rng.choice(real_pops, size=(n, L)).astype(np.int64)
    par = {}

    def nation(draw):  # one value per nation, broadcast over locations
        return draw[:, None]

    amp = nation(_u(rng, p.forcing_amp, n))
    s0_nat = _u(rng, p.s0, n)
    reff = _u(rng, p.reff, n)
    r0 = nation(reff / (s0_nat * (1 + amp[:, 0]))) * np.exp(rng.normal(0, p.loc_r0_sd, (n, L)))
    s0 = np.clip(nation(s0_nat) + rng.normal(0, p.loc_s0_sd, (n, L)), 0.05, 0.99)
    peak_nat = rng.normal(*p.forcing_peak_day, n)
    peak = nation(peak_nat) + rng.normal(0, p.loc_phase_sd, (n, L))
    coupling = nation(_u(rng, p.coupling, n))
    imp_nat = _logu(rng, p.import_per_100k_day, n)
    imp = nation(imp_nat) / 1e5 * np.exp(rng.normal(0, p.loc_import_sd, (n, L)))
    par.update(reff=reff, s0=s0_nat, forcing_amp=amp[:, 0], forcing_peak_day=peak_nat, coupling=coupling[:, 0],
               import_per_100k_day=imp_nat)
    # Drawn from its own stream, so turning drift or holidays on leaves the other draws unchanged.
    rng_v2 = np.random.default_rng([cfg.seed, 2])
    shift = (rng_v2.integers(-p.holiday_shift_days, p.holiday_shift_days + 1, n)[:, None]
             + np.round(rng_v2.normal(0, p.holiday_loc_sd, (n, L)))) if _holidays_on(p) else None
    mult = _transmission_multiplier(rng_v2, p, n, L, shift)
    rng_v3 = np.random.default_rng([cfg.seed, 3])
    i0 = None
    if p.summer_frac > 0:
        i0 = nation(_logu(rng_v3, p.summer_i0, n) * (rng_v3.random(n) < p.summer_frac)) * np.exp(rng_v3.normal(0, 0.5, (n, L)))
    inf = _run_strain(rng, pop, r0, s0, amp, peak, coupling, imp, start_day=0, mult=mult, i0=i0)
    par["summer_i0"] = i0.mean(axis=1) if i0 is not None else np.zeros(n)  # 0 = not circulating on Aug 1

    has_b = rng.random(n) < p.p_strain_b
    s0_b_nat = _u(rng, p.s0_b, n)
    reff_b = _u(rng, p.reff_b, n)
    r0_b = nation(reff_b / (s0_b_nat * (1 + amp[:, 0]))) * np.exp(rng.normal(0, p.loc_r0_sd, (n, L)))
    s0_b = np.clip(nation(s0_b_nat) + rng.normal(0, p.loc_s0_sd, (n, L)), 0.05, 0.99)
    b_start = nation(peak.mean(axis=1) - 60 + _u(rng, p.b_delay_days, n))
    inf_b = _run_strain(rng, pop, r0_b, s0_b, amp, peak, coupling, imp * has_b[:, None], b_start, mult)
    par.update(has_b=has_b, reff_b=reff_b, s0_b=s0_b_nat, b_start_day=b_start[:, 0])

    rn = np.zeros(n, bool)
    if p.renewal_frac > 0:  # round 7: replace a share of nations by the renewal family
        rn = rng_v3.random(n) < p.renewal_frac
        if rn.any():
            a_rn, b_rn = _renewal_nations(rng_v3, p, pop[rn], imp[rn], shift[rn] if shift is not None else None)
            inf, inf_b = inf.copy(), inf_b.copy()
            inf[:, rn], inf_b[:, rn] = a_rn, b_rn
    par["renewal"] = rn  # True: the SEIR draws above were replaced by the renewal family's

    ihr_nat = _logu(rng, p.ihr, n)
    ihr = nation(ihr_nat) * np.exp(rng.normal(0, p.loc_ihr_sd, (n, L)))
    ihr_b_factor = _u(rng, p.ihr_b_factor, n)
    ihr_b = ihr * nation(ihr_b_factor)
    par.update(ihr=ihr_nat, ihr_b_factor=ihr_b_factor)
    daily_h = inf * ihr + inf_b * ihr_b
    weekly = daily_h.reshape(52, 7, n, L).sum(axis=1)
    weekly = np.concatenate([np.zeros((1, n, L)), weekly[:-1]])  # ~1 week infection-to-admission delay
    if tuple(p.holiday_care) != (1.0, 1.0):  # week w holds admission days 7w .. 7w + 6
        c = _u(rng_v2, p.holiday_care, n)[:, None]
        day = 7 * np.arange(52)[:, None, None] + np.arange(7)  # (52, 1, 7)
        lo, hi = p.holiday_care_days[0] + shift, p.holiday_care_days[1] + shift  # (n, L)
        frac = ((day[..., None, None] >= lo) & (day[..., None, None] <= hi)).mean(axis=2)[:, 0]  # (52, n, L)
        weekly = weekly * (1 + (c - 1) * frac)
    k = nation(_u(rng, p.nb_size, n))
    par["nb_size"] = k[:, 0]
    if p.background_per_100k[1] > 0:  # drawn only when enabled, so older corpora are unchanged
        bg_nat = _logu(rng, p.background_per_100k, n)
        bg = nation(bg_nat) * np.exp(rng.normal(0, p.loc_background_sd, (n, L)))
        weekly = weekly + bg[None] * pop[None] / 1e5
        par["background_per_100k"] = bg_nat
    obs = rng.negative_binomial(k, k / (k + np.maximum(weekly, 1e-9)))
    ed = _ed_series(np.random.default_rng([cfg.seed, 4]), p, inf, inf_b, ihr, pop) if p.ed else None
    return obs, pop, ed, par


def simulate(populations: pd.Series, cfg: SimConfig = SimConfig()) -> pd.DataFrame:
    """simulate_arrays as a long frame with series, season, date, count, pop,
    rate (per 100k). Each nation also gets an aggregate series named
    "<nation>-NAT". Dates are fake (seasons from 1901 on) so they never collide
    with real data."""
    obs, pop = simulate_arrays(populations, cfg)
    n, L = cfg.n_nations, cfg.n_locations
    rows = []
    for i in range(n):
        year = 1901 + i
        dates = pd.date_range(pd.Timestamp(f"{year}-08-01") + pd.offsets.Week(weekday=5), periods=52, freq="7D")
        season = f"{year}/{str(year + 1)[2:]}"
        counts = obs[:, i, :]
        for j in range(L):
            rows.append(pd.DataFrame({"series": f"sim{i:03d}-{j:02d}", "season": season, "date": dates,
                                      "count": counts[:, j], "pop": pop[i, j]}))
        rows.append(pd.DataFrame({"series": f"sim{i:03d}-NAT", "season": season, "date": dates,
                                  "count": counts.sum(axis=1), "pop": pop[i].sum()}))
    out = pd.concat(rows, ignore_index=True)
    out["rate"] = out["count"] / out["pop"] * 1e5
    return out
