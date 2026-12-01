"""generate(n_nations, n_locations, seed, prior) -> Seasons."""
import csv
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from axial_sim import priors
from axial_sim.seir import Prior, SimConfig, simulate


def _pandas():
    try:
        import pandas
    except ImportError:
        raise ImportError("this needs pandas: pip install 'axial-sim[pandas]' (or pip install pandas)") from None
    return pandas


@lru_cache(maxsize=1)
def _us_table() -> tuple[tuple[str, int], ...]:
    """(FIPS code, population) rows of data/populations.csv, US first."""
    with files("axial_sim").joinpath("data/populations.csv").open() as f:
        return tuple((r["location"], int(r["population"])) for r in csv.DictReader(f))


def populations():
    """Populations of the 50 states, DC, Puerto Rico and the US (FluSight's locations.csv), as a
    pandas Series indexed by FIPS code, US first. Needs pandas. A simulated nation's locations are
    drawn from these, without the US, with replacement."""
    pd = _pandas()
    codes, pops = zip(*_us_table())
    return pd.Series(pops, index=pd.Index(codes, name="location"), name="population", dtype="int64")


def _pool(pops) -> np.ndarray:
    """The populations to draw locations from, as a 1-d int64 array: the US jurisdictions by default,
    any sequence of numbers, or a pandas Series (a "US" entry is dropped, as in populations())."""
    if pops is None:
        return np.array([p for code, p in _us_table() if code != "US"], dtype=np.int64)
    if hasattr(pops, "drop") and hasattr(pops, "index"):
        pops = pops.drop("US", errors="ignore")
    pool = np.asarray(pops, dtype=np.int64).ravel()
    if pool.size == 0 or (pool <= 0).any():
        raise ValueError("pops must be a non-empty set of positive populations")
    return pool


@dataclass
class Seasons:
    """n simulated nations (seasons) of L locations, 52 weeks from the first week of August.

    admissions   (52, n, L) int64 weekly hospital admissions, with count noise
    populations  (n, L) int64
    ed           (52, n, L) float64 percent of ED visits that are for flu, or None if the prior has no ED
    params       dict of (n,) arrays, the nation-level draws (see the README for the list)
    seed, prior  what produced them (prior with any switched-off components); the same seed and
                 prior always give the same seasons
    latent       None unless generate(..., latent=True); then a dict of the hidden state:
                   infections, infections_b   (364, n, L) daily new infections, strains A and B
                   S, I, S_b, I_b             (364, n, L) susceptible and infectious counts after each day
                   expected                   (52, n, L) expected admissions, before count noise
                   multiplier                 (364, n, L) M(t), or None for priors without drift or holidays
                   r0, s0, r0_b, s0_b, forcing_peak_day, import_per_day, ihr, ihr_b
                                              (n, L) location-level draws
                 For renewal-family nations (params["renewal"], priors v3b and v3d) the infections are the
                 renewal model's, but S, I and the location draws belong to the SEIR run they replaced.
    """
    admissions: np.ndarray
    populations: np.ndarray
    ed: np.ndarray | None
    params: dict
    seed: int
    prior: Prior
    latent: dict | None = None

    def to_frame(self):
        """A pandas DataFrame in long format: nation, location (0..L-1, or "NAT" for the nation's sum),
        week (0..51), admissions, population, rate per 100k, and ed when present (the nation's ED% is
        the population-weighted mean). Needs pandas."""
        pd = _pandas()
        _, n, L = self.admissions.shape
        pop = np.concatenate([self.populations, self.populations.sum(1, keepdims=True)], 1)
        adm = np.concatenate([self.admissions, self.admissions.sum(2, keepdims=True)], 2)
        idx = pd.MultiIndex.from_product([range(52), range(n), [*range(L), "NAT"]],
                                         names=["week", "nation", "location"])
        df = pd.DataFrame({"admissions": adm.ravel(), "population": np.broadcast_to(pop, adm.shape).ravel()},
                          index=idx)
        df["rate"] = df["admissions"] / df["population"] * 1e5
        if self.ed is not None:
            nat = (self.ed * self.populations).sum(2, keepdims=True) / self.populations.sum(1)[None, :, None]
            df["ed"] = np.concatenate([self.ed, nat], 2).ravel()
        return df.reset_index().sort_values(["nation", "location", "week"], key=_loc_key).reset_index(drop=True)


def _loc_key(s):
    return s.map(lambda v: 10 ** 6 if v == "NAT" else v) if s.name == "location" else s


def generate(n_nations: int = 100, n_locations: int = 52, seed: int = 0, prior: str | Prior = "v3a",
             without=(), pops=None, latent: bool = False) -> Seasons:
    """Simulate n_nations independent flu seasons of n_locations locations each.

    seed     any non-negative integer. To simulate more, use more seeds rather than one huge
             call (the CLI does exactly that); memory grows with n_nations * n_locations.
    prior    a name from PRIORS or a seir.Prior. The default, v3a, simulates admissions only;
             use v5 (or v5c, v5d) to also get ED%
    without  components of the prior to switch off, from priors.COMPONENTS, e.g. ("strain_b", "holidays")
    pops     populations to draw locations from: a sequence of numbers or a pandas Series
             (default: the US states, DC and Puerto Rico)
    latent   also return the hidden state (Seasons.latent). Same counts either way; its arrays
             take about 20 KB per location.
    """
    p = priors.without(prior, *without)
    cfg = SimConfig(n_nations=n_nations, n_locations=n_locations, seed=seed, prior=p)
    obs, pop, ed, par, lat = simulate(_pool(pops), cfg, latent)
    return Seasons(obs, pop, ed, par, seed, p, lat)
