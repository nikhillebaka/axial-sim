"""The main entry point: generate(n_nations, n_locations, seed, prior) -> Seasons."""
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import pandas as pd

from axial_sim import priors
from axial_sim.seir import Prior, SimConfig, _simulate


def populations() -> pd.Series:
    """US jurisdiction populations (FluSight hub locations.csv), indexed by FIPS code, US first.
    Locations of a simulated nation are drawn from these, without the US, with replacement."""
    df = pd.read_csv(files("axial_sim").joinpath("data/populations.csv"), dtype={"location": str})
    return df.set_index("location")["population"]


@dataclass
class Seasons:
    """n simulated nations (seasons) of L locations, 52 weeks from the first week of August.

    admissions   (52, n, L) int64, weekly hospital admissions, with count noise
    populations  (n, L) int64
    ed           (52, n, L) float64 percent of ED visits for flu, or None if the prior has no ED stream
    params       dict of (n,) arrays, the nation-level draws (reff, s0, ihr, has_b, ...)
    seed, prior  what produced them; the same seed and prior always give the same seasons
    """
    admissions: np.ndarray
    populations: np.ndarray
    ed: np.ndarray | None
    params: dict
    seed: int
    prior: Prior

    def to_frame(self) -> pd.DataFrame:
        """Long format: nation, location (0..L-1, or "NAT" for the nation's sum), week (0..51),
        admissions, population, rate per 100k, and ed when present (the national ED% is
        population-weighted)."""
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


def _loc_key(s: pd.Series) -> pd.Series:
    return s.map(lambda v: 10 ** 6 if v == "NAT" else v) if s.name == "location" else s


def generate(n_nations: int = 100, n_locations: int = 52, seed: int = 0, prior: str | Prior = "v5",
             pops: pd.Series | None = None) -> Seasons:
    """Simulate n_nations independent flu seasons of n_locations locations each.

    seed     any non-negative integer; nations from one call share it, so to simulate more,
             use more seeds rather than one huge call (see cli.py, which does exactly that)
    prior    a name from priors.PRIORS ("v5" is what axial's final models used) or a Prior
    pops     populations to draw locations from (default: the US jurisdictions)
    """
    p = priors.get(prior)
    cfg = SimConfig(n_nations=n_nations, n_locations=n_locations, seed=seed, prior=p)
    obs, pop, ed, par = _simulate(populations() if pops is None else pops, cfg)
    return Seasons(obs, pop, ed, par, seed, p)
