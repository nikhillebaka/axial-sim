"""The package gives exactly axial's seasons, latent state and training examples. Runs only where
axial is importable (e.g. PYTHONPATH=~/Github/axial/src with axial's venv); skipped elsewhere."""
from types import SimpleNamespace

import numpy as np
import pytest

seir_ax = pytest.importorskip("axial.sim.seir")
simdata = pytest.importorskip("axial.tfm.simdata")
from axial.data.vintages import Vintages  # noqa: E402

from axial_sim import augment, generate, populations, priors  # noqa: E402

AXIAL_PRIORS = {"base": seir_ax.PRIOR, **simdata.PRIORS}
NAMES = list(priors.PRIORS)


def test_populations():
    a = Vintages().population
    assert populations().equals(a.astype(populations().dtype))
    assert list(populations().index) == list(a.index)


def test_prior_fields():
    assert seir_ax.Prior().__dict__ == priors.BASE.__dict__


@pytest.mark.parametrize("name", NAMES)
def test_prior_values(name):
    assert priors.PRIORS[name].__dict__ == AXIAL_PRIORS[name].__dict__


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed,n,L", [(0, 5, 10), (7, 9, 3), (123456, 4, 52)])
def test_seasons(name, seed, n, L):
    p = AXIAL_PRIORS[name]
    cfg = seir_ax.SimConfig(n_nations=n, n_locations=L, seed=seed, prior=p)
    s = generate(n, L, seed, name)
    if p.ed:
        obs, pop, ed = seir_ax.simulate_ed(Vintages().population, cfg)
        np.testing.assert_array_equal(s.ed, ed)
    else:
        obs, pop = seir_ax.simulate_arrays(Vintages().population, cfg)
        assert s.ed is None
    np.testing.assert_array_equal(s.admissions, obs)
    np.testing.assert_array_equal(s.populations, pop)
    assert all(v.shape == (n,) for v in s.params.values())


@pytest.mark.parametrize("name", ["v1", "v3a", "v3d", "v5d"])
def test_latent(name):
    cfg = seir_ax.SimConfig(n_nations=6, n_locations=7, seed=11, prior=AXIAL_PRIORS[name])
    _, _, _, rec = seir_ax.simulate_latent(Vintages().population, cfg)
    lat = generate(6, 7, 11, name, latent=True).latent
    pairs = dict(infections=rec["inf"], infections_b=rec["inf_b"], expected=rec["expected"],
                 S=rec["A"]["S"], I=rec["A"]["I"], S_b=rec["B"]["S"], I_b=rec["B"]["I"], multiplier=rec["mult"],
                 r0=rec["r0"], s0=rec["s0"], forcing_peak_day=rec["peak"], import_per_day=rec["imp"],
                 r0_b=rec["r0_b"], s0_b=rec["s0_b"], ihr=rec["ihr"], ihr_b=rec["ihr_b"])
    assert set(pairs) == set(lat)
    for k, v in pairs.items():
        if v is None:
            assert lat[k] is None, k
        else:
            np.testing.assert_array_equal(lat[k], v, err_msg=k)


@pytest.mark.parametrize("ko,off", [("ko_b", ["strain_b"]), ("ko_hol", ["holidays"]), ("ko_drift", ["drift"]),
                                    ("ko_sum", ["summer"]), ("ko_all", ["strain_b", "holidays", "drift", "summer"])])
def test_without_matches_knockouts(ko, off):
    cfg = seir_ax.SimConfig(n_nations=8, n_locations=6, seed=5, prior=AXIAL_PRIORS[ko])
    obs, pop = seir_ax.simulate_arrays(Vintages().population, cfg)
    s = generate(8, 6, 5, "v3a", without=off)
    np.testing.assert_array_equal(s.admissions, obs)
    np.testing.assert_array_equal(s.populations, pop)


def _stub_features(monkeypatch):
    def encode(inputs, pop, is_agg, ed_in=None, with_ed=False, *args):
        return {"inputs": inputs, "pops": pop, "ed_inputs": ed_in, "anchor": None, "ed_anchor": None, "ed_seen": None}
    monkeypatch.setattr(simdata, "features", SimpleNamespace(
        encode=encode, targets=lambda future, anchor: future, ed_targets=lambda f, anchor, seen: f))


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("name", ["v3a", "v5"])
def test_training_batches(monkeypatch, name, gaps):
    _stub_features(monkeypatch)
    for seed in (1_000_000, 1_000_017):
        reporting = augment.AXIAL if gaps else augment.AXIAL_NO_GAPS
        ours = list(augment.training_batches(seed, 64, 32, name, reporting=reporting))
        theirs = list(simdata.batches_from_seed(Vintages().population, seed, 64, 32, AXIAL_PRIORS[name], gaps=gaps))
        assert len(ours) == len(theirs) == 2
        for o, t in zip(ours, theirs):
            np.testing.assert_array_equal(o["inputs"], t["inputs"])
            np.testing.assert_array_equal(o["targets"], t["y"])
            np.testing.assert_array_equal(o["pops"], t["pops"])
            if AXIAL_PRIORS[name].ed:
                np.testing.assert_array_equal(o["ed_inputs"], t["ed_inputs"])
                np.testing.assert_array_equal(o["ed_targets"], t["y_ed"])
