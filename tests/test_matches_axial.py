"""The package gives exactly axial's seasons and training examples. Runs only where axial is importable
(e.g. PYTHONPATH=~/Github/axial/src with axial's venv); skipped elsewhere."""
from types import SimpleNamespace

import numpy as np
import pytest

seir_ax = pytest.importorskip("axial.sim.seir")
simdata = pytest.importorskip("axial.tfm.simdata")
from axial.data.vintages import Vintages  # noqa: E402

from axial_sim import augment, generate, populations, priors  # noqa: E402

NAMES = ["base", "v1", "v2", "v3a", "v3b", "v5", "v5c"]
AXIAL_PRIORS = {"base": seir_ax.PRIOR, **simdata.PRIORS}


def test_populations():
    a = Vintages().population
    assert populations().equals(a.astype(populations().dtype))
    assert list(populations().index) == list(a.index)


def test_prior_values():
    for name in NAMES:
        assert priors.PRIORS[name].__dict__ == AXIAL_PRIORS[name].__dict__, name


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


def _stub_features(monkeypatch):
    def encode(inputs, pop, is_agg, ed_in=None, with_ed=False):
        return {"inputs": inputs, "pops": pop, "ed_inputs": ed_in, "anchor": None, "ed_anchor": None, "ed_seen": None}
    monkeypatch.setattr(simdata, "features", SimpleNamespace(
        encode=encode, targets=lambda future, anchor: future, ed_targets=lambda f, anchor, seen: f))


@pytest.mark.parametrize("name", ["v3a", "v5"])
def test_training_batches(monkeypatch, name):
    _stub_features(monkeypatch)
    for seed in (1_000_000, 1_000_017):
        ours = list(augment.training_batches(seed, 64, 32, name))
        theirs = list(simdata.batches_from_seed(Vintages().population, seed, 64, 32, AXIAL_PRIORS[name]))
        assert len(ours) == len(theirs) == 2
        for o, t in zip(ours, theirs):
            np.testing.assert_array_equal(o["inputs"], t["inputs"])
            np.testing.assert_array_equal(o["targets"], t["y"])
            np.testing.assert_array_equal(o["pops"], t["pops"])
            if AXIAL_PRIORS[name].ed:
                np.testing.assert_array_equal(o["ed_inputs"], t["ed_inputs"])
                np.testing.assert_array_equal(o["ed_targets"], t["y_ed"])
