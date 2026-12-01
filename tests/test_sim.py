import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from axial_sim import PRIORS, api, augment, generate, populations
from axial_sim.cli import main


def test_populations():
    pytest.importorskip("pandas")
    p = populations()
    assert p.index[0] == "US" and len(p) == 53
    assert (p > 0).all() and p.index.is_unique


@pytest.mark.parametrize("name", sorted(PRIORS))
def test_shapes_and_determinism(name):
    a, b = generate(6, 8, 3, name), generate(6, 8, 3, name)
    assert a.admissions.shape == (52, 6, 8) and a.populations.shape == (6, 8)
    assert (a.admissions >= 0).all()
    np.testing.assert_array_equal(a.admissions, b.admissions)
    assert (a.ed is None) == (not PRIORS[name].ed)
    if a.ed is not None:
        assert a.ed.shape == (52, 6, 8) and (a.ed > 0).all()
    assert not np.array_equal(a.admissions, generate(6, 8, 4, name).admissions)


def test_to_frame():
    pytest.importorskip("pandas")
    s = generate(3, 4, 0, "v5")
    df = s.to_frame()
    assert len(df) == 52 * 3 * 5
    nat = df[df.location == "NAT"].set_index(["nation", "week"])["admissions"]
    locs = df[df.location != "NAT"].groupby(["nation", "week"])["admissions"].sum()
    assert nat.sort_index().equals(locs.sort_index())
    first = df[(df.nation == 1) & (df.location == 2)]["admissions"].to_numpy()
    np.testing.assert_array_equal(first, s.admissions[:, 1, 2])


def test_cut():
    s = generate(5, 6, 1, "v5")
    rng = np.random.default_rng(0)
    b = augment.cut(s.admissions, s.populations, 20, rng, s.ed, np.random.default_rng(1))
    assert b["inputs"].shape == (5, 21, 7) and b["targets"].shape == (5, 4, 7)
    np.testing.assert_array_equal(b["targets"][:, :, 1:], s.admissions[21:25].transpose(1, 0, 2))
    np.testing.assert_array_equal(b["targets"][:, :, 0], s.admissions[21:25].sum(2).T)
    assert b["ed_inputs"].shape == (5, 21, 7)


def test_latent():
    a, b = generate(4, 5, 2, "v3a"), generate(4, 5, 2, "v3a", latent=True)
    assert a.latent is None
    np.testing.assert_array_equal(a.admissions, b.admissions)      # recording draws no random numbers
    lat = b.latent
    assert lat["infections"].shape == (364, 4, 5) and lat["expected"].shape == (52, 4, 5)
    assert lat["r0"].shape == (4, 5)
    np.testing.assert_array_equal(lat["S"][:-1] - lat["S"][1:], lat["infections"][1:])   # S only loses infections
    assert np.corrcoef(lat["expected"].ravel(), b.admissions.ravel())[0, 1] > 0.9


def test_clean_reporting_is_the_truth():
    for b in augment.training_batches(5, 64, 32, "v5"):
        assert not np.isnan(b["inputs"]).any() and not np.isnan(b["ed_inputs"]).any()
        assert (b["inputs"] == np.round(b["inputs"])).all()          # integer counts, no noise


ARTIFACTS = ["revision_bias", "revision_sd", "missing", "dropout", "trailing_gap", "late_release",
             "ed_unavailable", "ed_lag", "ed_stale", "ed_location_missing", "ed_missing", "ed_first_reports_low"]


def _only(*names):
    return replace(augment.CLEAN, **{n: getattr(augment.AXIAL, n) for n in names})


def _batches(r):
    return list(augment.training_batches(7, 64, 32, "v5", reporting=r))


def test_reporting_artifacts_are_independent():
    full = _batches(augment.AXIAL)
    singles = {n: _batches(_only(n)) for n in ARTIFACTS}
    for key in ("inputs", "ed_inputs"):          # each artifact blanks the same cells alone as with all the others
        for i, b in enumerate(full):
            union = np.zeros(b[key].shape, bool)
            for n in ARTIFACTS:
                union |= np.isnan(singles[n][i][key])
            np.testing.assert_array_equal(np.isnan(b[key]), union)
    values = _batches(_only("revision_bias", "revision_sd", "dropout"))   # the value-changing artifacts
    for b, v in zip(full, values):
        seen = ~np.isnan(b["inputs"])
        np.testing.assert_array_equal(b["inputs"][seen], v["inputs"][seen])
        np.testing.assert_array_equal(b["targets"], v["targets"])
    assert all(np.isnan(b["inputs"]).any() for b in full)


def test_without():
    s, b = generate(30, 5, 3, "v3a", without=["strain_b"]), generate(30, 5, 3, "v3a")
    assert not s.params["has_b"].any() and b.params["has_b"].any()
    np.testing.assert_array_equal(s.params["reff"], b.params["reff"])             # drawn before the change
    np.testing.assert_array_equal(generate(4, 5, 3, "v2", without=["summer"]).admissions,
                                  generate(4, 5, 3, "v2").admissions)            # already off: no change
    assert generate(4, 5, 3, "v5", without=["ed_decoupling", "ed_ratio_changes"]).ed is not None
    lat = generate(5, 4, 1, "v3a", without=["drift", "holidays"], latent=True).latent
    assert lat["multiplier"] is None
    with pytest.raises(ValueError):
        generate(2, 2, 0, without=["vaccination"])


def test_cli(tmp_path, capsys):
    args = ["generate", "--out", str(tmp_path), "--nations", "25", "--chunk", "10", "--locations", "5",
            "--seed-start", "40", "--prior", "v5", "--without", "holidays", "--workers", "2"]
    main(args)
    files = sorted(tmp_path.glob("chunk_*.npz"))
    assert [f.name for f in files] == [f"chunk_{s:09d}.npz" for s in (40, 41, 42)]
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["seeds"] == [40, 42] and m["nations"] == 30 and m["without"] == ["holidays"]
    with np.load(files[1]) as z:
        s = generate(10, 5, 41, "v5", without=["holidays"])
        np.testing.assert_array_equal(z["admissions"], s.admissions)
        np.testing.assert_allclose(z["ed"], s.ed, rtol=1e-6)
        np.testing.assert_array_equal(z["params/reff"], s.params["reff"])
    mtime = files[0].stat().st_mtime_ns
    main(args)                                                      # resume: nothing redone
    assert files[0].stat().st_mtime_ns == mtime
    with pytest.raises(SystemExit):
        main([*args[:-4], "--prior", "v3b", "--workers", "1"])      # same folder, different run


def test_defaults_are_admissions_only():
    s = generate(3, 4, 0)
    assert s.ed is None and s.prior == PRIORS["v3a"]
    np.testing.assert_array_equal(s.admissions, generate(3, 4, 0, "v5").admissions)   # v5 only adds ED
    assert all("ed_inputs" not in b for b in augment.training_batches(2, 8, 4))


def test_population_pools():
    us = generate(4, 6, 1)
    pool = [p for code, p in api._us_table() if code != "US"]
    np.testing.assert_array_equal(generate(4, 6, 1, pops=pool).admissions, us.admissions)
    assert set(generate(5, 3, 2, pops=[1000, 2000]).populations.ravel()) <= {1000, 2000}
    with pytest.raises(ValueError):
        generate(2, 2, 0, pops=[0, 10])
    pd = pytest.importorskip("pandas")
    np.testing.assert_array_equal(generate(4, 6, 1, pops=populations()).admissions, us.admissions)   # "US" dropped
    np.testing.assert_array_equal(generate(4, 6, 1, pops=pd.Series(pool)).admissions, us.admissions)


def test_without_pandas(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)       # import pandas now fails
    s = generate(3, 4, 0, "v5")
    assert s.ed is not None and next(augment.training_batches(3, 8, 4, "v5"))["ed_inputs"].shape[0] == 4
    with pytest.raises(ImportError, match="axial-sim\\[pandas\\]"):
        s.to_frame()
    with pytest.raises(ImportError):
        populations()
