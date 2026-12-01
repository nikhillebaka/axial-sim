# Changelog

## Unreleased

- AGENTS.md (and CLAUDE.md, which points to it): rules for changing the package.
- MIT license, with the FluSight hub's notice for `populations.csv`; CITATION.cff for citing the
  package; license, author and repository metadata in `pyproject.toml`.

## 0.3.0 (2026-11-30)

Still matches axial at commit 1135ec1. Every season and training example is unchanged for the same
seed, prior and numpy version.

- **Packaged with uv.** Built with `uv_build`; `uv.lock` pins the dev environment; pytest moved to
  a `dev` dependency group, so the `test` extra is gone. pip installs work as before.
- **pandas is optional.** The package needs only numpy. `to_frame()` and `populations()` need
  the `pandas` extra and say so if it's missing.
- **Default prior is now v3a** (admissions only) in `generate()`, `augment.training_batches()` and
  the CLI, instead of v5. Admissions are identical; pass `prior="v5"` to get ED% as before.
- **`pops=` takes any list or array** of populations, not only a pandas Series.
- **Simulator components can be switched off by name:** `generate(..., without=[...])`,
  `training_batches(..., without=[...])` and `axial-sim generate --without ...`. The names are in
  `priors.COMPONENTS`; with axial's knockout settings they reproduce its `ko_*` priors.
- **Each reporting artifact has its own switch** (`augment.Reporting`): revisions, missing values,
  dropouts, trailing gaps, late releases and five ED availability artifacts. The default is now
  `CLEAN` (none); `AXIAL` and `AXIAL_NO_GAPS` reproduce axial's examples. Switching one artifact
  leaves the others unchanged. `training_batches(..., gaps=True)` is replaced by
  `reporting=augment.AXIAL`.
- **Corrected** the 0.2.0 README, which said switching a simulator component off left every other
  draw unchanged. It leaves their distributions unchanged; the seasons are re-drawn.

## 0.2.0 (2026-11-30)

Brought up to date with axial at commit 1135ec1. Every season and training example from 0.1.0
is unchanged for the same seed, prior and numpy version.

- **New priors** `v3c`, `v3s`, `v3d` and `v5d`, from axial's later simulator experiments.
- **Latent state.** `generate(..., latent=True)` returns daily infections, S and I, expected
  admissions before count noise, M(t) and the location-level draws.
- **Gap augmentation.** `augment.training_batches(..., gaps=True)` reproduces the missing weeks,
  late releases and partial reports that axial's current model trained with.
- **No scipy.** The renewal family's generation-interval weights are stored as constants, so the
  `renewal` extra is gone.
- **Removed** `seir.simulate_arrays`, `seir.simulate_ed`, the unused long-format `seir.simulate`
  and the `PRIOR_TFM*` names in `priors`. Use `generate()` and `PRIORS`.
- **Documented** that numpy 2.5 gives different (equally valid) seasons from numpy 2.2–2.4.

## 0.1.0 (2026-11-02)

First release: the simulator from axial at commit e0ea865, with priors `base` to `v5c`, the CLI
and the training-example module.
