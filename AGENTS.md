# Notes for agents working on axial-sim

The README is for people using the package. This file is for changing it.

axial-sim is the flu-season simulator from axial (github.com/nikhillebaka/axial), packaged so
others can use it. Its one hard promise: for a given seed, prior and numpy version, its seasons and
training examples are identical to axial's. Most of the rules below protect that.

## Setup and tests

```bash
uv sync                  # .venv with numpy, pandas and pytest (pinned in uv.lock)
uv run pytest            # standalone tests; the axial comparison is skipped
```

The comparison with axial (`tests/test_matches_axial.py`) needs an axial checkout and its
requirements. Run it after any change to `seir.py`, `priors.py` or `augment.py`:

```bash
PYTHONPATH=~/Github/axial/src uv run --with-requirements ~/Github/axial/src/axial/requirements.lock pytest
```

If you don't have axial, say so in your summary rather than claiming parity.

## Layout

- `src/axial_sim/seir.py`: the simulator. `Prior` holds every setting; `simulate()` draws a batch
  of seasons.
- `src/axial_sim/priors.py`: the named priors (`PRIORS`) and the component switches (`COMPONENTS`,
  `without()`).
- `src/axial_sim/api.py`: `generate()` and `Seasons`, the public entry point. pandas is imported
  only inside `to_frame()` and `populations()`.
- `src/axial_sim/augment.py`: forecasting examples, with one switch per reporting artifact
  (`Reporting`).
- `src/axial_sim/cli.py`: `axial-sim generate`, seasons to `.npz` chunks.
- `src/axial_sim/data/populations.csv`: the only real data, US jurisdiction populations.

## Rules

1. **Don't change the order, number or shape of random draws** in existing code. Any change,
   even moving a line, gives different seasons for every seed and breaks the match with axial.
   Refactors must leave `test_matches_axial.py` passing unchanged.
2. **New simulator features are off by default and draw from their own stream.** Streams in use:
   `default_rng(seed)` is the core; `[seed, 2]` drift and holidays; `[seed, 3]` summer circulation
   and the renewal family; `[seed, 4]` ED%; `[seed, 6]` ED ratio changes. In `augment.py`:
   `[seed, 1]` nation size, cut week and admissions artifacts; `[seed, 5]` ED artifacts; `[seed, 9]`
   gaps. axial also uses 7 and 8, so start new streams at 10. Add a new feature's switch to
   `priors.COMPONENTS`, and a named prior to `PRIORS` only if axial has one.
3. **Reporting artifacts make every draw whatever their settings.** A switched-off artifact still
   draws and discards, so switching one never changes the others.
   `test_reporting_artifacts_are_independent` checks this; extend `ARTIFACTS` there for a new one.
4. **The core needs only numpy.** Anything else goes in an optional extra in `pyproject.toml` and
   is imported where it's used, with an error that names the extra (see `api._pandas`).
5. **Defaults stay minimal:** admissions from v3a, clean inputs. Features are switched on, never off.

## Keeping up with axial

axial's copies are `src/axial/sim/seir.py` and `src/axial/tfm/simdata.py`. The CHANGELOG records
the axial commit this package last matched. To catch up:

```bash
git -C ~/Github/axial log --oneline <that commit>..HEAD -- src/axial/sim/seir.py src/axial/tfm/simdata.py
```

Port what changes seasons or the recipe of its current model, add the new priors to the comparison
test, and leave out axial's experiments that weren't adopted and its network encoding (see the
README, "Provenance and tests"). axial's experiment ledger (`src/axial/experiments/`) says which
settings were adopted.

## Releasing

Bump the version in `pyproject.toml`, `src/axial_sim/__init__.py` and `CITATION.cff` (with its
`date-released`) together, add a CHANGELOG entry (what changed, and whether any output changed for
the same seed and prior), and update the README where behavior changed. Keep the docs plain: say what something does and when to use it.
Measured numbers (speed, memory) need a measurement.
