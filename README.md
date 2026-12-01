# axial-sim

The simulator behind axial's flu forecasting models, as a standalone package. It generates
synthetic US flu seasons: weekly hospital admissions, and optionally the percent of emergency
department (ED) visits that are for flu, for "nations" made of several locations. The only real
data it uses is census population. It needs only numpy.

Use it for anything that needs many plausible seasons: pretraining a model, testing an inference
method against known parameters, or checking how a model behaves on seasons bigger or stranger
than history.

## Install

```bash
uv add git+https://github.com/nikhillebaka/axial-sim.git            # in a uv project
pip install git+https://github.com/nikhillebaka/axial-sim.git       # anywhere else
```

That installs numpy and nothing else. For `to_frame()` and `populations()`, add the `pandas` extra:

```bash
uv add "axial-sim[pandas] @ git+https://github.com/nikhillebaka/axial-sim.git"
pip install "axial-sim[pandas] @ git+https://github.com/nikhillebaka/axial-sim.git"
```

## What's optional

The default is the smallest useful thing: weekly admissions from the v3a prior, and, when you
make forecasting examples, inputs with no reporting artifacts. Everything else is a switch.

| you want | use |
|---|---|
| a simpler epidemic (no strain B, no holidays, no drift, ...) | `generate(..., without=["strain_b", "holidays"])` ([components](#switching-components-off)) |
| ED% alongside admissions | an ED prior: `prior="v5"` (or `v5c`, `v5d`) |
| forecasting examples with revisions, missing weeks, late releases, ... | `augment.Reporting`, one switch per artifact ([examples](#forecasting-examples-optional)) |
| the hidden epidemic (infections, S, I, location-level parameters) | `generate(..., latent=True)` |
| a long-format table | `Seasons.to_frame()`, with pandas installed |
| locations drawn from other populations | `generate(..., pops=[...])` |
| millions of seasons on disk | the `axial-sim` command |

## Quick start

```python
from axial_sim import generate

s = generate(n_nations=1000, n_locations=52, seed=0)
s.admissions        # (52, 1000, 52) weekly admissions; week 0 is the first week of August
s.populations       # (1000, 52) population of each simulated location
s.params["reff"]    # (1000,) the draws behind each season (list below)
s.ed                # None: the default prior, v3a, has no ED stream

s = generate(1000, 52, seed=0, prior="v5")
s.ed                # (52, 1000, 52) percent of ED visits for flu; admissions are as above
df = s.to_frame()   # long format, with each nation's total as location "NAT" (needs pandas)
```

The same seed and prior always give the same seasons (on the same numpy version; see
[Reproducibility](#reproducibility)). Nations within one call are independent. To simulate more,
use more seeds rather than one very large call: memory grows with `n_nations × n_locations`,
and 1,000 nations of 52 locations peak at about 1 GB.

A nation's locations are drawn, with replacement, from the populations of the 50 states, DC and
Puerto Rico (`axial_sim.populations()`). Pass `pops=` (a list or array of numbers, or a pandas
Series) to draw from other populations.

### What each season was drawn from

`s.params` holds one value per nation:

| name | meaning |
|---|---|
| `reff` | strain A's effective reproduction number at peak seasonal forcing |
| `s0` | strain A's susceptible fraction on Aug 1 |
| `forcing_amp`, `forcing_peak_day` | amplitude of seasonal forcing and the day it peaks (days since Aug 1; 128 ≈ Dec 7) |
| `coupling` | weight on national rather than local prevalence in the force of infection |
| `import_per_100k_day` | background seeding rate |
| `summer_i0` | fraction infected on Aug 1, averaged over locations (0: not circulating) |
| `has_b`, `reff_b`, `s0_b`, `b_start_day` | whether there is a strain B wave, its Reff and susceptible fraction, and the day its seeding starts |
| `ihr`, `ihr_b_factor` | admissions per infection (strain A), and B's as a fraction of A's |
| `nb_size` | negative-binomial size of the weekly counts (smaller: noisier) |
| `background_per_100k` | weekly off-season admissions per 100k (v1 and later) |
| `renewal` | True if the nation came from the renewal family (v3b, v3d); the SEIR draws above were then not used |

Each location also has its own multipliers on R0, s0, the forcing peak, seeding and the IHR.
Those, and the epidemic itself, are in the latent state.

### Latent state

`generate(..., latent=True)` also returns the hidden state in `s.latent`. Recording it draws no
random numbers, so the counts are identical either way. Its arrays take about 20 KB per
location (about 100 MB for 100 nations of 52 locations), so keep those calls small.

| key | shape | meaning |
|---|---|---|
| `infections`, `infections_b` | (364, n, L) | daily new infections, strains A and B |
| `S`, `I`, `S_b`, `I_b` | (364, n, L) | susceptible and infectious counts at the end of each day |
| `expected` | (52, n, L) | expected weekly admissions, before count noise |
| `multiplier` | (364, n, L) | the transmission multiplier M(t), or None for priors without drift or holidays |
| `r0`, `s0`, `forcing_peak_day`, `import_per_day`, `ihr`, `r0_b`, `s0_b`, `ihr_b` | (n, L) | location-level draws |

For renewal-family nations, `infections` are the renewal model's, but `S`, `I` and the
location-level draws belong to the SEIR run they replaced.

## Priors

All the randomness comes from the *prior*: the ranges each season's parameters are drawn from.

| prior | what it adds |
|---|---|
| `base` | the core two-strain SEIR |
| `v1` | off-season background admissions; less overdispersed counts |
| `v2` | transmission drift, school winter break, holiday care-seeking |
| `v3a` | strain A already circulating on Aug 1 in half the nations; wider drift (default) |
| `v3b` | v2 with half the nations from a renewal-equation model |
| `v3c` | v3a with the forcing peak spread wider and summer circulation in 80% of nations |
| `v3s` | v3a with more location-to-location variation in R0 |
| `v3d` | v3a with 20% of nations from a renewal model with slower declines |
| `v5` | v3a plus the ED% stream. Its admissions are identical to v3a's |
| `v5c` | v5 with part of ED activity on its own timing |
| `v5d` | v5 with ED fully decouplable, plus step changes and drift in the ED-to-admissions ratio |

**Which to use.** v3a (admissions only) and v5 (with ED%) are what axial's current models were
pretrained on, and the safe choices. v3c, v3s and v3d each match one summary of real seasons more
closely than v3a: early takeoff, synchrony across locations, and the decline after the peak. v5d
makes ED a less reliable guide to admissions. axial pretrained on each of these four, and none
changed its forecast accuracy measurably, so it kept v3a and v5. They are here in case your model
is more sensitive to those features.

[`priors.py`](src/axial_sim/priors.py) lists exactly what each prior changes, with the calibration
numbers. Every field is documented on `Prior` in [`seir.py`](src/axial_sim/seir.py). For anything
the switches below don't cover, change fields of a prior with `dataclasses.replace`, e.g.
`replace(PRIORS["v3a"], reff=(1.1, 1.3))`, and pass that as `prior`.

### Switching components off

Any prior's components can be switched off by name:

```python
s = generate(1000, 52, seed=0, prior="v3a", without=["strain_b", "holidays"])
```

| component | off means |
|---|---|
| `strain_b` | no second (B) wave |
| `seasonality` | no seasonal forcing; timing comes from seeding alone |
| `drift` | no random drift in transmission |
| `holidays` | no winter-break dip in transmission or holiday care-seeking |
| `summer` | nothing circulating on Aug 1 |
| `renewal` | no renewal-family nations (v3b, v3d) |
| `background` | no off-season background admissions |
| `ed_decoupling` | ED follows admissions' timing (v5c, v5d) |
| `ed_ratio_changes` | a stable ED-to-admissions ratio (v5d) |

Switching off a component that's already off does nothing. The CLI takes the same names
(`--without strain_b holidays`) and records them in the manifest.

The other components keep their distributions, but the seasons themselves are re-drawn from the
point where the change takes effect. With strain B off, for example, each season's Reff, s0 and
forcing are the same as with it on, but its IHR and count noise are new draws. That's because the
simulator draws everything from one random stream, and how much randomness an epidemic consumes
depends on its course. So compare the two settings across many seasons, not season by season.
axial's own seeds depend on this stream, so changing it would break the match with axial.

## Many seasons at once

```bash
axial-sim generate --out runs/v5 --nations 1000000 --prior v5 --workers 8
```

This writes one `.npz` file per chunk of 1,000 nations (`--chunk`) and a `manifest.json` with the
package and numpy versions, every prior setting and the seed range. Without `--prior` it uses v3a
(admissions only). `axial-sim generate --help` lists every option.

- **Seeds.** Chunk *i* uses seed `--seed-start` + *i*, so `generate(1000, 52, seed, prior)`
  regenerates any chunk. For independent datasets, use non-overlapping seed ranges.
- **Resuming.** Rerunning the same command skips chunks already on disk. A different run in the
  same folder is refused.
- **Contents.** `admissions` (int32), `populations` (int32), `ed` (float32, priors with ED only),
  `seed`, and `params/<name>` for each draw in the table above. Load with `np.load(path)`.

Measured on an 8-core Apple M3 (4 performance and 4 efficiency cores), 52 locations per nation:

| | speed | 1M seasons |
|---|---|---|
| 1 core | ~5.5 ms per season | ~90 min |
| 8 workers | ~600 seasons/s | ~27 min |
| disk | ~21 MB per 1,000 | ~21 GB (~13 GB with `--compress`) |

Time scales with the number of locations: 10 locations is about 5× faster. The ED stream costs
almost nothing; the renewal family adds about 15%.

## The model

Each season is one nation of *L* locations, run daily for 364 days from August 1.

- **Transmission.** A stochastic two-strain S → E → I → R model with a 2-day latent period, a 3-day
  infectious period and binomial transitions. Strain B is a second, later wave that occurs with
  probability 0.5 and has its own immunity.
  - force of infection: β(t) · [(1−c) I_loc/N_loc + c I_nation/N_nation] + importation
  - β(t) = R₀ γ (1 + A cos(2π(t − t_peak)/365)) · M(t)
  - R₀ is solved from the reproduction number at peak forcing, R* = R₀ s₀ (1 + A), rather than
    drawn directly. Drawing R₀ and s₀ independently gives seasons that fizzle or explode.
- **Variation over time (v2 on).** M(t) combines a slow random drift in transmission
  (Ornstein–Uhlenbeck, at nation and location level) and a dip during the school winter break,
  with jittered dates.
- **Summer circulation (v3a on).** In some nations strain A is already circulating at a low level
  on August 1, which gives slow early builds.
- **Renewal family (v3b, v3d).** Some nations come instead from a renewal-equation model with a
  3.6-day mean generation interval and its own forcing and drift.
- **Admissions.** Weekly admissions are negative binomial. The mean is admissions per infection ×
  the previous week's infections (B scaled down), raised during the holidays for extra
  care-seeking, plus a small constant level of off-season admissions.
- **ED% (v5 on).** ED visits follow infections like admissions but lead them by 0–7 days. They
  are a share of all ED visits through a scale that drifts over the season, plus a floor and noise.

The prior ranges were matched to season-shape summaries (peak size, timing, growth, width) from
FluSurv-NET 2010/11–2022/23 and NHSN 2022/23–2023/24 only.

## Forecasting examples (optional)

`axial_sim.augment` cuts seasons into forecasting examples: the inputs are the weeks up to a cut
week t0 as a forecaster would have seen them, and the targets are the true values of the next 4
weeks. It is how axial makes its training data, without axial's network-specific encoding. Ignore
it if your model needs a different setup.

```python
from axial_sim import augment

for batch in augment.training_batches(seed=1_000_000, prior="v3a"):
    batch["inputs"]     # (32, t0 + 1, L + 1) admissions through week t0, NaN = missing
    batch["targets"]    # (32, 4, L + 1) true admissions for the next 4 weeks
    batch["pops"]       # (32, L + 1); location 0 is always the nation's total
```

Each batch is a chunk of seasons of one nation size (10, 20, 35 or 52 locations), cut at a random
week t0 in 6–44. With an ED prior, `ed_inputs` and `ed_targets` come too.

By default the inputs are exactly the simulated values. `reporting=` adds artifacts of real
reporting, each with its own switch (`augment.Reporting`; 0 is off):

| field | what it does | `AXIAL` |
|---|---|---|
| `revision_bias`, `revision_sd` | the newest two weeks are first reports: off by a per-nation bias and per-location noise (log scale), the week before by half as much | 0.10, 0.10 |
| `missing` | values missing at random (never the newest week) | 1% |
| `dropout` | a location's newest week is a partial report, `dropout_range` (5–30%) of the true count | 2% |
| `trailing_gap` | a location is missing its newest 1–`trailing_gap_max` (3) weeks | 15% |
| `late_release` | a nation is missing its newest week everywhere | 5% |
| `ed_unavailable` | a nation has no ED data | 15% |
| `ed_lag` | a nation's newest ED week isn't public yet | 40% |
| `ed_stale` | a nation's ED feed stopped 2–6 weeks ago | 5% |
| `ed_location_missing` | a location has no ED data | 3% |
| `ed_missing` | ED values missing at random | 1% |
| `ed_first_reports_low` | the newest two available ED values run low | on |

```python
from dataclasses import replace

revisions_only = augment.Reporting(revision_bias=0.1, revision_sd=0.1)
axial_but_no_gaps = replace(augment.AXIAL, trailing_gap=0.0, late_release=0.0)
for batch in augment.training_batches(seed=1_000_000, reporting=revisions_only): ...
```

Unlike the simulator components, these switches are fully independent: turning one on or off
leaves the others' draws, the cut weeks and the targets unchanged, so the same seed gives the
same examples apart from that artifact.

Presets: `CLEAN` (the default), `AXIAL` (what axial's current model trains with, used with v3a
and v5) and `AXIAL_NO_GAPS` (its earlier models: AXIAL without dropouts, trailing gaps and late
releases). With either axial preset, `training_batches` gives exactly axial's examples for that
seed and prior. `augment.cut()` applies a Reporting to seasons you already have.

## Read before using

- **Simulated seasons are not forecasts.** The prior is deliberately broader than history: the
  90th percentile of simulated peak sizes is 1.5–2.5× the real one, and timing varies more. That
  suits pretraining, but these seasons aren't a sample of what real seasons are likely to be.
- **Early growth accelerates too readily.** After five weeks of steady early growth, the next four
  weeks grow on average 1.82× as fast as those five in v3a/v5, against 1.61× (SE 0.30) in real
  ILI+ and NHSN seasons. A model trained only on simulations expects upturns that don't come.
  This showed up in early 2026/27, when axial's forecasts were biased upward. v3c matches the real
  ratio (1.58), but pretraining on it didn't change axial's forecasts.
- **Declines are too steep.** In early March, v3a seasons are at a median 0.15 of their peak,
  against 0.28 in FluSurv-NET. v3d's renewal nations decline more slowly. The long tail after the
  peak (March–May) is where real seasons most often fall outside what v3a simulates.
- **ED% is less realistic than admissions.** A classifier tells simulated from real seasons apart
  more easily with ED% than with admissions alone, mostly by the ED level.
- **Not modeled:**
  - age structure
  - vaccination
  - real geography (locations mix only through a national term)
  - testing or reporting practice beyond count noise
- **Reporting artifacts are a priori.** The rates in `AXIAL` were set by judgment, not fitted to
  real reporting data.
- **Weeks are season weeks,** not calendar dates. `to_frame()` uses integer weeks.

## Reproducibility

The same seed, prior and numpy version give identical seasons on any machine (checked on Apple
ARM, and on x86 under emulation). Different numpy versions can give different seasons: numpy
2.2–2.4 agree with each other but differ from 2.5.0 and 2.5.4, which agree. The parameter draws
are the same; the epidemics diverge after a few weeks through tiny floating-point differences.
Either is an equally valid sample, but to match axial's corpora or a colleague's exactly, use the
same numpy. axial uses numpy 2.5.4, and the CLI records the version in `manifest.json`.

## Provenance and tests

The code is copied from axial (`src/axial/sim/seir.py` and `src/axial/tfm/simdata.py`) and matches
axial at commit 1135ec1 (2026-11-29). Differences from axial:

- not copied: axial's geography-mixing experiment, its network encoding, and training options it
  tried but didn't adopt
- added: the nation-level draws as `params`, and the latent state in a documented form
- the renewal family's generation-interval weights are stored as constants instead of computed
  with scipy

`tests/test_sim.py` runs anywhere. `tests/test_matches_axial.py` checks that every prior, the latent
state and the training examples are identical to axial's; it runs only where axial is importable
and is skipped otherwise.

The package is built with uv. `uv.lock` pins the development environment (numpy 2.5 on Python
3.11 and later); it doesn't constrain anyone who installs the package.

```bash
uv sync && uv run pytest        # dev environment with pytest and pandas, then the tests

# also check against axial (a checkout at ~/Github/axial):
PYTHONPATH=~/Github/axial/src uv run --with-requirements ~/Github/axial/src/axial/requirements.lock pytest
```

[CHANGELOG.md](CHANGELOG.md) lists what changed between versions.

## License and citation

MIT; see [LICENSE](LICENSE). `src/axial_sim/data/populations.csv` comes from the
[FluSight forecast hub](https://github.com/cdcepi/FluSight-forecast-hub) (MIT, notice in
`populations.LICENSE` next to it).

If you use axial-sim in published work, please cite it. [CITATION.cff](CITATION.cff) has the
details, and GitHub's "Cite this repository" button gives them as APA or BibTeX.
