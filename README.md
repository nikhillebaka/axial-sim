# axial-sim

This is the simulator behind axial's flu forecasting models, packaged on its own. It generates
synthetic US flu seasons: weekly hospital admissions, and optionally an ED-visit percentage
stream, for "nations" made of several locations. The only real data it uses is census population.

Use it for anything that needs many plausible seasons: pretraining, testing an inference method
against known parameters, or checking how a model behaves on seasons bigger or stranger than
history. It depends only on numpy and pandas.

```bash
pip install /path/to/axial-sim             # or: pip install git+<repository url>
```

## Quick start

```python
from axial_sim import generate

s = generate(n_nations=1000, n_locations=52, seed=0, prior="v5")
s.admissions        # (52, 1000, 52) weekly admissions; week 0 is the first week of August
s.populations       # (1000, 52) the population of each simulated location
s.ed                # (52, 1000, 52) % of ED visits for flu (None for priors without ED)
s.params["reff"]    # (1000,) the draws behind each season: reff, s0, ihr, has_b, forcing_peak_day, ...
df = s.to_frame()   # long format, with each nation's sum as location "NAT"
```

The same seed and prior always give the same seasons. To simulate more, use more seeds rather
than one very large call: memory grows with `n_nations × n_locations`.

## Many seasons at once

```bash
axial-sim generate --out runs/v5 --nations 1000000 --prior v5 --locations 52 --workers 8
```

- **Output.** One `.npz` file per chunk of 1,000 nations (`--chunk`), plus `manifest.json`, which records:
  - the package and numpy versions
  - every prior setting
  - the seed range
- **Seeds.** Chunk *i* uses seed `seed_start + i`, so any chunk can be regenerated with `generate(1000, 52, seed)`.
- **Resuming.** An interrupted run resumes where it stopped.
- **Separate datasets.** For independent sets, give non-overlapping `--seed-start` values.

Each file holds:

- `admissions` (int32)
- `populations`
- `ed` (float32)
- `seed`
- `params/<name>`

Load one with `np.load(path)`.

Measured on an 8-core Apple M-series Mac with 52 locations per nation:

| | Speed | 1M seasons |
|---|---|---|
| 1 core | ~4.3 ms per season | ~72 min |
| 8 workers | ~900 seasons/s | ~18–20 min |
| Disk (admissions + ED) | ~21 MB per 1,000 | ~21 GB (~14 GB with `--compress`) |

Smaller nations are faster: 10 locations runs about 5× faster. The ED stream costs almost nothing.

## The model in brief

Each season is one nation of *L* locations. Location populations are drawn from the 52 US
jurisdictions, so small locations get realistic count noise. The model runs daily from August 1
for 364 days.

- **Transmission.** It's a stochastic two-strain S → E → I → R model, with a 2-day latent period,
  a 3-day infectious period and binomial transitions. Strain B is a second, later wave that occurs
  with probability 0.5 and has its own immunity.
  - Force of infection: β(t) · [(1−c) I_loc/N_loc + c I_nation/N_nation] + importation
  - β(t) = R₀ γ (1 + A cos(2π(t − t_peak)/365)) · M(t)
  - R₀ is solved from the growth rate at peak forcing, R* = R₀ s₀ (1 + A). This avoids seasons that fizzle out or explode unrealistically.
- **Variation over time.** M(t) combines two things:
  - a slow random drift in transmission (Ornstein–Uhlenbeck, at nation and location level)
  - a dip during the school winter break, with jittered dates
- **Admissions.** Weekly admissions follow a negative binomial with:
  - mean = admissions per infection × last week's infections (B scaled down), raised during holiday weeks for extra care-seeking
  - a small constant level of sporadic off-season admissions
- **ED% (v5).** Its scale drifts over the season and includes a floor, noise, and a lead of 0–7 days over admissions.

All the randomness comes from the *prior*: the ranges each season's parameters are drawn from.
The full list, with comments, is `Prior` in `src/axial_sim/seir.py`.

| Prior | Adds |
|---|---|
| `base` | the core two-strain SEIR |
| `v1` | off-season background admissions, less overdispersed counts |
| `v2` | transmission drift, school winter break, holiday care-seeking |
| `v3a` | strain A already circulating on Aug 1 in half of the nations, wider drift |
| `v3b` | v2 with half of the nations from a renewal-equation model (`pip install axial-sim[renewal]`) |
| `v5` | v3a plus the ED% stream: what axial's NSSP members were trained on (default). axial's base members were pretrained on v3a; admissions are identical in v3a and v5 |
| `v5c` | v5 with ED partly on its own timing |

The prior ranges were matched to season-shape summaries (peak size, timing, growth, width) from
FluSurv-NET 2010/11–2022/23 and NHSN 2022/23–2023/24 only.

## Training examples (optional)

`axial_sim.augment` reproduces how axial turned seasons into training examples, without axial's
network-specific encoding:

- each example is cut at a random week t0 in 6–44, with the next 4 weeks as targets
- reporting noise on the two newest weeks
- 1% missing values
- realistic gaps in ED availability

`augment.training_batches(seed)` yields exactly the examples axial trained on for that seed. Ignore
this module if your model needs a different setup.

## Read before using

- **Simulated seasons are not forecasts.** The prior is deliberately broader than history. The
  90th percentile of simulated peak sizes was set to 1.5–2.5× the real one, and timing varies more.
  That breadth suits pretraining, but these seasons aren't a sample of what real seasons are likely
  to be.
- **Known mismatch.** After five weeks of steady early-season growth, simulated seasons speed up too
  often: in 65% of such cases under v3a/v5, against 44% in real data (growth over the next 4 weeks
  is 1.83× the past growth, against 1.27×). A model trained only on simulations will expect upturns
  that don't come. This showed up in early 2026/27, when axial's forecasts were biased upward.
- **Not modeled:**
  - age structure
  - vaccination
  - real geography (locations mix only through a national term)
  - testing or reporting practice beyond count noise
- **Weeks are season weeks.** They aren't calendar dates; `to_frame()` uses integer weeks.
- **Exact reproducibility needs the same numpy.** numpy doesn't guarantee its random-number
  algorithms are identical across versions. The manifest records the version; this package was
  tested with numpy 2.5.4.

## Provenance and tests

This is copied from axial (`src/axial/sim/seir.py` and `src/axial/tfm/simdata.py` at commit e0ea865).
Two things changed:

- the experimental geography-mixing mode was removed
- the nation-level draws are now returned as `params`

`tests/test_matches_axial.py` checks that every prior gives identical seasons, and identical
training examples, to axial. It runs only where axial is importable. `tests/test_sim.py` runs
anywhere:

```bash
pip install -e ".[test]" && pytest
```

License and citation: to be decided by the authors.
