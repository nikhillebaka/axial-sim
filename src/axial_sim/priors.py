"""Named simulator versions: each is a Prior, the ranges every season's parameters are drawn from.

Copied from axial (src/axial/tfm/simdata.py at e0ea865), where the history and the evidence
for each version are in EXPERIMENTS.md.

  base  round 3's prior (seir.PRIOR)
  v1    plus off-season background admissions and less overdispersed count noise
  v2    plus transmission drift, school winter break and holiday care-seeking (FluSurv-NET-calibrated)
  v3a   v2 plus summer circulation in half of the nations and wider drift
  v3b   v2 with half of the nations from a renewal-equation family (needs scipy)
  v5    v3a plus an NSSP-like ED% stream; what axial's final models were trained on
  v5c   v5 with ED partly on its own timing
"""
from dataclasses import replace

from axial_sim.seir import PRIOR, Prior

PRIOR_TFM = replace(PRIOR, background_per_100k=(0.05, 0.4), nb_size=(40.0, 200.0))
PRIOR_TFM2 = replace(PRIOR_TFM, drift_sd_max=0.2, drift_days=(60.0, 180.0), holiday_beta=(0.7, 1.0),
                     holiday_care=(1.3, 1.7), holiday_care_days=(143, 163))
PRIOR_TFM3A = replace(PRIOR_TFM2, summer_frac=0.5, drift_sd_max=0.35)
PRIOR_TFM3B = replace(PRIOR_TFM2, renewal_frac=0.5)
PRIOR_TFM5 = replace(PRIOR_TFM3A, ed=True)
PRIOR_TFM5C = replace(PRIOR_TFM5, ed_decouple=(0.0, 0.6))
PRIORS = {"base": PRIOR, "v1": PRIOR_TFM, "v2": PRIOR_TFM2, "v3a": PRIOR_TFM3A, "v3b": PRIOR_TFM3B,
          "v5": PRIOR_TFM5, "v5c": PRIOR_TFM5C}


def get(prior: str | Prior) -> Prior:
    """A Prior by name, or the Prior itself."""
    if isinstance(prior, Prior):
        return prior
    if prior not in PRIORS:
        raise ValueError(f"unknown prior {prior!r}; choose from {sorted(PRIORS)}")
    return PRIORS[prior]
