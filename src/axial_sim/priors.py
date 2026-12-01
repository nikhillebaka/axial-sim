"""Named priors: the ranges each season's parameters are drawn from.

Each prior is the one before it with a few fields changed, so the differences are listed
here in full. Every field is documented on seir.Prior.

  base  the core two-strain SEIR
  v1    + off-season background admissions, less overdispersed count noise
  v2    + transmission drift, school winter break, holiday care-seeking
  v3a   v2 + strain A already circulating on Aug 1 in half the nations, wider drift
  v3b   v2 with half the nations from a renewal-equation family
  v3c   v3a with the forcing peak spread wider and summer circulation in 80% of nations
  v3s   v3a with more location heterogeneity in R0 (location synchrony matched to FluSurv-NET)
  v3d   v3a with 20% of nations from a renewal family with slower declines
  v5    v3a + an NSSP-like ED% stream; admissions identical to v3a's
  v5c   v5 with part of ED activity on its own timing
  v5d   v5 with ED fully decouplable, plus step changes and drift in the ED/admissions ratio

axial's current forecasting model (r2) was pretrained on v3a (members without ED inputs) and v5
(members with ED inputs). v3c, v3s, v3d and v5d were each calibrated against one summary of real
seasons and tested in axial; none changed forecast accuracy measurably, so none was adopted.
"""
from dataclasses import replace

from axial_sim.seir import Prior

BASE = Prior()
V1 = replace(BASE, background_per_100k=(0.05, 0.4), nb_size=(40.0, 200.0))
V2 = replace(V1, drift_sd_max=0.2, drift_days=(60.0, 180.0), holiday_beta=(0.7, 1.0),
             holiday_care=(1.3, 1.7), holiday_care_days=(143, 163))
V3A = replace(V2, summer_frac=0.5, drift_sd_max=0.35)
V3B = replace(V2, renewal_frac=0.5)
# Early takeoff: next-4-week growth over past growth after 5 steady early weeks, mean ratio
# 1.58 against 1.61 (SE 0.30) in real ILI+ and NHSN seasons (v3a: 1.82).
V3C = replace(V3A, forcing_peak_day=(128.0, 60.0), summer_frac=0.8)
# Synchrony: SD of the peak week across a nation's locations, median 2.23 weeks against 2.20 in
# FluSurv-NET (v3a: 2.02).
V3S = replace(V3A, loc_r0_sd=0.14)
# Declines: early-March level over the peak, median 0.27 for the renewal nations against 0.28 in
# FluSurv-NET (v3a: 0.145, v3b's renewal family: 0.20).
V3D = replace(V3A, renewal_frac=0.2, rn_reff=(1.0, 1.4), rn_amp=(0.0, 0.15))
V5 = replace(V3A, ed=True)
V5C = replace(V5, ed_decouple=(0.0, 0.6))
V5D = replace(V5, ed_decouple=(0.0, 1.0), ed_step_p=0.5, ed_step_sd=0.3, ed_wander_sd=(0.0, 0.25))

PRIORS = {"base": BASE, "v1": V1, "v2": V2, "v3a": V3A, "v3b": V3B, "v3c": V3C, "v3s": V3S, "v3d": V3D,
          "v5": V5, "v5c": V5C, "v5d": V5D}


# Each switch is a set of Prior fields that turns one component of the simulator off.
COMPONENTS = {
    "strain_b": dict(p_strain_b=0.0),                                   # no second (B) wave
    "seasonality": dict(forcing_amp=(0.0, 0.0), rn_amp=(0.0, 0.0)),     # no seasonal forcing: timing from seeding alone
    "drift": dict(drift_sd_max=0.0, rn_drift_sd=(0.0, 0.0)),            # no random drift in transmission
    "holidays": dict(holiday_beta=(1.0, 1.0), holiday_care=(1.0, 1.0)),  # no winter-break dip or holiday care-seeking
    "summer": dict(summer_frac=0.0),                                    # no circulation on Aug 1
    "renewal": dict(renewal_frac=0.0),                                  # no renewal-family nations
    "background": dict(background_per_100k=(0.0, 0.0)),                 # no off-season background admissions
    "ed_decoupling": dict(ed_decouple=(0.0, 0.0)),                      # ED follows admissions' timing
    "ed_ratio_changes": dict(ed_step_p=0.0, ed_wander_sd=(0.0, 0.0)),   # stable ED/admissions ratio
}


def without(prior: str | Prior, *components: str) -> Prior:
    """prior with the named components (COMPONENTS) turned off. Turning off one that is already off
    does nothing. The rest keep their distributions, but the seasons are re-drawn from the point the
    change takes effect: see the README, "Switching components off"."""
    p = get(prior)
    for c in components:
        if c not in COMPONENTS:
            raise ValueError(f"unknown component {c!r}; choose from {list(COMPONENTS)}")
        p = replace(p, **COMPONENTS[c])
    return p


def get(prior: str | Prior) -> Prior:
    """A Prior by name, or the Prior itself."""
    if isinstance(prior, Prior):
        return prior
    if prior not in PRIORS:
        raise ValueError(f"unknown prior {prior!r}; choose from {list(PRIORS)}")
    return PRIORS[prior]
