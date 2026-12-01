"""axial-sim generate: many seasons in parallel, written as one .npz file per chunk.

Chunk i is simulated from seed seed_start + i, so any chunk can be regenerated on its own, and a
run can be stopped and resumed (chunks already on disk are skipped). Each file holds:

  admissions   (52, chunk, L) int32     ed  (52, chunk, L) float32, only for priors with ED
  populations  (chunk, L) int32         seed, and params/<name> (chunk,) for each nation-level draw
manifest.json records the package version, numpy version, prior (every field, after --without) and the
seed range.
"""
import argparse
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from axial_sim import __version__, priors
from axial_sim.api import generate


def _chunk(job):
    out, seed, n, L, prior, compress = job      # prior: a Prior, with any components already off
    path = Path(out) / f"chunk_{seed:09d}.npz"
    if path.exists():
        return 0
    s = generate(n, L, seed, prior)
    assert s.admissions.max() < 2 ** 31
    arrays = {"admissions": s.admissions.astype(np.int32), "populations": s.populations.astype(np.int32),
              "seed": np.int64(seed), **{f"params/{k}": v for k, v in s.params.items()}}
    if s.ed is not None:
        arrays["ed"] = s.ed.astype(np.float32)
    tmp = path.with_name(path.stem + ".tmp.npz")                  # rename at the end: no half-written chunks
    (np.savez_compressed if compress else np.savez)(tmp, **arrays)
    tmp.rename(path)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(prog="axial-sim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="simulate seasons to .npz chunks")
    g.add_argument("--out", required=True, help="output directory")
    g.add_argument("--nations", type=int, required=True, help="total seasons (rounded up to whole chunks)")
    g.add_argument("--locations", type=int, default=52, help="locations per nation (default 52)")
    g.add_argument("--prior", default="v3a", choices=list(priors.PRIORS),
                   help="default v3a (admissions only); v5, v5c or v5d add ED%%")
    g.add_argument("--without", nargs="+", default=[], choices=list(priors.COMPONENTS), metavar="COMPONENT",
                   help="components to switch off: " + ", ".join(priors.COMPONENTS))
    g.add_argument("--chunk", type=int, default=1000, help="nations per file (default 1000)")
    g.add_argument("--seed-start", type=int, default=0, help="chunk i uses seed seed_start + i")
    g.add_argument("--workers", type=int, default=os.cpu_count())
    g.add_argument("--compress", action="store_true", help="smaller files, slower to write and read")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_chunks = -(-a.nations // a.chunk)
    seeds = range(a.seed_start, a.seed_start + n_chunks)
    prior = priors.without(a.prior, *a.without)
    manifest = {"axial_sim_version": __version__, "numpy_version": np.__version__, "prior_name": a.prior,
                "without": a.without, "prior": dataclasses.asdict(prior), "locations": a.locations, "chunk": a.chunk,
                "seeds": [seeds.start, seeds.stop - 1], "nations": n_chunks * a.chunk}
    mpath = out / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        same = {k: old[k] for k in ("prior", "locations", "chunk", "seeds")} == \
               {k: json.loads(json.dumps(manifest[k])) for k in ("prior", "locations", "chunk", "seeds")}
        if not same:
            sys.exit(f"{out} holds a different run (manifest.json); use another --out")
    mpath.write_text(json.dumps(manifest, indent=1))

    jobs = [(str(out), s, a.chunk, a.locations, prior, a.compress) for s in seeds]
    t, done = time.perf_counter(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, n in enumerate(ex.map(_chunk, jobs), 1):
            done += n
            if k % max(1, n_chunks // 20) == 0 or k == n_chunks:
                dt = time.perf_counter() - t
                print(f"{k}/{n_chunks} chunks, {done / max(dt, 1e-9):.0f} new nations/s, {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
