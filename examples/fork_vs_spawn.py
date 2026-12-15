#!/usr/bin/env python3
"""Omnissiah and multiprocessing: which start methods are safe? Each scenario runs in a fresh interpreter; the child
process reads 64 tiles and must finish within 30 s, otherwise it is reported as HANG.

    python examples/fork_vs_spawn.py slide.svs        # any slide Omnissiah opens (e.g. CMU-1.svs, OpenSlide test data, CC0)

Omnissiah decodes on a process-wide rayon thread pool, started by the first parallel decode. fork() copies only the
calling thread: a child forked after that point inherits a pool whose worker threads do not exist, and its first
parallel decode waits forever. Opening a slide does not start the pool.
"""
import multiprocessing as mp
import subprocess
import sys
import time

import numpy as np

SCENARIOS = {  # name: (start method, parent decodes before starting the child, child reuses the parent's reader)
    "fork, parent has NOT decoded, child opens its own reader": ("fork", False, False),
    "fork, parent has NOT decoded, child reuses the parent's reader": ("fork", False, True),
    "fork, parent HAS decoded, child opens its own reader": ("fork", True, False),
    "fork, parent HAS decoded, child reuses the parent's reader": ("fork", True, True),
    "forkserver, parent HAS decoded, child opens its own reader": ("forkserver", True, False),
    "spawn, parent HAS decoded, child opens its own reader": ("spawn", True, False),
}
READER = None


def ouvrir(path):
    import omnissiah as om
    return om.MrxsReader(path) if path.endswith(".mrxs") else om.WsiReader(path)


def lire(r):
    coords = np.array([[x, y] for x in range(8) for y in range(8)], dtype=np.int64)
    r.read_tiles_batch(coords, level=0)
    r.read_region((0, 0), 0, (1024, 1024))


def enfant(path, reuse):
    lire(READER if reuse else ouvrir(path))


def scenario(name, path):
    global READER
    method, parent_decodes, reuse = SCENARIOS[name]
    READER = ouvrir(path)
    if parent_decodes:
        lire(READER)
    p = mp.get_context(method).Process(target=enfant, args=(path, reuse))
    t = time.time(); p.start(); p.join(30)
    if p.is_alive():
        p.kill(); p.join()
        return "HANG"
    return f"ok ({time.time() - t:.1f} s)" if p.exitcode == 0 else f"error (exit {p.exitcode})"


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        print(scenario(sys.argv[2], sys.argv[3]))
        sys.exit()
    for name in SCENARIOS:
        r = subprocess.run([sys.executable, __file__, "--one", name, sys.argv[1]], capture_output=True, text=True, timeout=120)
        print(f"{name:66s} {r.stdout.strip() or r.stderr.strip().splitlines()[-1]}", flush=True)
