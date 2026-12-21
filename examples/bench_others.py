#!/usr/bin/env python3
"""Same protocol as bench_protocol.py, extended to tiffslide, wsidicom and cuCIM, each on the formats it reads.

    python examples/bench_others.py run DIR OUT [--n 400] [--repeats 3] [--threads 1 2 4 8 16 32] [--only NAME]
    python examples/bench_others.py summary OUT

Run it in a separate environment (the pinned one of bench_protocol.py stays untouched): the same Omnissiah wheel,
the same openslide-python / openslide-bin / numpy pins (examples/bench_requirements.txt as constraints), plus
tiffslide, wsidicom and cucim-cu12. A reader that is not installed is skipped and recorded in support.csv.

Protocol, as in bench_protocol.py: the same N random 512 x 512 windows at level 0 (seed 0, inside OpenSlide's scanned
bounds, bench_protocol.windows), thread pools of 1-32, warm cache (one untimed pass, then R timed repeats on the same
handle) and cold cache (close, posix_fadvise eviction, mincore residency, timed reopening, read before each repeat),
median of R repeats. Omnissiah and OpenSlide are measured again on the same windows so that the CSV stands alone.
The order of the readers rotates by one at each repeat (with two readers, this is bench_protocol's alternation).
Each reader returns its natural output: OpenSlide a PIL image (as in bench_protocol), Omnissiah, tiffslide and
wsidicom a numpy array (as_array=True), cuCIM a CuImage (host memory).

Readers tried per slide (an open or first-read failure is recorded as "not supported" in support.csv):
  tiffslide  SVS, NDPI, TIFF        wsidicom  DICOM folders        cuCIM  SVS, NDPI, TIFF
Pixel parity: every reader against OpenSlide on the first --parity windows (default 50), wherever OpenSlide is
opaque, plus a check that a pool of 8 threads on one handle returns the same pixels as one thread.

OUT/results.csv      columns of bench_protocol's results.csv
OUT/parity.csv       slide, format, library, windows, opaque_windows, identical_windows, max_abs_diff,
                     identical_pixel_share, threads_consistent
OUT/support.csv      slide, format, library, supported, error
OUT/environment.json bench_protocol's record plus the versions of the extra readers and their dependencies
"""
import argparse
import csv
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_protocol as bp  # noqa: E402  (slides, windows, eviction, residency, timing, environment)

S = bp.SIZE
EXTRA = {"tiffslide": {".svs", ".ndpi", ".tif", ".tiff"}, "wsidicom": {"dicom"}, "cucim": {".svs", ".ndpi", ".tif", ".tiff"}}
PACKAGES = ("tiffslide", "tifffile", "imagecodecs", "zarr", "fsspec", "wsidicom", "pydicom", "cucim-cu12", "cupy-cuda12x",
            "pillow")


def kind(path):
    return "dicom" if Path(path).is_dir() else Path(path).suffix.lower()


def open_lib(path, lib):
    p = str(path)
    if lib in ("omnissiah", "openslide"):
        return bp.open_one(path, lib)
    if lib == "tiffslide":
        import tiffslide
        h = tiffslide.TiffSlide(p)
        h.properties        # lazy TIFF parsing, not thread-safe on a fresh handle: done here, inside the opening time
        return h
    if lib == "wsidicom":
        import wsidicom
        return wsidicom.WsiDicom.open(p)
    if lib == "cucim":
        from cucim import CuImage
        return CuImage(p)
    raise ValueError(lib)


def close(h):
    try:
        h.close()
    except Exception:
        pass


def reader(h, lib):
    if lib in ("tiffslide", "wsidicom"):
        return lambda w: h.read_region(w, 0, (S, S), as_array=True)
    if lib == "cucim":
        return lambda w: h.read_region(location=w, size=(S, S), level=0)
    return bp.reader(h)


def rgb(x):
    return np.asarray(x)[..., :3]


def caches():
    """In-process decoded-tile caches, left at their defaults (they decide what "warm" means beyond the page cache)."""
    c = {"omnissiah": "none", "openslide": "default per-slide tile cache (32 MiB in OpenSlide 4)", "tiffslide": "none"}
    try:
        from wsidicom.config import Settings
        c["wsidicom"] = f"decoded frame cache {Settings().decoded_frame_cache_size} bytes"
    except Exception as e:
        c["wsidicom"] = repr(e)
    try:
        from cucim import CuImage
        c["cucim"] = CuImage.cache().config
    except Exception as e:
        c["cucim"] = repr(e)
    return c


def parity(fn, refs, ws):
    """Against OpenSlide's windows (RGBA), opaque pixels only; and 8 threads vs 1 thread on the same handle."""
    one = [rgb(fn(w)) for w in ws]
    with ThreadPoolExecutor(8) as ex:
        many = [rgb(a) for a in ex.map(fn, ws)]
    opaque = same = px = same_px = maxd = 0
    for a, b in zip(one, refs):
        m = b[..., 3] == 255
        if not m.any():
            continue
        opaque += 1
        if a.shape[:2] != b.shape[:2]:                     # compared, not identical
            continue
        d = np.abs(a.astype(np.int16) - b[..., :3].astype(np.int16)).max(-1)[m]
        px += d.size; s = int((d == 0).sum()); same_px += s
        same += s == d.size; maxd = max(maxd, int(d.max()))
    return [len(ws), opaque, same, maxd, f"{same_px / px:.8f}" if px else "",
            all(np.array_equal(a, b) for a, b in zip(one, many))]


def drop(U, sup, libs, name, fmt, lib, cache, t, e):
    """A third-party reader that fails during timing is recorded and left out of the rest of this slide."""
    if lib in ("omnissiah", "openslide"):
        raise e
    U.writerow([name, fmt, lib, False, f"failed during timing ({cache}, {t} threads): {type(e).__name__}: {e}"[:300]])
    sup.flush()
    if lib in libs:
        libs.remove(lib)
    print(f"  {lib}: failed during timing ({cache}, {t} threads): {type(e).__name__}: {str(e)[:100]}", flush=True)


def run(d, out, n, repeats, threads, only, npar):
    out.mkdir(parents=True, exist_ok=True)
    env = bp.environment(d, n, repeats)
    env["protocol"].update(threads=list(threads), parity_windows=npar, order="rotating")
    from importlib.metadata import version, PackageNotFoundError
    for p in PACKAGES:
        try:
            env[p] = version(p)
        except PackageNotFoundError:
            env[p] = None
    env["library_caches"] = caches()
    (out / "environment.json").write_text(json.dumps(env, indent=1))
    res = open(out / "results.csv", "w", newline=""); W = csv.writer(res)
    W.writerow(["slide", "format", "library", "cache", "threads", "repeat", "windows", "open_s", "read_s",
                "windows_per_s", "resident_before"])
    par = open(out / "parity.csv", "w", newline=""); P = csv.writer(par)
    P.writerow(["slide", "format", "library", "windows", "opaque_windows", "identical_windows", "max_abs_diff",
                "identical_pixel_share", "threads_consistent"])
    sup = open(out / "support.csv", "w", newline=""); U = csv.writer(sup)
    U.writerow(["slide", "format", "library", "supported", "error"])
    for name, fmt, _, rel in bp.SLIDES:
        path = d / rel
        if only and not any(o in name for o in only):
            continue
        if not path.exists():
            print(f"missing {path}: run `bench_protocol.py fetch` first", flush=True); continue
        ws, fs = bp.windows(path, n), bp.files_of(path)
        print(f"== {name} ({fmt}), {len(ws)} windows, {len(fs)} files", flush=True)
        h = {"omnissiah": open_lib(path, "omnissiah"), "openslide": open_lib(path, "openslide")}
        refs = [np.asarray(h["openslide"].read_region(w, 0, (S, S))) for w in ws[:npar]]
        for lib in [k for k, v in EXTRA.items() if kind(path) in v]:
            x = None
            try:
                x = open_lib(path, lib)
                reader(x, lib)(ws[0])
                h[lib] = x
                U.writerow([name, fmt, lib, True, ""])
            except Exception as e:
                if x is not None:
                    close(x)
                U.writerow([name, fmt, lib, False, f"{type(e).__name__}: {e}"[:300]])
                print(f"  {lib}: not supported ({type(e).__name__}: {str(e)[:100]})", flush=True)
            sup.flush()
        libs = list(h)
        for lib in list(libs):
            try:
                row = parity(reader(h[lib], lib), refs, ws[:npar])
            except Exception as e:
                drop(U, sup, libs, name, fmt, lib, "parity", 8, e); continue
            P.writerow([name, fmt, lib, *row]); par.flush()
            print(f"  parity {lib:10s}: {row[2]}/{row[1]} windows identical, max diff {row[3]}, "
                  f"threads consistent {row[5]}", flush=True)
        for lib in list(libs):                             # warm: one untimed pass
            try:
                bp.timed(reader(h[lib], lib), ws, 16)
            except Exception as e:
                drop(U, sup, libs, name, fmt, lib, "warm-up", 16, e)
        for t in threads:
            for r in range(repeats):
                for lib in libs[r % len(libs):] + libs[:r % len(libs)]:
                    try:
                        dt, _ = bp.timed(reader(h[lib], lib), ws, t)
                    except Exception as e:
                        drop(U, sup, libs, name, fmt, lib, "warm", t, e); continue
                    W.writerow([name, fmt, lib, "warm", t, r, len(ws), "", f"{dt:.4f}", f"{len(ws) / dt:.1f}", ""])
            res.flush(); print(f"  warm, {t} threads done", flush=True)
        for x in h.values():
            close(x)
        del h, x; gc.collect()                             # nothing may keep the slide mapped before eviction
        for t in threads:
            for r in range(repeats):
                for lib in libs[r % len(libs):] + libs[:r % len(libs)]:
                    gc.collect(); bp.evict(fs); rb = bp.resident(fs)
                    x = None
                    try:
                        t0 = time.perf_counter()
                        x = open_lib(path, lib)
                        op = time.perf_counter() - t0
                        dt, _ = bp.timed(reader(x, lib), ws, t)
                    except Exception as e:
                        if x is not None:
                            close(x)
                        drop(U, sup, libs, name, fmt, lib, "cold", t, e); continue
                    W.writerow([name, fmt, lib, "cold", t, r, len(ws), f"{op:.4f}", f"{dt:.4f}", f"{len(ws) / dt:.1f}",
                                f"{rb:.4f}"])
                    close(x); del x
            res.flush(); print(f"  cold, {t} threads done", flush=True)
    for f in (res, par, sup):
        f.close()
    print(f"results in {out}", flush=True)


def summary(out):
    rows = list(csv.DictReader(open(out / "results.csv")))
    med = {}
    for r in rows:
        med.setdefault((r["slide"], r["library"], r["cache"], int(r["threads"])), []).append(float(r["windows_per_s"]))
    med = {k: float(np.median(v)) for k, v in med.items()}
    lines = ["| slide | cache | library | 1 thread | best | at threads |", "|---|---|---|---|---|---|"]
    for sl, lib, cache in sorted({k[:3] for k in med}, key=lambda k: (k[0], k[2], k[1])):
        pts = {t: v for (s, l, c, t), v in med.items() if (s, l, c) == (sl, lib, cache)}
        tb = max(pts, key=pts.get)
        lines.append(f"| {sl} | {cache} | {lib} | {pts.get(1, float('nan')):.0f} | {pts[tb]:.0f} | {tb} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("action", choices=["run", "summary"])
    a.add_argument("paths", nargs="+", type=Path)
    a.add_argument("--n", type=int, default=400, help="windows per run")
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--threads", type=int, nargs="+", default=list(bp.THREADS))
    a.add_argument("--parity", type=int, default=50, help="windows compared with OpenSlide")
    a.add_argument("--only", nargs="*", help="slides whose name contains one of these strings")
    a = a.parse_args()
    if a.action == "run":
        run(a.paths[0], a.paths[1], a.n, a.repeats, a.threads, a.only, a.parity)
    else:
        summary(a.paths[0])
