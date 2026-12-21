#!/usr/bin/env python3
"""Unified benchmark protocol: Omnissiah vs OpenSlide, public CC0 slides only, pinned machine and versions.

    python examples/bench_protocol.py fetch DIR            # download the public slides into DIR (SHA-256 in DIR/MANIFEST.tsv)
    python examples/bench_protocol.py run DIR OUT          # OUT/results.csv, OUT/parity.csv, OUT/environment.json
    python examples/bench_protocol.py plot OUT             # OUT/scaling.png, OUT/summary.md

Protocol, identical for every slide and both libraries:
  - N random windows of 512 x 512 px at level 0 (seed 0), drawn inside the scanned bounds; the same windows for both;
  - read by a thread pool of 1, 2, 4, 8, 16 and 32 threads (both libraries release the GIL while decoding);
  - warm cache: the windows are read once before timing, then R timed repeats on the same open slide;
  - cold cache: before EACH repeat the slide is closed, its files are evicted from the page cache with
    posix_fadvise(POSIX_FADV_DONTNEED) (no root needed), the resident fraction is measured with mincore() and written
    to the CSV, then the slide is reopened (opening time recorded separately) and read;
  - each point is the median of R repeats; the run order alternates the two libraries;
  - `cores`: CPU time / wall time of the read, i.e. the number of cores really used. One `read_region` call of Omnissiah
    decodes its tiles on a process-wide rayon pool (all cores by default), so 1 calling thread is NOT 1 core.
    For a like-for-like single-core comparison, run it with a one-thread pool and one calling thread:
        RAYON_NUM_THREADS=1 python examples/bench_protocol.py run DIR OUT --threads 1
    (with more calling threads, a one-thread pool would serialise them: do not combine the two);
  - pixel parity: the first 50 windows are compared wherever OpenSlide returns opaque pixels.
environment.json records the CPU, RAM, kernel, CPU governor, disk, and the exact versions of Python, numpy, Omnissiah
(with its git commit) and OpenSlide (python binding and C library). Install the pinned stack with
examples/bench_requirements.txt and a wheel of Omnissiah built from the commit being measured.
"""
import argparse
import csv
import ctypes
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASE = "https://openslide.cs.cmu.edu/download/openslide-testdata/"
# (name, format, archive or file to download, path of the slide inside DIR) — OpenSlide test data, CC0
SLIDES = [
    # MIRAX 2.3 (camera images without overlap). Older MIRAX 1.9 slides with overlapping camera images (Mirax/CMU-1.zip)
    # are NOT supported by Omnissiah: they open with a wrong geometry (see README, limits).
    ("CMU-1-Exported.mrxs", "MIRAX 2.3 (JPEG)", "Mirax/CMU-1-Exported.zip", "CMU-1-Exported.mrxs"),
    ("3DHISTECH-1", "DICOM (JPEG)", "DICOM/3DHISTECH-1.zip", "3DHISTECH-1"),
    ("CMU-1-JP2K-ICT", "DICOM (JPEG 2000, YBR_ICT)", "DICOM/CMU-1-JP2K-ICT.zip", "CMU-1-JP2K-ICT"),
    ("CMU-1.svs", "SVS (JPEG)", "Aperio/CMU-1.svs", "CMU-1.svs"),
    ("JP2K-33003-1.svs", "SVS (JPEG 2000, 33003)", "Aperio/JP2K-33003-1.svs", "JP2K-33003-1.svs"),
    ("CMU-1.ndpi", "NDPI (JPEG)", "Hamamatsu/CMU-1.ndpi", "CMU-1.ndpi"),
]
THREADS = (1, 2, 4, 8, 16, 32)
SIZE = 512


# ── slides ───────────────────────────────────────────────────────────────────────────────────────────────────────

def fetch(d):
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, _, rel, _ in SLIDES:
        f = d / Path(rel).name
        if not f.exists():
            print(f"downloading {rel}", flush=True)
            urllib.request.urlretrieve(BASE + rel, f)
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append((rel, f.stat().st_size, h))
        if f.suffix == ".zip" and not (d / name).exists():
            with zipfile.ZipFile(f) as z:                      # MIRAX: CMU-1.mrxs + CMU-1/ ; DICOM: flat .dcm files
                z.extractall(d if any(m.endswith(".mrxs") for m in z.namelist()) else d / name)
    with open(d / "MANIFEST.tsv", "w") as m:
        m.write("source\tbytes\tsha256\n" + "".join(f"{BASE}{r}\t{n}\t{h}\n" for r, n, h in rows))
    print(f"{len(rows)} files, manifest in {d / 'MANIFEST.tsv'}")


def files_of(path):
    """Every file that makes up the slide (for page-cache eviction)."""
    p = Path(path)
    if p.suffix == ".mrxs":
        return [p] + sorted(f for f in p.with_suffix("").iterdir() if f.is_file())
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file())
    return [p]


def open_one(path, lib):
    import omnissiah as om
    import openslide
    p = Path(path)
    if lib == "omnissiah":
        return om.MrxsReader(str(p)) if p.suffix == ".mrxs" else om.WsiReader(str(p))
    return openslide.OpenSlide(str(sorted(p.glob("*.dcm"))[0] if p.is_dir() else p))   # DICOM: any file of the series


def open_both(path):
    try:
        s = open_one(path, "openslide")
    except Exception as e:                       # no OpenSlide reference for this slide
        print(f"  OpenSlide cannot open {Path(path).name}: {e}", flush=True)
        s = None
    return open_one(path, "omnissiah"), s


def windows(path, n, seed=0):
    import openslide
    p = Path(path)
    s = openslide.OpenSlide(str(sorted(p.glob("*.dcm"))[0] if p.is_dir() else p))
    W, H = s.dimensions
    pr = s.properties
    bx, by = int(pr.get("openslide.bounds-x", 0)), int(pr.get("openslide.bounds-y", 0))
    bw, bh = int(pr.get("openslide.bounds-width", W)), int(pr.get("openslide.bounds-height", H))
    s.close()
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(bx, bx + bw - SIZE)), int(rng.integers(by, by + bh - SIZE))) for _ in range(n)]


# ── page cache ───────────────────────────────────────────────────────────────────────────────────────────────────

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
PAGE = os.sysconf("SC_PAGE_SIZE")


def evict(files):
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def resident(files):
    """Fraction of the slide's bytes currently in the page cache (mincore)."""
    tot = res = 0
    for f in files:
        size = os.path.getsize(f)
        if not size:
            continue
        fd = os.open(f, os.O_RDONLY)
        addr = _libc.mmap(None, size, 1, 1, fd, 0)               # PROT_READ, MAP_SHARED: maps, reads nothing
        os.close(fd)
        pages = (size + PAGE - 1) // PAGE
        vec = (ctypes.c_ubyte * pages)()
        _libc.mincore(addr, size, vec)
        _libc.munmap(addr, size)
        res += int((np.frombuffer(vec, np.uint8) & 1).sum()); tot += pages
    return res / tot


# ── measurement ──────────────────────────────────────────────────────────────────────────────────────────────────

def reader(h):
    return lambda w: h.read_region(w, 0, (SIZE, SIZE))     # same signature in both libraries


def timed(fn, ws, threads):
    """(wall seconds, cores used)"""
    c, t = time.process_time(), time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        for _ in ex.map(fn, ws):
            pass
    dt = time.perf_counter() - t
    return dt, (time.process_time() - c) / dt


def parity(o, s, ws):
    same = opaque = 0
    for w in ws:
        a = np.asarray(o.read_region(w, 0, (SIZE, SIZE)))[..., :3]
        b = np.asarray(s.read_region(w, 0, (SIZE, SIZE)))
        m = b[..., 3] == 255
        if m.any():
            opaque += 1
            same += bool(np.array_equal(a[m], b[..., :3][m]))
    return same, opaque


def run(d, out, n, repeats):
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(environment(d, n, repeats), indent=1))
    res = open(out / "results.csv", "w", newline=""); W = csv.writer(res)
    W.writerow(["slide", "format", "library", "cache", "threads", "repeat", "windows", "open_s", "read_s",
                "windows_per_s", "resident_before", "cores"])
    par = open(out / "parity.csv", "w", newline=""); P = csv.writer(par)
    P.writerow(["slide", "format", "identical_windows", "opaque_windows"])
    for name, fmt, _, rel in SLIDES:
        path = d / rel
        if not path.exists():
            print(f"missing {path}: run `fetch` first", flush=True); continue
        ws, fs = windows(path, n), files_of(path)
        print(f"== {name} ({fmt}), {len(ws)} windows, {len(fs)} files", flush=True)
        o, s = open_both(path)
        libs = ["omnissiah"] + (["openslide"] if s is not None else [])
        if s is not None:
            P.writerow([name, fmt, *parity(o, s, ws[:50])]); par.flush()
        # warm: one untimed pass, then R timed repeats on the same handles
        for h in (o, s):
            if h is not None:
                timed(reader(h), ws, 16)
        for t in THREADS:
            for r in range(repeats):
                for lib in (libs if r % 2 == 0 else libs[::-1]):
                    dt, co = timed(reader(o if lib == "omnissiah" else s), ws, t)
                    W.writerow([name, fmt, lib, "warm", t, r, len(ws), "", f"{dt:.4f}", f"{len(ws) / dt:.1f}", "", f"{co:.2f}"])
            res.flush(); print(f"  warm, {t} threads done", flush=True)
        del o, s, h; gc.collect()                          # nothing may keep the slide mapped before eviction
        # cold: close, evict, measure residency, reopen (timed), read
        for t in THREADS:
            for r in range(repeats):
                for lib in (libs if r % 2 == 0 else libs[::-1]):
                    gc.collect(); evict(fs); rb = resident(fs)
                    t0 = time.perf_counter()
                    h = open_one(path, lib)
                    op = time.perf_counter() - t0
                    dt, co = timed(reader(h), ws, t)
                    W.writerow([name, fmt, lib, "cold", t, r, len(ws), f"{op:.4f}", f"{dt:.4f}", f"{len(ws) / dt:.1f}", f"{rb:.4f}", f"{co:.2f}"])
                    del h
            res.flush(); print(f"  cold, {t} threads done", flush=True)
    res.close(); par.close()
    print(f"results in {out}", flush=True)


def environment(d, n, repeats):
    import openslide

    def sh(*c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    from importlib.metadata import version, PackageNotFoundError
    def ver(p):
        try:
            return version(p)
        except PackageNotFoundError:
            return None

    src = sh("df", "--output=source", str(d)).splitlines()[-1]
    repo = Path(__file__).resolve().parents[1]
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "protocol": {"windows": n, "size": SIZE, "level": 0, "seed": 0,
                                                                     "threads": THREADS, "repeats": repeats,
                                                                     "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS")},
        "cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "kernel": platform.release(), "governor": gov.read_text().strip() if gov.exists() else None,
        "disk": {"device": src, "model": sh("lsblk", "-dno", "MODEL", "/dev/" + sh("lsblk", "-no", "pkname", src).splitlines()[0])
                 if sh("lsblk", "-no", "pkname", src) else sh("lsblk", "-dno", "MODEL", src),
                 "rotational": sh("lsblk", "-dno", "ROTA", src)},
        "python": sys.version.split()[0], "numpy": np.__version__,
        "omnissiah": ver("omnissiah"), "omnissiah_git": sh("git", "-C", str(repo), "describe", "--always", "--dirty", "--tags"),
        "openslide_python": openslide.__version__, "openslide_library": openslide.__library_version__,
        "openslide_bin": ver("openslide-bin"),
        "manifest": (d / "MANIFEST.tsv").read_text() if (d / "MANIFEST.tsv").exists() else None,
    }


# ── figure and table ─────────────────────────────────────────────────────────────────────────────────────────────

def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(out / "results.csv")))
    med = {}
    for r in rows:
        med.setdefault((r["slide"], r["library"], r["cache"], int(r["threads"])), []).append(float(r["windows_per_s"]))
    med = {k: float(np.median(v)) for k, v in med.items()}
    names = [s[0] for s in SLIDES if any(k[0] == s[0] for k in med)]
    fmt = {s[0]: s[1] for s in SLIDES}
    fig, axs = plt.subplots(2, (len(names) + 1) // 2, figsize=(4.2 * ((len(names) + 1) // 2), 7.5), squeeze=False)
    col = {"omnissiah": "#1f5fbf", "openslide": "#d9822b"}
    for ax, nm in zip(axs.flat, names):
        for lib in ("omnissiah", "openslide"):
            for cache, ls in (("warm", "-"), ("cold", "--")):
                y = [med.get((nm, lib, cache, t)) for t in THREADS]
                if any(v is not None for v in y):
                    ax.plot(THREADS, [v if v is not None else np.nan for v in y], ls, marker="o", ms=3, color=col[lib],
                            label=f"{lib}, {cache}")
        ax.set_xscale("log", base=2); ax.set_xticks(THREADS); ax.set_xticklabels(THREADS)
        ax.set_title(f"{nm}\n{fmt[nm]}", fontsize=9); ax.set_xlabel("threads"); ax.set_ylabel("512² windows / s")
        ax.grid(alpha=.3)
    for ax in list(axs.flat)[len(names):]:
        ax.axis("off")
    axs.flat[0].legend(fontsize=7)
    env = json.loads((out / "environment.json").read_text())
    fig.suptitle(f"{env['cpu']}, {env['logical_cpus']} logical CPUs; omnissiah {env['omnissiah']} ({env['omnissiah_git']}), "
                 f"OpenSlide {env['openslide_library']}", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "scaling.png", dpi=150)
    lines = ["| slide | format | cache | Omnissiah 1 thr. | OpenSlide 1 thr. | × | Omnissiah best | OpenSlide best | × |",
             "|---|---|---|---|---|---|---|---|---|"]
    for nm in names:
        for cache in ("warm", "cold"):
            o1, s1 = med.get((nm, "omnissiah", cache, 1)), med.get((nm, "openslide", cache, 1))
            ob = max((med.get((nm, "omnissiah", cache, t)) or 0) for t in THREADS)
            sb = max((med.get((nm, "openslide", cache, t)) or 0) for t in THREADS)
            f = lambda v: f"{v:.0f}" if v else "—"
            x = lambda a, b: f"{a / b:.1f}" if a and b else "—"
            lines.append(f"| {nm} | {fmt[nm]} | {cache} | {f(o1)} | {f(s1)} | {x(o1, s1)} | {f(ob)} | {f(sb)} | {x(ob, sb)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=["fetch", "run", "plot"])
    a.add_argument("paths", nargs="+")
    a.add_argument("--n", type=int, default=400, help="windows per run")
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--threads", type=int, nargs="+", default=list(THREADS), help="calling threads")
    a = a.parse_args()
    THREADS = tuple(a.threads)
    if a.action == "fetch":
        fetch(Path(a.paths[0]))
    elif a.action == "run":
        run(Path(a.paths[0]), Path(a.paths[1]), a.n, a.repeats)
    else:
        plot(Path(a.paths[0]))
