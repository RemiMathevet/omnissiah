#!/usr/bin/env python3
"""Peak resident memory of Omnissiah and OpenSlide when opening each public slide and reading N windows.

    python examples/rss.py DIR OUT [--n 400] [--threads 1 16] [--repeats 3] [--only NAME]

Same slides and windows as bench_protocol.py (N random 512 x 512 windows at level 0, seed 0, inside the scanned
bounds). Each measurement runs in a fresh Python process that imports numpy and ONE library, then opens the slide and
reads the windows with a thread pool of the given size. The child reports, from /proc/self/status:
  VmHWM (peak RSS, kernel high-water mark) after the imports, after opening, and after reading;
  VmRSS, RssAnon and RssFile at the end;
  the peaks of RssAnon and RssFile, sampled every 2 ms by a thread.
RssFile counts file pages mapped into the process: Omnissiah memory-maps the slide, so the pages it touches are
counted there (they are page cache, reclaimable), whereas OpenSlide reads with pread and its page cache is not part
of its RSS. RssAnon is the memory each library allocates itself (decoded tiles, caches, indexes).
OUT/rss.csv: one row per (slide, library, threads, repeat), in KiB and seconds; OUT/rss_environment.json.
"""
import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

KEYS = ("VmHWM", "VmRSS", "RssAnon", "RssFile")


def status():
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in KEYS:
                out[k] = int(v.split()[0])          # kB
    return out


def child():
    """Measured process: arguments as JSON on stdin, results as JSON on stdout."""
    a = json.loads(sys.stdin.read())
    import numpy  # noqa: F401  (imported by both libraries' users; part of the baseline)
    s_start = status()
    if a["lib"] == "omnissiah":
        import omnissiah as om
    else:
        import openslide
    s_import = status()
    peak = {"RssAnon": 0, "RssFile": 0}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            s = status()
            for k in peak:
                peak[k] = max(peak[k], s[k])
            time.sleep(0.002)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    p, size = Path(a["path"]), (a["size"], a["size"])
    t0 = time.perf_counter()
    if a["lib"] == "omnissiah":                      # same conventions as bench_protocol.open_one
        h = om.MrxsReader(str(p)) if p.suffix == ".mrxs" else om.WsiReader(str(p))
    else:
        h = openslide.OpenSlide(str(sorted(p.glob("*.dcm"))[0] if p.is_dir() else p))
    t_open = time.perf_counter() - t0
    s_open = status()
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a["threads"]) as ex:
        for _ in ex.map(lambda w: h.read_region(tuple(w), 0, size), a["windows"]):
            pass
    t_read = time.perf_counter() - t0
    stop.set(); th.join()
    s_end = status()
    print(json.dumps(dict(hwm_start=s_start["VmHWM"], hwm_import=s_import["VmHWM"], hwm_open=s_open["VmHWM"],
                          hwm_read=s_end["VmHWM"], rss_end=s_end["VmRSS"], anon_end=s_end["RssAnon"],
                          file_end=s_end["RssFile"], anon_peak=max(peak["RssAnon"], s_end["RssAnon"]),
                          file_peak=max(peak["RssFile"], s_end["RssFile"]), open_s=round(t_open, 4),
                          read_s=round(t_read, 4))))


def main(d, out, n, threads, repeats, only):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_protocol as bp
    out.mkdir(parents=True, exist_ok=True)
    cols = ["slide", "format", "library", "threads", "repeat", "windows", "hwm_start_kib", "hwm_import_kib",
            "hwm_open_kib", "hwm_read_kib", "rss_end_kib", "anon_end_kib", "file_end_kib", "anon_peak_kib",
            "file_peak_kib", "open_s", "read_s", "error"]
    f = open(out / "rss.csv", "w", newline=""); W = csv.writer(f); W.writerow(cols)
    for name, fmt, _, rel in bp.SLIDES:
        path = d / rel
        if (only and not any(o in name for o in only)) or not path.exists():
            continue
        ws = bp.windows(path, n)
        print(f"== {name} ({fmt}), {len(ws)} windows", flush=True)
        for t in threads:
            for r in range(repeats):
                for lib in (("omnissiah", "openslide") if r % 2 == 0 else ("openslide", "omnissiah")):
                    arg = json.dumps(dict(lib=lib, path=str(path), windows=ws, threads=t, size=bp.SIZE))
                    p = subprocess.run([sys.executable, __file__, "_child"], input=arg, capture_output=True, text=True)
                    try:
                        m = json.loads(p.stdout.strip().splitlines()[-1])
                        err = ""
                    except Exception:
                        m, err = {}, (p.stderr.strip().splitlines() or ["no output"])[-1][:300]
                    W.writerow([name, fmt, lib, t, r, len(ws)] + [m.get(k, "") for k in
                               ("hwm_start", "hwm_import", "hwm_open", "hwm_read", "rss_end", "anon_end", "file_end",
                                "anon_peak", "file_peak", "open_s", "read_s")] + [err])
                    f.flush()
                    print(f"  {lib:9s} {t:2d} thr: peak RSS {m.get('hwm_read', '?')} KiB (after open "
                          f"{m.get('hwm_open', '?')}, imports {m.get('hwm_import', '?')}), peak anon "
                          f"{m.get('anon_peak', '?')}, peak file {m.get('file_peak', '?')}{'  ' + err if err else ''}",
                          flush=True)
    f.close()
    env = bp.environment(d, n, repeats)
    env["protocol"].update(threads=list(threads), measurement="VmHWM / RssAnon / RssFile, fresh process each")
    (out / "rss_environment.json").write_text(json.dumps(env, indent=1))
    print(f"results in {out / 'rss.csv'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_child"]:
        child()
        sys.exit()
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("dir", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--n", type=int, default=400, help="windows read after opening")
    a.add_argument("--threads", type=int, nargs="+", default=[1, 16])
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--only", nargs="*", help="slides whose name contains one of these strings")
    a = a.parse_args()
    main(a.dir, a.out, a.n, a.threads, a.repeats, a.only)
