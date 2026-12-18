#!/usr/bin/env python3
"""Pixel parity of Omnissiah on the public CC0 OpenSlide test slides, one comparison per line of Table 1 of the
preprint, with explicit sample sizes.

    python examples/parity_public.py DIR OUT [--scale 1.0] [--only NAME] [--no-sha]

DIR is the folder filled by `bench_protocol.py fetch DIR`. MIRAX slides found under DIR/mirax_public/ (any depth) and
DIR/CMU-1.mrxs are added: Omnissiah refuses MIRAX with overlapping camera images by design, which is recorded as
"not supported", not as a failure.

Comparisons (default sample sizes per level; --scale multiplies them):
  region        read_region vs OpenSlide, random windows of 50-1199 px aligned on the level grid, inside the scanned
                bounds; pixels compared only where OpenSlide is opaque (alpha 255); elsewhere Omnissiah must be white.
  region_src    CMU-1-JP2K-ICT only: same windows vs OpenSlide reading CMU-1.svs, the slide it was converted from
                losslessly (same 46000 x 32914 pixel matrix).
  batch_tiles   MIRAX read_tiles_batch vs OpenSlide read_region of the same tile, opaque pixels only.
  native_tiles  NDPI: every native level (matched to OpenSlide's level of the same size), read_tile vs OpenSlide.
  tifffile      SVS: every tiled level, read_tile vs the raw tile decoded by tifffile + imagecodecs.
  frames        DICOM: frames of every VOLUME level decoded by pydicom + Pillow (JPEG) or pydicom + imagecodecs
                (JPEG 2000) vs read_tile at the frame's position (TILED_FULL, concatenations and TILED_SPARSE).

OUT/parity_public.csv   one row per slide, comparison and level: units compared (windows, tiles or frames), units
                        identical, max absolute difference, share of identical pixels.
OUT/parity_public.json  the same rows, a summary per slide and comparison, the slides' SHA-256 and the versions.
pydicom, imagecodecs and tifffile are optional: a comparison whose reference is missing is written as skipped.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_protocol as bp  # noqa: E402  (same slides, file lists, opening conventions and environment record)

PLAN = {   # slide -> [(comparison, levels or None, default units per level)]
    "mrxs": [("region", (0, 1, 3), 12), ("batch_tiles", (0, 3, 6), 50)],
    "3DHISTECH-1": [("region", (0, 2), 18), ("frames", None, 50)],
    # CMU-1-JP2K-ICT is a lossless conversion of CMU-1.svs: OpenSlide reading CMU-1.svs is a second reference
    "CMU-1-JP2K-ICT": [("frames", None, 50), ("region", (0,), 36), ("region_src", (0,), 36)],
    "CMU-1.svs": [("region", (0,), 36), ("tifffile", None, 50)],
    "JP2K-33003-1.svs": [("region", (0,), 100)],
    "CMU-1.ndpi": [("native_tiles", None, 50), ("region", (0,), 36)],
}
FIELDS = ["slide", "format", "comparison", "reference", "level", "unit", "units", "units_compared", "units_identical",
          "max_abs_diff", "pixels_compared", "identical_pixel_share", "shape_mismatch", "units_with_transparent",
          "white_where_transparent", "note"]


class Acc:
    """Counts for one (slide, comparison, level)."""

    def __init__(self):
        self.units = self.compared = self.identical = self.px = self.same = self.maxd = 0
        self.shape = self.transp = self.white = 0

    def add(self, got, ref, mask=None, white=False):
        self.units += 1
        got, ref = np.asarray(got)[..., :3], np.asarray(ref)
        if got.shape[:2] != ref.shape[:2]:
            self.shape += 1
        h, w = min(got.shape[0], ref.shape[0]), min(got.shape[1], ref.shape[1])
        got, ref = got[:h, :w], ref[:h, :w, :3]
        d = np.abs(got.astype(np.int16) - ref.astype(np.int16)).max(-1)
        if mask is not None:
            mask = mask[:h, :w]
            if white and not mask.all():
                self.transp += 1
                self.white += bool((got[~mask] == 255).all())
            d = d[mask]
        if not d.size:
            return
        s = int((d == 0).sum())
        self.compared += 1; self.px += d.size; self.same += s
        self.identical += s == d.size; self.maxd = max(self.maxd, int(d.max()))

    def row(self, **kw):
        return dict(kw, units=self.units, units_compared=self.compared, units_identical=self.identical,
                    max_abs_diff=self.maxd if self.compared else "", pixels_compared=self.px,
                    identical_pixel_share=f"{self.same / self.px:.8f}" if self.px else "", shape_mismatch=self.shape,
                    units_with_transparent=self.transp, white_where_transparent=self.white)


def opaque(region):
    a = np.asarray(region)
    return a, a[..., 3] == 255


# ── comparisons: each yields (level, Acc, unit, reference, note) ───────────────────────────────────────────────────

def region(o, s, path, levels, n, rng):
    p = s.properties
    W, H = s.dimensions
    bx, by = int(p.get("openslide.bounds-x", 0)), int(p.get("openslide.bounds-y", 0))
    bw, bh = int(p.get("openslide.bounds-width", W)), int(p.get("openslide.bounds-height", H))
    for lv in levels:
        if lv >= min(o.level_count, s.level_count):
            continue
        acc, ds = Acc(), round(s.level_downsamples[lv])
        for _ in range(n):
            w, h = (int(v) for v in rng.integers(50, 1200, 2))
            w, h = min(w, bw // ds - 1), min(h, bh // ds - 1)
            x = int(rng.integers(bx, bx + bw - w * ds)) // ds * ds
            y = int(rng.integers(by, by + bh - h * ds)) // ds * ds
            ref, m = opaque(s.read_region((x, y), lv, (w, h)))
            acc.add(o.read_region((x, y), lv, (w, h)), ref, m, white=True)
        yield lv, acc, "windows", "OpenSlide", f"downsample {ds}"


def batch_tiles(o, s, path, levels, n, rng):
    for lv in levels:
        if lv >= min(o.level_count, s.level_count):
            continue
        info, ds = o.slide_info()["levels"][lv], s.level_downsamples[lv]
        tw, th = info["tile_w"], info["tile_h"]
        xy = np.array(o.tile_coords(lv), dtype=np.int64)
        xy = xy[rng.choice(len(xy), min(n, len(xy)), replace=False)]
        got, acc = o.read_tiles_batch(xy, lv), Acc()
        for (tx, ty), g in zip(xy, got):
            ref, m = opaque(s.read_region((int(tx * tw * ds), int(ty * th * ds)), lv, (tw, th)))
            acc.add(g, ref, m)
        yield lv, acc, "tiles", "OpenSlide", f"read_tiles_batch, {tw}x{th} tiles"


def native_tiles(o, s, path, levels, n, rng):
    import math
    for lv in range(o.level_count):
        ol = list(s.level_dimensions).index(o.level_dimensions(lv))     # OpenSlide adds NDPI levels: match by size
        ds, info = s.level_downsamples[ol], o.slide_info()["levels"][lv]
        tw, th = info["tile_w"], info["tile_h"]
        xy = np.array(o.tile_coords(lv))
        acc = Acc()
        for tx, ty in xy[rng.choice(len(xy), min(n, len(xy)), replace=False)]:
            w, h = min(tw, info["width"] - tx * tw), min(th, info["height"] - ty * th)
            ref, m = opaque(s.read_region((math.ceil(tx * tw * ds), math.ceil(ty * th * ds)), ol, (int(w), int(h))))
            acc.add(o.read_tile(int(tx), int(ty), lv), ref, m)
        yield lv, acc, "tiles", "OpenSlide", f"OpenSlide level {ol}, {tw}x{th} tiles"


def tifffile_tiles(o, s, path, levels, n, rng):
    import tifffile
    import imagecodecs  # noqa: F401  (tifffile decodes JPEG tiles through imagecodecs)
    t = tifffile.TiffFile(path)
    pages = sorted((p for p in t.pages if p.is_tiled), key=lambda p: -p.shape[1])
    with open(path, "rb") as fh:
        for lv, pg in enumerate(pages):
            nx = -(-pg.shape[1] // pg.tilewidth)
            offs, cnts = list(pg.dataoffsets), list(pg.databytecounts)
            ks = [k for k in range(len(offs)) if cnts[k]]
            acc = Acc()
            for k in rng.choice(ks, min(n, len(ks)), replace=False):
                fh.seek(offs[k])
                ref = pg.decode(fh.read(cnts[k]), int(k), jpegtables=pg.jpegtables)[0][0]
                acc.add(o.read_tile(int(k % nx), int(k // nx), lv), ref)
            yield lv, acc, "tiles", "tifffile + imagecodecs", f"TIFF page {pg.index}, {pg.tilewidth}x{pg.tilelength} tiles"
    t.close()


def frames(o, s, path, levels, n, rng):
    import pydicom
    from pydicom.encaps import generate_frames
    by_size = {o.level_dimensions(i): i for i in range(o.level_count)}
    per_level, meta = {}, {}
    for f in sorted(Path(path).glob("*.dcm")):
        h = pydicom.dcmread(f, stop_before_pixels=True)
        if "VOLUME" not in list(h.ImageType):
            continue
        lv = by_size.get((int(h.TotalPixelMatrixColumns), int(h.TotalPixelMatrixRows)))
        if lv is None:
            continue
        tw, th, nf = int(h.Columns), int(h.Rows), int(getattr(h, "NumberOfFrames", 1))
        ntx = -(-int(h.TotalPixelMatrixColumns) // tw)
        if h.get("DimensionOrganizationType") == "TILED_SPARSE":
            pp = [g.PlanePositionSlideSequence[0] for g in h.PerFrameFunctionalGroupsSequence]
            pos = [((int(p.ColumnPositionInTotalImagePixelMatrix) - 1) // tw,
                    (int(p.RowPositionInTotalImagePixelMatrix) - 1) // th) for p in pp]
            org = "TILED_SPARSE"
        else:
            off = int(h.get("ConcatenationFrameOffsetNumber", 0))
            pos = [((off + k) % ntx, (off + k) // ntx) for k in range(nf)]
            org = "TILED_FULL" + (", concatenated" if "ConcatenationFrameOffsetNumber" in h else "")
        per_level.setdefault(lv, []).extend((f, k, tx, ty) for k, (tx, ty) in enumerate(pos))
        ts = str(h.file_meta.TransferSyntaxUID)
        meta.setdefault(lv, set()).add(f"{ts} {h.PhotometricInterpretation} {org}")
    for lv, items in sorted(per_level.items()):
        j2k = any(".1.2.4.9" in m for m in meta[lv])
        if j2k:
            import imagecodecs
            decode, ref_name = imagecodecs.jpeg2k_decode, "pydicom + imagecodecs"
        else:
            from PIL import Image
            decode, ref_name = (lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))), "pydicom + Pillow"
        pick = sorted(rng.choice(len(items), min(n, len(items)), replace=False)) if n else range(len(items))
        todo = {}
        for i in pick:
            f, k, tx, ty = items[i]
            todo.setdefault(f, []).append((k, tx, ty))
        acc = Acc()
        for f, ks in todo.items():
            d = pydicom.dcmread(f)
            fr = list(generate_frames(d.PixelData, number_of_frames=int(getattr(d, "NumberOfFrames", 1))))
            for k, tx, ty in ks:
                acc.add(o.read_tile(int(tx), int(ty), lv), decode(fr[k]))
            del d, fr
        yield lv, acc, "frames", ref_name, f"{len(items)} frames in the level; " + "; ".join(sorted(meta[lv]))


CHECKS = {"region": region, "region_src": region, "batch_tiles": batch_tiles, "native_tiles": native_tiles, "tifffile": tifffile_tiles,
          "frames": frames}
NEEDS = {"tifffile": ("tifffile", "imagecodecs"), "frames": ("pydicom", "PIL")}   # J2K frames also need imagecodecs


# ── driver ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def sha(path):
    out = {}
    for f in bp.files_of(path):
        with open(f, "rb") as fh:
            out[str(f.relative_to(Path(path).parent))] = hashlib.file_digest(fh, "sha256").hexdigest()
    return hashlib.sha256("".join(f"{k} {v}\n" for k, v in sorted(out.items())).encode()).hexdigest(), out


def slides(d):
    out = [(name, fmt, d / rel, name) for name, fmt, _, rel in bp.SLIDES]
    out[0] = out[0][:3] + ("mrxs",)
    extra = sorted({d / "CMU-1.mrxs", *(d / "mirax_public").glob("**/*.mrxs")} - {out[0][2]})
    return out + [(p.name, "MIRAX", p, "mrxs") for p in extra if p.exists()]


def missing(mods):
    import importlib.util
    return [m for m in mods if importlib.util.find_spec(m) is None]


def main(d, out, scale, only, do_sha):
    out.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    t0 = time.perf_counter()
    for name, fmt, path, plan in slides(d):
        if only and not any(o in name for o in only):
            continue
        base = dict(slide=name, format=fmt)
        if not path.exists():
            rows.append(dict(base, comparison="open", note=f"missing {path}")); continue
        try:
            o = bp.open_one(path, "omnissiah")
        except OSError as e:
            unsupported = "overlapping camera images" in str(e)
            rows.append(dict(base, comparison="open", reference="Omnissiah",
                             note=("not supported by Omnissiah (by design): " if unsupported else "ERROR: ") + str(e)))
            print(f"== {name}: {'not supported' if unsupported else 'ERROR'}: {str(e)[:120]}", flush=True)
            continue
        if do_sha:
            hashes[name] = dict(zip(("combined", "files"), sha(path)))
        try:
            s = bp.open_one(path, "openslide")
        except Exception as e:
            s = None
            print(f"  OpenSlide cannot open {name}: {e}", flush=True)
        print(f"== {name} ({fmt})", flush=True)
        for comp, levels, n in PLAN[plan]:
            n = max(1, round(n * scale))
            miss = missing(NEEDS.get(comp, ()))
            ref_s = s
            if comp == "region_src":                     # the source slide, read by OpenSlide
                src = d / "CMU-1.svs"
                ref_s = bp.open_one(src, "openslide") if src.exists() else None
                if ref_s is not None and ref_s.dimensions != o.dimensions:
                    ref_s = None
            needs_os = comp in ("region", "region_src", "batch_tiles", "native_tiles")
            if miss or (needs_os and ref_s is None):
                why = f"missing {', '.join(miss)}" if miss else "no OpenSlide reference for this slide"
                rows.append(dict(base, comparison=comp, note=f"skipped: {why}")); continue
            rng = np.random.default_rng(0)
            try:
                for lv, acc, unit, ref, note in CHECKS[comp](o, ref_s, path, levels, n, rng):
                    if comp == "region_src":
                        ref, note = "OpenSlide on CMU-1.svs", note + "; reference = source slide CMU-1.svs"
                    r = acc.row(**base, comparison=comp, reference=ref, level=lv, unit=unit, note=note)
                    rows.append(r)
                    print(f"  {comp:12s} L{lv}: {r['units_identical']}/{r['units_compared']} {unit} identical "
                          f"(of {r['units']}), max diff {r['max_abs_diff']}, identical px {r['identical_pixel_share']}",
                          flush=True)
            except ImportError as e:
                rows.append(dict(base, comparison=comp, note=f"skipped: {e}"))
        del o, s
    with open(out / "parity_public.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for r in rows:
        if not r.get("units"):
            continue
        k = summary.setdefault(f"{r['slide']} | {r['comparison']} | {r['reference']}",
                               dict(levels=[], units=0, units_compared=0, units_identical=0, max_abs_diff=0,
                                    pixels_compared=0, identical_pixels=0))
        k["levels"].append(r["level"])
        for c in ("units", "units_compared", "units_identical", "pixels_compared"):
            k[c] += r[c]
        k["max_abs_diff"] = max(k["max_abs_diff"], r["max_abs_diff"] or 0)
        k["identical_pixels"] += round(float(r["identical_pixel_share"] or 0) * r["pixels_compared"])
    for k in summary.values():
        k["identical_pixel_share"] = k.pop("identical_pixels") / k["pixels_compared"] if k["pixels_compared"] else None
    env = bp.environment(d, 0, 0)
    env.pop("protocol")
    from importlib.metadata import version, PackageNotFoundError
    for p in ("pillow", "pydicom", "imagecodecs", "tifffile"):
        try:
            env[p] = version(p)
        except PackageNotFoundError:
            env[p] = None
    env.update(scale=scale, seed=0, elapsed_s=round(time.perf_counter() - t0, 1), command=" ".join(sys.argv))
    (out / "parity_public.json").write_text(json.dumps(dict(environment=env, slides_sha256=hashes, summary=summary,
                                                            rows=rows), indent=1, default=str))
    print(f"\n{'line':70s} units identical/compared   max diff   identical px")
    for k, v in summary.items():
        print(f"{k:70s} {v['units_identical']:>6}/{v['units_compared']:<6}        {v['max_abs_diff']:>3}   "
              f"{v['identical_pixel_share']:.8f}")
    print(f"results in {out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("dir", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--scale", type=float, default=1.0, help="multiplies every default sample size (min 1 per level)")
    a.add_argument("--only", nargs="*", help="slides whose name contains one of these strings")
    a.add_argument("--no-sha", action="store_true", help="skip the SHA-256 of the slide files (smoke tests)")
    a = a.parse_args()
    main(a.dir, a.out, a.scale, a.only, not a.no_sha)
