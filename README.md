***English** | [Français](README.fr.md)*

# Omnissiah

High-performance whole slide image reader (MRXS, DICOM WSI, SVS, NDPI) in Rust with Python bindings.

Omnissiah is a native Rust reimplementation of the MRXS parser and JPEG tile decoding pipeline, exposed to Python via PyO3. It is designed to eliminate the I/O bottleneck in computational pathology pipelines by saturating multi-core CPU decoding, freeing the GPU for inference.

## Performance

**Reading, public slides.** Random 512 × 512 windows at level 0, AMD Threadripper PRO 3945WX (12C/24T), NVMe SSD, Omnissiah 2.1.2, OpenSlide 4.0.1, 1-32 calling threads, `examples/bench_protocol.py` on the CC0 OpenSlide test slides. Windows/s at each library's best thread count, warm cache:

| Slide | Format | Omnissiah | OpenSlide | × |
|---|---|---|---|---|
| CMU-1-Exported.mrxs | MIRAX (JPEG) | 6,585 | 4,024 | 1.6 |
| 3DHISTECH-1 | DICOM (JPEG) | 2,584 | 1,150 | 2.2 |
| CMU-1-JP2K-ICT | DICOM (JPEG 2000) | 332 | 314 | 1.1 |
| CMU-1.svs | SVS (JPEG) | 5,216 | 1,822 | 2.9 |
| JP2K-33003-1.svs | SVS (JPEG 2000) | 619 | 645 | 1.0 |
| CMU-1.ndpi | NDPI (JPEG) | 2,735 | 1,728 | 1.6 |

**One calling thread.** Omnissiah is multithreaded inside each call: it decodes the tiles of a window in parallel on all cores, with no thread to manage in Python. OpenSlide is not: one call uses one core. The last column restricts Omnissiah to one core too, to compare the decoders alone. Windows/s, warm cache:

| Slide | Format | Omnissiah, default (cores used) | OpenSlide (1 core) | × | × at one core each |
|---|---|---|---|---|---|
| CMU-1-Exported.mrxs | MIRAX (JPEG) | 2,635 (10.5) | 482 | 5.5 | 1.3 |
| 3DHISTECH-1 | DICOM (JPEG) | 354 (2.1) | 105 | 3.4 | 2.0 |
| CMU-1-JP2K-ICT | DICOM (JPEG 2000) | 130 (7.2) | 20 | 6.4 | 1.1 |
| CMU-1.svs | SVS (JPEG) | 1,829 (9.6) | 170 | 10.8 | 3.2 |
| JP2K-33003-1.svs | SVS (JPEG 2000) | 260 (7.6) | 42 | 6.2 | 1.0 |
| CMU-1.ndpi | NDPI (JPEG) | 1,685 (15.9) | 189 | 8.9 | 1.3 |

So the gain with one calling thread comes mostly from this internal multithreading; at one core each, Omnissiah is ahead on SVS JPEG and DICOM JPEG, slightly ahead on MIRAX and NDPI, and practically level on JPEG 2000. Reproduce with `python examples/bench_protocol.py run DIR OUT --threads 1`, adding `RAYON_NUM_THREADS=1` in front for one core each.

**End-to-end, in-house pipelines.** These figures cover a whole pipeline, not decoding alone; they depend on how the pipeline called the reader and are not a speed ratio between the two libraries:

| Pipeline | With OpenSlide | With Omnissiah | × |
|---|---|---|---|
| MIRAX -> DICOM conversion, one in-house slide (OpenSlide + Pillow, 16 workers) | 37.1 s | 12.6 s | 2.9 |
| MIRAX -> DICOM conversion, public CMU-1-Exported (same converters) | 15.0 s | 10.2 s | 1.5 |

For reference, batch reading alone on 19 in-house MIRAX slides: ~5,500 tiles/s, against ~3,500 for OpenSlide `read_region` (1.6×); ~3,800 with Lanczos-3 resizing to 224 × 224.

Pixel-exact output validated against OpenSlide on 600+ tiles across multiple zoom levels and 19 slides.

## Installation

**Requirements:** Linux x86_64, Python ≥ 3.10, Rust stable, libturbojpeg.

```bash
# System dependencies
sudo apt install nasm libturbojpeg0-dev

# Install from source
pip install maturin
git clone https://github.com/RemiMathevet/omnissiah.git
cd omnissiah
maturin develop --release
```

## Quick start

```python
from omnissiah import MrxsReader
import numpy as np

reader = MrxsReader("/path/to/slide.mrxs")

# Metadata (OpenSlide-compatible keys)
print(reader.properties)        # {'openslide.mpp-x': 0.1766, ...}
print(reader.level_count)       # 10
print(reader.dimensions)        # (143360, 300544)
print(reader.level_dimensions(3))  # (17920, 37568)

# Read a single tile
tile = reader.read_tile(x=100, y=200, level=0)  # (256, 256, 3) uint8

# Batch read with parallel decoding
coords = np.array([[100, 200], [101, 200], [102, 200]], dtype=np.int64)
batch = reader.read_tiles_batch(coords, level=0)  # (3, 256, 256, 3) uint8

# Batch read with resize (for model input)
batch_224 = reader.read_tiles_batch(coords, level=0, resize=224)  # (3, 224, 224, 3)

# Associated images
print(reader.associated_images)  # ['label', 'macro', 'thumbnail']
macro = reader.read_associated_image("macro")  # (H, W, 3) uint8
```

## Tile encoding (`encode_tiles`, v2)

`MrxsReader.encode_tiles` reads, assembles, fills the background white and JPEG-encodes (4:2:2) a grid of output tiles, entirely in Rust on all cores (rayon, GIL released). Built for MIRAX -> DICOM conversion: the whole conversion ran 1.5x (public slide) to 2.9x (in-house slide) faster than with OpenSlide + Pillow (see Performance).

```python
jpegs = reader.encode_tiles(level, x0, y0, ncols, nrows, tile=1024, quality=80, optimize=True,
                            end_x=x_end, end_y=y_end)   # list[bytes], row-major
```

## Other formats: DICOM WSI, SVS, NDPI (`WsiReader`, v2.1)

`WsiReader` opens **DICOM WSI, SVS (Aperio) and NDPI (Hamamatsu)**, chosen by extension (anything that is not `.svs` / `.tif(f)` / `.ndpi` is opened as a DICOM series folder or `.dcm`); `DicomReader` is an alias. Same API as `MrxsReader`: `slide_info`, `properties`, `read_region`, `read_tile`, `read_tiles_batch` (parallel, GIL released), `associated_images` / `read_associated_image`, `encode_tiles`. Native tile grid of each format; no new dependency (own TIFF / DICOM parsers, turbojpeg).

| format | how | validated against |
|---|---|---|
| DICOM WSI | TILED_FULL / TILED_SPARSE, levels **concatenated over several files** (OpenSlide reads them since 4.0.1), extended / basic offset table; JPEG baseline and **JPEG 2000** (1.2.840.10008.1.2.4.90 / .91, v2.1.1: about 30 % of the TCGA slides on the Imaging Data Commons, of which OpenSlide 4.0.1 still rejects the YBR_FULL_422 ones, 270 out of 349 in our census of 1,150 slides): YBR_FULL_422 converted with the same OpenSlide-exact tables as Aperio JPEG 2000, also when the file wrongly says YBR_ICT (v2.1.2, [OpenSlide issue 772](https://github.com/openslide/openslide/issues/772)), YBR_ICT / RGB as decoded by openjpeg | OpenSlide (tiles), pydicom + Pillow (concatenated level 0), pydicom + imagecodecs (JPEG 2000: YBR_ICT 99.99997 % identical pixels, YBR_FULL_422 within 1 level) |
| SVS | tiled TIFF, abbreviated JPEG (`JPEGTables`), RGB-coded JPEG (Adobe marker injected, as OpenSlide forces RGB); Aperio JPEG 2000 (33003 YCbCr 4:2:2 / 33005 RGB) through openjpeg, YCbCr→RGB fitted to OpenSlide's exact rounding | OpenSlide (level 0), tifffile + imagecodecs (all levels: OpenSlide shifts by a sub-pixel when the downsample is not an integer) |
| NDPI | each level is ONE huge JPEG; `McuStarts` (65426) gives every restart interval, so tiles are rebuilt by stacking the intervals of one column (no full decode) | OpenSlide, all native levels, pixel-identical |

`read_region((x, y), level, (w, h))` (both readers, OpenSlide signature: level-0 coordinates) returns an RGB array, **white** outside the scanned tiles (no alpha); identical to OpenSlide wherever OpenSlide is opaque, on MIRAX, DICOM, SVS (JPEG and JPEG 2000) and NDPI, with two exceptions measured on the public OpenSlide test slides:

- **MIRAX levels above 0**: OpenSlide resamples levels whose origin falls between pixels; Omnissiah returns the stored pixels. On `CMU-1-Exported.mrxs`, level 0 is identical (86/86 windows), levels 1–3 differ by a 0.1–0.5 px shift (mean |difference| 2–5 grey levels).
- **DICOM JPEG 2000, YBR_ICT**: on `CMU-1-JP2K-ICT` (DICOM conversion of `CMU-1.svs`), Omnissiah returns the pixels of the source SVS exactly, as does OpenSlide 4.0.1. OpenSlide 4.0.0 converts the colours twice and returns false ones (mean RGB ≈ 255 / 121 / 255 on white glass) without raising an error: check `openslide.__library_version__`.

Speed against OpenSlide: see [Performance](#performance). DICOM JPEG 2000 on TCGA (YBR_FULL_422, no OpenSlide reference): 160-420 windows 512²/s at level 0 on one thread (TCGA, cold cache).

Current limits: no LZW label, one focal plane, NDPI ≤ 4 GiB (below), MIRAX without overlapping camera images (below). Small single-JPEG NDPI levels can be one row / column smaller than their TIFF header says.

### MIRAX with overlapping camera images

Older MIRAX slides (`CURRENT_SLIDE_VERSION` 1.9, e.g. OpenSlide's `CMU-1.mrxs`) store camera images that overlap (`OVERLAP_X/Y` ≠ 0 in `Slidedat.ini`) and place them from a stage position buffer, which Omnissiah does not read. Opening them used to give a wrong geometry silently; they are now **refused** with an `OSError` that points to OpenSlide. MIRAX 2.x slides and exports with overlaps resolved (`OVERLAP_X/Y` = 0, e.g. `CMU-1-Exported.mrxs`) are read normally.

### NDPI files larger than 4 GiB

NDPI is a classic TIFF, whose offset fields are 32 bits wide. For files larger than 4 GiB (4,294,967,295 bytes), Hamamatsu keeps only the low 32 bits of each offset in those fields and stores the high bits outside them, in an NDPI-specific extension that OpenSlide reads and Omnissiah does not. Omnissiah therefore **refuses** such a file when opening it, instead of reading tiles at wrong offsets: `WsiReader` raises `OSError` ("NDPI files larger than 4 GiB … open this slide with OpenSlide"). Files up to 4 GiB are read entirely, all levels included. The limit is on the file size, not on the image size. Fallback:

```python
try:
    r = omnissiah.WsiReader(path)
except OSError:              # NDPI > 4 GiB (or any slide Omnissiah cannot open)
    r = openslide.OpenSlide(path)
```

```python
r = omnissiah.WsiReader("slide.ndpi")                 # .svs, .ndpi, DICOM folder or .dcm
tiles = r.read_tiles_batch(coords, level=0)           # (N, 2) grid coords -> (N, h, w, 3)
region = r.read_region((x, y), 0, (512, 512))         # OpenSlide signature, white background
```

## API comparison with OpenSlide

| Feature | OpenSlide | Omnissiah |
|---|---|---|
| `properties` | `slide.properties` | `reader.properties` |
| `level_count` | `slide.level_count` | `reader.level_count` |
| `dimensions` | `slide.dimensions` | `reader.dimensions` |
| `level_dimensions` | `slide.level_dimensions[i]` | `reader.level_dimensions(i)` |
| `level_downsamples` | `slide.level_downsamples` | `reader.level_downsamples` |
| Read tile | `slide.read_region(loc, level, size)` | `reader.read_tile(x, y, level)` |
| Batch read | N/A | `reader.read_tiles_batch(coords, level)` |
| Associated images | `slide.associated_images[name]` | `reader.read_associated_image(name)` |

**Key difference:** OpenSlide uses pixel coordinates; Omnissiah uses tile grid coordinates. Tile grid coords are simpler for ML pipelines that iterate over all tiles.

## Multiprocessing: fork vs spawn

Omnissiah decodes on a process-wide thread pool (rayon), started by the first parallel decode (`read_region`, `read_tiles_batch`, `encode_tiles`); opening a slide does not start it. `fork()` copies only the calling thread, so a child forked **after** the parent has decoded inherits a pool whose worker threads no longer exist: its first parallel decode **hangs forever**, even with a reader opened in the child. Observed with `examples/fork_vs_spawn.py` on `CMU-1.svs` (Linux, Python 3.12, child reads 64 tiles, 30 s timeout):

| start method | parent has decoded before starting the child | child's reader | result |
|---|---|---|---|
| `fork` | no | own / inherited | ok |
| `fork` | **yes** | own / inherited | **hang** |
| `forkserver` | yes | own | ok |
| `spawn` | yes | own | ok |

Rules:

- Prefer **threads**: both Omnissiah and OpenSlide release the GIL while decoding, so a `ThreadPoolExecutor` usually scales without processes.
- With processes, use `spawn` or `forkserver`: `multiprocessing.get_context("spawn")`, `ProcessPoolExecutor(mp_context=...)`, or `torch.utils.data.DataLoader(..., multiprocessing_context="spawn")`. Open the reader **inside** each worker (e.g. in a pool initializer or `worker_init_fn`); readers are not picklable.
- `fork` (the default on Linux up to Python 3.13; 3.14 switched to `forkserver`) is safe only if the parent has not decoded anything yet. This is fragile: a single thumbnail read in the main process before creating the workers is enough to hang them.

## Testing

Tests compare Omnissiah pixel-by-pixel against OpenSlide:

```bash
# Set test slide path (default: /path/to/slide.mrxs)
export OMNISSIAH_TEST_SLIDE="/path/to/slide.mrxs"

# Run tests
pip install pytest
pytest tests/ -v
```

Tests are skipped if no MRXS slide is available.

DICOM tests (`tests/test_dicom.py`): `OMNISSIAH_TEST_DICOM_ARCHIVE` (a series OpenSlide can open, compared tile by tile) and `OMNISSIAH_TEST_DICOM_FULL` (a series with a concatenated level 0, compared frame by frame with pydicom + Pillow), `OMNISSIAH_TEST_DICOM_J2K` (a JPEG 2000 series, e.g. a public TCGA slide from the Imaging Data Commons, compared frame by frame with pydicom + imagecodecs). SVS / NDPI tests (`tests/test_tiff.py`): `OMNISSIAH_TEST_SVS`, `OMNISSIAH_TEST_NDPI`, e.g. the CC0 OpenSlide test slides `CMU-1.svs` and `CMU-1.ndpi` (https://openslide.cs.cmu.edu/download/openslide-testdata/), `OMNISSIAH_TEST_SVS_J2K` (e.g. `JP2K-33003-1.svs`). `tests/test_read_region_mrxs.py` uses `OMNISSIAH_TEST_SLIDE`.

## Roadmap

- **v0.1** (current): MRXS reader with full metadata, associated images, batch decode
- **v0.2**: OME-Zarr converter, formal benchmarks, multi-scanner validation
- **v0.3**: NDPI (Hamamatsu) support
- **v2**: `encode_tiles` (MIRAX -> DICOM re-tiling)
- **v2.1**: DICOM WSI, SVS (Aperio, incl. JPEG 2000), NDPI (Hamamatsu) readers, `read_region`
- **v2.1.1**: DICOM JPEG 2000 (YBR_FULL_422, YBR_ICT, RGB); associated images in an unsupported codec are skipped instead of failing the series
- **v2.1.2**: JPEG 2000 frames with subsampled chroma are always converted from YCbCr, even when the DICOM label wrongly says YBR_ICT (v2.1.1 showed white glass in red on those files); NDPI native tiles are 32 rows high instead of 256, so a window decodes fewer useless rows (the grid of `read_tile` / `read_tiles_batch` changes for NDPI); pixel buffers are reused
- Next: NDPI > 4 GB
- Future: GPU JPEG decode (nvjpeg)

## Authors

- **Rémi Mathevet** — fetal pathologist — project design, requirements, validation

## Acknowledgements

Implemented with Claude (Anthropic), an AI assistant, under the author's direction (reverse-engineering of the MRXS format from OpenSlide, Rust/PyO3 implementation, batch decoding pipeline). AI tools are acknowledged, not listed as authors.

## License

Apache-2.0

## Citation

Paper in preparation. For now:

```bibtex
@software{omnissiah,
  author = {Mathevet, Rémi},
  title = {Omnissiah: High-performance MRXS reader in Rust},
  url = {https://github.com/RemiMathevet/omnissiah},
  year = {2026}
}
```
