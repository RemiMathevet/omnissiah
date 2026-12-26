"""DicomReader contre OpenSlide (archive sans niveau 0) et contre pydicom (lame complète, niveau 0
concaténé, qu'OpenSlide refuse). Dossiers par variables d'environnement :
    OMNISSIAH_TEST_DICOM_ARCHIVE  série sans niveau 0 (OpenSlide l'ouvre)
    OMNISSIAH_TEST_DICOM_FULL     série complète (niveau 0 concaténé)
    OMNISSIAH_TEST_DICOM_J2K      série en JPEG 2000 (TCGA de l'IDC, par ex.)
"""
import glob
import io
import os

import numpy as np
import pytest

omni = pytest.importorskip("omnissiah")
ARCH = os.environ.get("OMNISSIAH_TEST_DICOM_ARCHIVE")
FULL = os.environ.get("OMNISSIAH_TEST_DICOM_FULL")
rng = np.random.default_rng(0)


@pytest.mark.skipif(not ARCH, reason="OMNISSIAH_TEST_DICOM_ARCHIVE absent")
def test_archive_vs_openslide():
    openslide = pytest.importorskip("openslide")
    o = openslide.OpenSlide(sorted(glob.glob(f"{ARCH}/*.dcm"))[0])
    r = omni.DicomReader(ARCH)
    assert r.dimensions == o.dimensions and r.level_count == o.level_count
    assert np.allclose(r.level_downsamples, o.level_downsamples)
    assert sorted(r.associated_images) == sorted(o.associated_images)
    for lv in range(r.level_count):
        info = r.slide_info()["levels"][lv]
        tw, th = info["tile_w"], info["tile_h"]
        xy = np.array(r.tile_coords(lv))
        for tx, ty in xy[rng.choice(len(xy), min(20, len(xy)), replace=False)]:
            w = min(tw, info["width"] - tx * tw)
            h = min(th, info["height"] - ty * th)
            ds = r.level_downsamples[lv]
            ref = np.asarray(o.read_region((int(tx * tw * ds), int(ty * th * ds)), lv, (w, h)))[..., :3]
            got = r.read_tile(int(tx), int(ty), lv)[:h, :w]
            assert np.array_equal(got, ref), (lv, tx, ty)
    # read_region : fenêtres aléatoires au niveau 0 et 2, identiques là où OpenSlide est opaque
    for lv in (0, 2):
        ds = round(o.level_downsamples[lv])
        for _ in range(15):
            w, h = (int(v) for v in rng.integers(50, 1200, 2))
            x = int(rng.integers(0, o.dimensions[0] - w * ds)) // ds * ds
            y = int(rng.integers(0, o.dimensions[1] - h * ds)) // ds * ds
            got, ref = r.read_region((x, y), lv, (w, h)), np.asarray(o.read_region((x, y), lv, (w, h)))
            a = ref[..., 3] == 255
            assert np.array_equal(got[a], ref[..., :3][a]) and (got[~a] == 255).all()
    for nom in r.associated_images:
        try:
            ref = np.asarray(o.associated_images[nom].convert("RGB"))
        except openslide.OpenSlideError:
            continue   # la vignette 3DHISTECH déclare Rows/Columns inversés : OpenSlide la refuse
        assert np.array_equal(r.read_associated_image(nom), ref), nom


@pytest.mark.skipif(not FULL, reason="OMNISSIAH_TEST_DICOM_FULL absent")
def test_full_concatenation_vs_pydicom():
    pydicom = pytest.importorskip("pydicom")
    from PIL import Image
    r = omni.DicomReader(FULL)
    vol = []
    for f in glob.glob(f"{FULL}/*.dcm"):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if d.ImageType[2] == "VOLUME":
            vol.append((f, int(d.TotalPixelMatrixColumns), int(d.get("ConcatenationFrameOffsetNumber", 0))))
    l0 = [v for v in vol if v[1] == r.dimensions[0]]
    assert len(l0) >= 2, "la série doit avoir un niveau 0 concaténé"
    tx_n = r.slide_info()["levels"][0]["tiles_x"]
    for f, _, off in l0:
        d = pydicom.dcmread(f)
        frames = list(pydicom.encaps.generate_frames(d.PixelData, number_of_frames=int(d.NumberOfFrames)))
        for k in rng.choice(len(frames), 15, replace=False):
            g = off + int(k)
            ref = np.asarray(Image.open(io.BytesIO(frames[k])).convert("RGB"))
            assert np.array_equal(r.read_tile(g % tx_n, g // tx_n, 0), ref), (f, k)


J2K = os.environ.get("OMNISSIAH_TEST_DICOM_J2K")


@pytest.mark.skipif(not J2K, reason="OMNISSIAH_TEST_DICOM_J2K absent")
def test_jpeg2000_vs_pydicom_imagecodecs():
    """Série DICOM en JPEG 2000 (1.2.840.10008.1.2.4.90 / .91), qu'OpenSlide 4 refuse en photométrie YBR :
    trames du niveau 0 comparées à pydicom + imagecodecs, à 1 niveau près. YBR_ICT / RGB : ≥ 99,99 % des pixels
    identiques (TCGA : 99,99997 %, rares ±1 entre l'openjpeg vendorisé et celui d'imagecodecs) ; YBR_FULL_422 :
    ~60 % identiques (conversion YCbCr calée sur l'arrondi d'OpenSlide, celle d'imagecodecs arrondit autrement)."""
    pydicom = pytest.importorskip("pydicom")
    imagecodecs = pytest.importorskip("imagecodecs")
    vol = []
    for f in glob.glob(f"{J2K}/*.dcm"):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if "VOLUME" in list(d.ImageType):
            vol.append((int(d.TotalPixelMatrixColumns), f))
    ds = pydicom.dcmread(max(vol)[1])
    assert str(ds.file_meta.TransferSyntaxUID).startswith("1.2.840.10008.1.2.4.9")
    ybr_full = str(ds.PhotometricInterpretation).startswith("YBR_FULL")
    frames = list(pydicom.encaps.generate_frames(ds.PixelData, number_of_frames=int(ds.NumberOfFrames)))
    r = omni.DicomReader(J2K)
    ntx = r.slide_info()["levels"][0]["tiles_x"]
    n, egaux = 0, 0
    for k in rng.choice(len(frames), min(30, len(frames)), replace=False):
        ref = imagecodecs.jpeg2k_decode(frames[k])
        got = r.read_tile(int(k % ntx), int(k // ntx), 0)[: ref.shape[0], : ref.shape[1]]
        d = np.abs(got.astype(int) - ref.astype(int))
        assert d.max() <= 1, k
        n, egaux = n + d.size, egaux + int((d == 0).sum())
    assert ybr_full or egaux / n >= 0.9999, egaux / n


@pytest.mark.skipif(not J2K, reason="OMNISSIAH_TEST_DICOM_J2K absent")
def test_jpeg2000_mislabelled_photometric(tmp_path):
    """YBR_FULL_422 frames labelled YBR_ICT, as in older TCGA conversions (OpenSlide issue 772):
    the subsampled chroma gives them away, so the pixels must not depend on the label."""
    pydicom = pytest.importorskip("pydicom")
    vol = []
    for f in glob.glob(f"{J2K}/*.dcm"):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if "VOLUME" in list(d.ImageType):
            vol.append((int(d.TotalPixelMatrixColumns), f))
    ds = pydicom.dcmread(min(vol)[1])
    if ds.PhotometricInterpretation != "YBR_FULL_422":
        pytest.skip("needs a YBR_FULL_422 series")
    out = []
    for label in ("YBR_FULL_422", "YBR_ICT"):
        ds.PhotometricInterpretation = label
        (tmp_path / label).mkdir()
        ds.save_as(tmp_path / label / "a.dcm")
        r = omni.DicomReader(str(tmp_path / label))
        out.append(r.read_region((0, 0), 0, r.dimensions))
    assert np.array_equal(*out)
