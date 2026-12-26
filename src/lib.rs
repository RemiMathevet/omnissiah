#![allow(clippy::useless_conversion)]

mod dicom;
mod mrxs_parser;
mod tiff;
mod tile_decoder;
mod wsi;

use std::path::PathBuf;
use std::sync::OnceLock;

use numpy::ndarray::{Array3, Array4};
use numpy::{IntoPyArray, PyArray3, PyArray4, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use turbojpeg::{Compressor, Image, PixelFormat, Subsamp};

use mrxs_parser::{parse_index, parse_slidedat, SlideInfo, TileIndex};
use tile_decoder::{rendre, TileDecoder};

#[pyclass]
struct MrxsReader {
    slide_info: SlideInfo,
    tile_index: TileIndex,
    decoder: TileDecoder,
    /// Niveaux dont au moins une tuile pointe vers un `Data*.dat` absent (lame tronquée).
    level_missing: Vec<bool>,
}

#[pymethods]
impl MrxsReader {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let mrxs_path = PathBuf::from(path);
        let slide_info =
            parse_slidedat(&mrxs_path).map_err(PyErr::new::<pyo3::exceptions::PyIOError, _>)?;
        let tile_index =
            parse_index(&slide_info).map_err(PyErr::new::<pyo3::exceptions::PyIOError, _>)?;
        let decoder = TileDecoder::new(&slide_info.data_file_paths);

        // Un niveau est amputé dès qu'UNE de ses tuiles pointe vers un fichier absent : les
        // scans multi-plans de focale étalent un niveau sur deux Data*.dat, en perdre un seul
        // suffit à trouer l'image.
        let level_missing: Vec<bool> = tile_index
            .levels
            .iter()
            .map(|lv| lv.values().any(|e| !decoder.has_file(e.fileno)))
            .collect();

        let total_tiles: usize = tile_index.levels.iter().map(|l| l.len()).sum();
        eprintln!(
            "[omnissiah] Opened {} — {} levels, {} total tiles indexed",
            path,
            slide_info.levels.len(),
            total_tiles
        );
        if !decoder.missing_files().is_empty() {
            let amputes: Vec<usize> = level_missing
                .iter()
                .enumerate()
                .filter(|(_, m)| **m)
                .map(|(i, _)| i)
                .collect();
            eprintln!(
                "[omnissiah] LAME TRONQUÉE — Data*.dat absents {:?}, niveaux indisponibles {:?} ; \
                 viser un mpp, pas un numéro de niveau",
                decoder.missing_files(),
                amputes
            );
        }

        Ok(Self {
            slide_info,
            tile_index,
            decoder,
            level_missing,
        })
    }

    /// Erreur explicite plutôt que des tuiles noires : un niveau amputé qui rendrait du noir
    /// produirait des embeddings « réussis » sur du vide.
    fn check_level(&self, level: usize) -> PyResult<()> {
        if level >= self.slide_info.levels.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Level {} out of range (max {})",
                level,
                self.slide_info.levels.len() - 1
            )));
        }
        if self.level_missing[level] {
            return Err(PyErr::new::<pyo3::exceptions::PyIOError, _>(format!(
                "Level {} indisponible : son Data*.dat a été supprimé (lame tronquée). \
                 Viser un mpp via level_downsamples, pas un numéro de niveau.",
                level
            )));
        }
        Ok(())
    }

    fn slide_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        let info = &self.slide_info;
        let l0 = &info.levels[0];

        dict.set_item("images_x", info.images_x)?;
        dict.set_item("images_y", info.images_y)?;
        dict.set_item("objective_magnification", info.objective_magnification)?;
        dict.set_item("mpp_x", l0.mpp_x)?;
        dict.set_item("mpp_y", l0.mpp_y)?;
        dict.set_item("tile_w", l0.tile_w)?;
        dict.set_item("tile_h", l0.tile_h)?;
        dict.set_item("level_count", info.levels.len())?;
        dict.set_item("missing_data_files", self.decoder.missing_files().to_vec())?;

        let levels_list: Vec<_> = info
            .levels
            .iter()
            .enumerate()
            .map(|(i, level)| {
                let d = PyDict::new_bound(py);
                d.set_item("level", i)?;
                d.set_item("available", !self.level_missing[i])?;
                d.set_item("width", level.width)?;
                d.set_item("height", level.height)?;
                d.set_item("tile_w", level.tile_w)?;
                d.set_item("tile_h", level.tile_h)?;
                d.set_item("tiles_x", level.tiles_x)?;
                d.set_item("tiles_y", level.tiles_y)?;
                d.set_item("downsample", level.downsample)?;
                d.set_item("mpp_x", level.mpp_x)?;
                d.set_item("mpp_y", level.mpp_y)?;
                Ok(d)
            })
            .collect::<PyResult<_>>()?;
        dict.set_item("levels", levels_list)?;

        Ok(dict)
    }

    fn read_tile<'py>(
        &self,
        py: Python<'py>,
        x: u32,
        y: u32,
        level: usize,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        self.check_level(level)?;

        let lvl = &self.slide_info.levels[level];

        let entry = self.tile_index.levels[level].get(&(x, y));
        match entry {
            Some(entry) => {
                let (pixels, w, h) = self
                    .decoder
                    .decode_tile(entry)
                    .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)?;
                let arr = Array3::from_shape_vec((h, w, 3), pixels).map_err(|e| {
                    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                        "Array shape error: {}",
                        e
                    ))
                })?;
                Ok(arr.into_pyarray_bound(py))
            }
            None => {
                let arr = Array3::zeros((lvl.tile_h as usize, lvl.tile_w as usize, 3));
                Ok(arr.into_pyarray_bound(py))
            }
        }
    }

    #[pyo3(signature = (coords, level, resize=None))]
    fn read_tiles_batch<'py>(
        &self,
        py: Python<'py>,
        coords: PyReadonlyArray2<i64>,
        level: usize,
        resize: Option<u32>,
    ) -> PyResult<Bound<'py, PyArray4<u8>>> {
        self.check_level(level)?;

        let coords = coords.as_array();
        let n = coords.shape()[0];
        if coords.shape()[1] != 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "coords must have shape (N, 2)",
            ));
        }

        let lvl = &self.slide_info.levels[level];
        let tile_w = lvl.tile_w;
        let tile_h = lvl.tile_h;

        let out_h = resize.unwrap_or(tile_h) as usize;
        let out_w = resize.unwrap_or(tile_w) as usize;
        let expected = out_h
            .checked_mul(out_w)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>("Tile size overflows memory bounds")
            })?;
        n.checked_mul(expected).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Batch output size overflows memory bounds",
            )
        })?;

        let entries: Vec<_> = (0..n)
            .map(|i| {
                let x = u32::try_from(coords[[i, 0]]).ok()?;
                let y = u32::try_from(coords[[i, 1]]).ok()?;
                self.tile_index.levels[level].get(&(x, y)).copied()
            })
            .collect();

        let decoded = py.allow_threads(|| {
            self.decoder
                .decode_tiles_batch(&entries, tile_w, tile_h, resize)
        });

        let mut result = Array4::zeros((n, out_h, out_w, 3));
        for (i, pixels) in decoded.into_iter().enumerate() {
            if pixels.len() == expected {
                if let Ok(arr) = Array3::from_shape_vec((out_h, out_w, 3), pixels) {
                    result
                        .slice_mut(numpy::ndarray::s![i, .., .., ..])
                        .assign(&arr);
                }
            }
        }

        Ok(result.into_pyarray_bound(py))
    }

    #[getter]
    fn properties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        let info = &self.slide_info;
        let l0 = &info.levels[0];

        dict.set_item("openslide.mpp-x", l0.mpp_x)?;
        dict.set_item("openslide.mpp-y", l0.mpp_y)?;
        dict.set_item("openslide.objective-power", info.objective_magnification)?;
        dict.set_item("openslide.level-count", info.levels.len())?;
        dict.set_item("openslide.vendor", "mirax")?;

        for (i, level) in info.levels.iter().enumerate() {
            dict.set_item(format!("openslide.level[{}].width", i), level.width)?;
            dict.set_item(format!("openslide.level[{}].height", i), level.height)?;
            dict.set_item(
                format!("openslide.level[{}].downsample", i),
                level.downsample,
            )?;
            dict.set_item(format!("openslide.level[{}].tile-width", i), level.tile_w)?;
            dict.set_item(format!("openslide.level[{}].tile-height", i), level.tile_h)?;
        }

        dict.set_item("mirax.GENERAL.SLIDE_ID", &info.slide_id)?;
        dict.set_item("mirax.GENERAL.IMAGENUMBER_X", info.images_x)?;
        dict.set_item("mirax.GENERAL.IMAGENUMBER_Y", info.images_y)?;
        dict.set_item(
            "mirax.GENERAL.OBJECTIVE_MAGNIFICATION",
            info.objective_magnification,
        )?;

        Ok(dict)
    }

    #[getter]
    fn level_count(&self) -> usize {
        self.slide_info.levels.len()
    }

    #[getter]
    fn dimensions(&self) -> (u64, u64) {
        let l0 = &self.slide_info.levels[0];
        (l0.width, l0.height)
    }

    #[getter]
    fn level_downsamples(&self) -> Vec<f64> {
        self.slide_info
            .levels
            .iter()
            .map(|l| l.downsample)
            .collect()
    }

    fn level_dimensions(&self, level: usize) -> PyResult<(u64, u64)> {
        if level >= self.slide_info.levels.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Level {} out of range (max {})",
                level,
                self.slide_info.levels.len() - 1
            )));
        }
        let lvl = &self.slide_info.levels[level];
        Ok((lvl.width, lvl.height))
    }

    #[getter]
    fn associated_images(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tile_index.associated_images.keys().cloned().collect();
        names.sort();
        names
    }

    fn read_associated_image<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let entry = self.tile_index.associated_images.get(name).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyKeyError, _>(format!(
                "No associated image '{}'. Available: {:?}",
                name,
                self.tile_index.associated_images.keys().collect::<Vec<_>>()
            ))
        })?;

        let (pixels, w, h) = self
            .decoder
            .decode_tile(entry)
            .map_err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>)?;
        let arr = Array3::from_shape_vec((h, w, 3), pixels).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Array shape error: {}", e))
        })?;
        Ok(arr.into_pyarray_bound(py))
    }

    fn tile_count(&self, level: usize) -> PyResult<usize> {
        if level >= self.tile_index.levels.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Level out of range",
            ));
        }
        Ok(self.tile_index.levels[level].len())
    }

    fn tile_coords(&self, level: usize) -> PyResult<Vec<(u32, u32)>> {
        if level >= self.tile_index.levels.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Level out of range",
            ));
        }
        let mut coords: Vec<_> = self.tile_index.levels[level].keys().copied().collect();
        coords.sort();
        Ok(coords)
    }
}

/// Encodeur JPEG baseline : qualité, 4:2:2 (YBR_FULL_422 en DICOM), Huffman optimisé ou non.
pub(crate) fn jpeg(
    buf: &[u8],
    w: usize,
    h: usize,
    quality: i32,
    optimize: bool,
) -> Result<Vec<u8>, String> {
    let mut c = Compressor::new().map_err(|e| e.to_string())?;
    c.set_quality(quality).map_err(|e| e.to_string())?;
    c.set_subsamp(Subsamp::Sub2x1).map_err(|e| e.to_string())?;
    c.set_optimize(optimize).map_err(|e| e.to_string())?;
    let img = Image {
        pixels: buf,
        width: w,
        pitch: w * 3,
        height: h,
        format: PixelFormat::RGB,
    };
    c.compress_to_vec(img).map_err(|e| e.to_string())
}

/// Une fenêtre `ow` x `oh` dont le coin est (x0, y0) en pixels du niveau, recopiée depuis une
/// grille de tuiles source `tw` x `th` (`source(tx, ty)` = pixels RGB décodés, largeur, hauteur) :
/// FOND BLANC (ce qu'OpenSlide rend pour le non numérisé) et blanc au-delà de (end_x, end_y) — la
/// zone utile. `None` si aucune tuile source ne la touche. Commun à tous les formats.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_grid(
    x0: i64,
    y0: i64,
    ow: usize,
    oh: usize,
    end_x: i64,
    end_y: i64,
    tw: i64,
    th: i64,
    source: impl Fn(u32, u32) -> Option<(Vec<u8>, usize, usize)> + Sync,
) -> Option<Vec<u8>> {
    if ow == 0 || oh == 0 || tw <= 0 || th <= 0 {
        return None;
    }
    let out_len = ow.checked_mul(oh)?.checked_mul(3)?;
    let ow_i64 = i64::try_from(ow).ok()?;
    let oh_i64 = i64::try_from(oh).ok()?;
    let (x1, y1) = (
        x0.saturating_add(ow_i64).min(end_x),
        y0.saturating_add(oh_i64).min(end_y),
    );
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    // tuiles touchées, décodées en parallèle (rayon ; imbriqué sans souci dans encode_grid)
    let ty0 = y0.div_euclid(th).max(0);
    let ty1 = (y1 - 1).div_euclid(th).min(u32::MAX as i64);
    let tx0 = x0.div_euclid(tw).max(0);
    let tx1 = (x1 - 1).div_euclid(tw).min(u32::MAX as i64);
    if tx0 > tx1 || ty0 > ty1 {
        return None;
    }
    let liste: Vec<(i64, i64)> = (ty0..=ty1)
        .flat_map(|ty| (tx0..=tx1).map(move |tx| (tx, ty)))
        .collect();
    // chaque tuile est recopiée dès son décodage, par le même fil : son tampon reste dans le cache du
    // processeur et resert aussitôt. Sortie allouée à la première tuile trouvée.
    let sortie: OnceLock<Sortie> = OnceLock::new();
    liste.par_iter().for_each(|&(tx, ty)| {
        let Some((px, w, h)) = source(tx as u32, ty as u32) else {
            return;
        };
        if w.checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .is_none_or(|need| px.len() < need)
        {
            rendre(px);
            return;
        }
        let s = sortie.get_or_init(|| Sortie::blanche(out_len));
        // intersection de la tuile source avec la tuile de sortie et la zone utile ; bornée à la CASE
        // tw x th : deux tuiles n'écrivent jamais les mêmes octets
        let (Some(ax), Some(ay)) = (tx.checked_mul(tw), ty.checked_mul(th)) else {
            rendre(px);
            return;
        };
        let (cx0, cy0) = (ax.max(x0), ay.max(y0));
        let w_cap = i64::try_from(w).unwrap_or(i64::MAX).min(tw);
        let h_cap = i64::try_from(h).unwrap_or(i64::MAX).min(th);
        let (cx1, cy1) = (
            ax.saturating_add(w_cap).min(x1),
            ay.saturating_add(h_cap).min(y1),
        );
        if cx1 > cx0 && cy1 > cy0 {
            let n = ((cx1 - cx0) * 3) as usize;
            for yy in cy0..cy1 {
                let src = (((yy - ay) as usize) * w + (cx0 - ax) as usize) * 3;
                let dst = (((yy - y0) as usize) * ow + (cx0 - x0) as usize) * 3;
                s.ecrire(dst, &px[src..src + n]);
            }
        }
        rendre(px);
    });
    sortie.into_inner().map(Sortie::into_vec)
}

/// Fenêtre de sortie écrite par plusieurs fils à la fois, chacun dans les cases de ses tuiles.
/// Stockée en parties brutes plutôt qu'un `Vec` + `*mut u8` côte à côte : déplacer le `Vec`
/// invaliderait le pointeur brut sous Stacked Borrows.
struct Sortie {
    p: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: le tampon n'est ni lu ni redimensionné avant la fin des écritures (`into_inner` après
// `for_each`), et `assemble_grid` ne donne à deux fils que des plages disjointes.
unsafe impl Send for Sortie {}
unsafe impl Sync for Sortie {}

impl Drop for Sortie {
    fn drop(&mut self) {
        // SAFETY: `p`, `len`, `cap` viennent d'un `Vec<u8>` via `ManuallyDrop` et personne n'y
        // accède plus au moment du drop.
        unsafe { drop(Vec::from_raw_parts(self.p, self.len, self.cap)) }
    }
}

impl Sortie {
    fn blanche(n: usize) -> Self {
        let mut v = std::mem::ManuallyDrop::new(vec![255u8; n]);
        Self {
            p: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
        }
    }
    fn ecrire(&self, dst: usize, src: &[u8]) {
        assert!(dst
            .checked_add(src.len())
            .is_some_and(|end| end <= self.len));
        // SAFETY: plage dans les bornes (assert) et disjointe des autres écritures (cf. ci-dessus)
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.p.add(dst), src.len()) }
    }
    fn into_vec(self) -> Vec<u8> {
        let me = std::mem::ManuallyDrop::new(self);
        // SAFETY: reprend la propriété unique du tampon sans exécuter `Drop` sur `me`.
        unsafe { Vec::from_raw_parts(me.p, me.len, me.cap) }
    }
}

/// Grille `ncols` x `nrows` de tuiles `tile` x `tile` encodées en JPEG baseline 4:2:2, en parallèle ;
/// les tuiles vides (`assemble` rend `None`) partagent UNE tuile blanche encodée.
pub(crate) fn encode_grid(
    ncols: usize,
    nrows: usize,
    tile: usize,
    quality: i32,
    optimize: bool,
    assemble: impl Fn(i64, i64) -> Option<Vec<u8>> + Sync,
) -> Result<Vec<Vec<u8>>, String> {
    if tile == 0 {
        return Err("tile size must be > 0".into());
    }
    let total = ncols
        .checked_mul(nrows)
        .ok_or_else(|| "encode_grid dimensions overflow".to_string())?;
    if total == 0 {
        return Ok(Vec::new());
    }
    let blanc_len = tile
        .checked_mul(tile)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "tile buffer size overflow".to_string())?;
    let blanc = jpeg(&vec![255u8; blanc_len], tile, tile, quality, optimize)?;
    (0..total)
        .into_par_iter()
        .map(|k| match assemble((k % ncols) as i64, (k / ncols) as i64) {
            Some(b) => jpeg(&b, tile, tile, quality, optimize),
            None => Ok(blanc.clone()),
        })
        .collect()
}

impl MrxsReader {
    fn assemble(
        &self,
        level: usize,
        x0: i64,
        y0: i64,
        t: usize,
        end_x: i64,
        end_y: i64,
    ) -> Option<Vec<u8>> {
        let lvl = &self.slide_info.levels[level];
        assemble_grid(
            x0,
            y0,
            t,
            t,
            end_x,
            end_y,
            lvl.tile_w as i64,
            lvl.tile_h as i64,
            |tx, ty| {
                self.tile_index.levels[level]
                    .get(&(tx, ty))
                    .and_then(|e| self.decoder.decode_tile(e).ok())
            },
        )
    }
}

#[pymethods]
impl MrxsReader {
    /// Grille `ncols` x `nrows` de tuiles `tile` x `tile` du niveau `level`, coin (x0, y0) en
    /// pixels du niveau, encodées en JPEG baseline 4:2:2 (ordre ligne par ligne). Tout en Rust,
    /// en parallèle (rayon), sans le GIL : lecture, assemblage, fond blanc, encodage. Les tuiles
    /// vides partagent UNE tuile blanche encodée. Fait pour le convertisseur MIRAX -> DICOM.
    #[pyo3(signature = (level, x0, y0, ncols, nrows, tile=1024, quality=80, optimize=true,
                        end_x=i64::MAX, end_y=i64::MAX))]
    #[allow(clippy::too_many_arguments)]
    fn encode_tiles<'py>(
        &self,
        py: Python<'py>,
        level: usize,
        x0: i64,
        y0: i64,
        ncols: usize,
        nrows: usize,
        tile: usize,
        quality: i32,
        optimize: bool,
        end_x: i64,
        end_y: i64,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        self.check_level(level)?;
        let tile_i64 = i64::try_from(tile).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>("tile size overflows i64")
        })?;
        let err = |e: String| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e);
        let out = py.allow_threads(|| {
            encode_grid(ncols, nrows, tile, quality, optimize, |c, r| {
                self.assemble(
                    level,
                    x0.saturating_add(c.saturating_mul(tile_i64)),
                    y0.saturating_add(r.saturating_mul(tile_i64)),
                    tile,
                    end_x,
                    end_y,
                )
            })
        });
        Ok(out
            .map_err(err)?
            .iter()
            .map(|v| PyBytes::new_bound(py, v))
            .collect())
    }
}

#[pymethods]
impl MrxsReader {
    /// Comme OpenSlide : fenêtre `size` = (w, h) du niveau `level`, coin `location` = (x, y) en
    /// coordonnées du NIVEAU 0 (ramenées au niveau par division entière par son sous-échantillonnage).
    /// Tableau (h, w, 3) RGB, BLANC hors des tuiles numérisées (pas de canal alpha).
    fn read_region<'py>(
        &self,
        py: Python<'py>,
        location: (i64, i64),
        level: usize,
        size: (usize, usize),
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        self.check_level(level)?;
        let ds = self.slide_info.levels[level].downsample;
        let (x, y) = (
            (location.0 as f64 / ds).floor() as i64,
            (location.1 as f64 / ds).floor() as i64,
        );
        let (w, h) = size;
        let out_bytes = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "Region size overflows memory bounds",
                )
            })?;
        let px = py.allow_threads(|| {
            let lvl = &self.slide_info.levels[level];
            assemble_grid(
                x,
                y,
                w,
                h,
                i64::MAX,
                i64::MAX,
                lvl.tile_w as i64,
                lvl.tile_h as i64,
                |tx, ty| {
                    self.tile_index.levels[level]
                        .get(&(tx, ty))
                        .and_then(|e| self.decoder.decode_tile(e).ok())
                },
            )
        });
        let px = px.unwrap_or_else(|| vec![255u8; out_bytes]);
        Ok(Array3::from_shape_vec((h, w, 3), px)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?
            .into_pyarray_bound(py))
    }
}

#[pymodule]
fn omnissiah(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MrxsReader>()?;
    m.add_class::<wsi::WsiReader>()?;
    m.add("DicomReader", m.getattr("WsiReader")?)?; // alias v2.1 initiale
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemble_grid_stitches_tiles_with_white_background() {
        let out = assemble_grid(2, 1, 6, 4, 7, 5, 4, 4, |tx, ty| match (tx, ty) {
            (0, 0) => Some((vec![10u8; 4 * 4 * 3], 4, 4)),
            (1, 0) => Some((vec![20u8; 4 * 4 * 3], 4, 4)),
            _ => None,
        })
        .expect("should produce assembled pixels");
        assert_eq!(out.len(), 6 * 4 * 3);
        // x=2..4 -> tile (0,0) value 10; x=4..7 (clamped at end_x=7 -> col 4) -> tile (1,0) value 20; col 5 -> white
        assert_eq!(&out[0..3], &[10, 10, 10]);
        assert_eq!(&out[2 * 3..3 * 3], &[20, 20, 20]);
        assert_eq!(&out[5 * 3..6 * 3], &[255, 255, 255]);
        // y=4 (row 3 in output) is beyond tile (0,0) height 4 -> white
        assert_eq!(&out[3 * 6 * 3..3 * 6 * 3 + 3], &[255, 255, 255]);
    }

    #[test]
    fn assemble_grid_does_not_wrap_large_coords_to_tile_zero() {
        let huge_x = (u32::MAX as i64 + 1) * 256;
        let called = std::sync::atomic::AtomicBool::new(false);
        let out = assemble_grid(huge_x, 0, 16, 16, i64::MAX, i64::MAX, 256, 256, |tx, ty| {
            called.store(true, std::sync::atomic::Ordering::Relaxed);
            if tx == 0 && ty == 0 {
                Some((vec![42u8; 256 * 256 * 3], 256, 256))
            } else {
                None
            }
        });
        assert!(out.is_none());
        assert!(!called.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn assemble_grid_handles_edge_and_corrupt_inputs() {
        assert!(assemble_grid(0, 0, 0, 10, 100, 100, 16, 16, |_, _| None).is_none());
        assert!(assemble_grid(0, 0, 10, 10, 100, 100, 0, 16, |_, _| None).is_none());
        assert!(assemble_grid(-100, -100, 10, 10, 100, 100, 16, 16, |_, _| {
            panic!("negative tile coordinates must not be queried")
        })
        .is_none());
        assert!(assemble_grid(0, 0, usize::MAX, 2, 100, 100, 16, 16, |_, _| None).is_none());
        // Short buffer from corrupt source must be ignored without panicking
        let out = assemble_grid(0, 0, 4, 4, 16, 16, 4, 4, |_, _| Some((vec![1u8; 3], 4, 4)));
        assert!(out.is_none());
    }

    #[test]
    fn encode_grid_validates_dimensions_and_encodes() {
        assert!(encode_grid(1, 1, 0, 80, false, |_, _| None).is_err());
        assert!(encode_grid(usize::MAX, 2, 8, 80, false, |_, _| None).is_err());
        assert!(encode_grid(1, 1, usize::MAX, 80, false, |_, _| None).is_err());
        assert_eq!(
            encode_grid(0, 3, 8, 80, false, |_, _| None).unwrap().len(),
            0
        );
        assert_eq!(
            encode_grid(3, 0, 8, 80, false, |_, _| None).unwrap().len(),
            0
        );

        let tiles = encode_grid(2, 1, 16, 80, false, |c, _| {
            if c == 0 {
                Some(vec![128u8; 16 * 16 * 3])
            } else {
                None
            }
        })
        .unwrap();
        assert_eq!(tiles.len(), 2);
        let (_, w0, h0) = tile_decoder::decode_jpeg(&tiles[0]).unwrap();
        let (_, w1, h1) = tile_decoder::decode_jpeg(&tiles[1]).unwrap();
        assert_eq!((w0, h0), (16, 16));
        assert_eq!((w1, h1), (16, 16));
    }
}
