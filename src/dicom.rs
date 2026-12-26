//! Lecteur DICOM VL Whole Slide Microscopy (série = un dossier de .dcm).
//!
//! Analyseur minimal en VR explicite little endian, sans dépendance : on ne lit que les balises
//! utiles (type d'image, matrices, tuiles, espacement, organisation, concaténation, positions par
//! trame), puis l'index des fragments JPEG du Pixel Data encapsulé. Les trames restent dans les
//! fichiers projetés en mémoire et sont décodées par turbojpeg, comme les tuiles MIRAX.
//!
//! Pris en charge : TILED_FULL et TILED_SPARSE, niveaux concaténés sur plusieurs fichiers (ce
//! qu'OpenSlide 4.0.0 refuse), table d'offsets étendue, table de base, ou un fragment par trame ;
//! images associées LABEL / OVERVIEW / THUMBNAIL.
// Codecs : JPEG baseline (1.2.840.10008.1.2.4.50) et JPEG 2000 (4.90 / 4.91 : ~30 % des DICOM TCGA de
// l'IDC, décodés par le même chemin openjpeg que le JPEG 2000 Aperio des SVS).
// ponytail: un plan focal, un chemin optique ; JPEG-LS / non compressé à ajouter quand une lame réelle
// l'exige (images associées non compressées des séries TCGA : ignorées).

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use rayon::prelude::*;

use crate::tiff::decode_j2k;
use crate::tile_decoder::decode_jpeg;
use crate::wsi::{Backend, Geom, Rgb};

const UNDEF: u32 = 0xFFFF_FFFF;
const JPEG_BASELINE: &str = "1.2.840.10008.1.2.4.50";
const JPEG_2000: [&str; 2] = ["1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91"];

const T_TS: u32 = 0x0002_0010;
const T_PHOTOMETRIC: u32 = 0x0028_0004;
const T_IMAGE_TYPE: u32 = 0x0008_0008;
const T_MANUFACTURER: u32 = 0x0008_0070;
const T_SERIES: u32 = 0x0020_000E;
const T_CONCAT_OFFSET: u32 = 0x0020_9228;
const T_DIM_ORG: u32 = 0x0020_9311;
const T_FRAMES: u32 = 0x0028_0008;
const T_ROWS: u32 = 0x0028_0010;
const T_COLS: u32 = 0x0028_0011;
const T_SPACING: u32 = 0x0028_0030;
const T_TOTAL_COLS: u32 = 0x0048_0006;
const T_TOTAL_ROWS: u32 = 0x0048_0007;
const T_POS_COL: u32 = 0x0048_021E;
const T_POS_ROW: u32 = 0x0048_021F;
const T_EOT: u32 = 0x7FE0_0001;
const T_EOT_LEN: u32 = 0x7FE0_0002;
const T_PIXEL: u32 = 0x7FE0_0010;

const WANT: &[u32] = &[
    T_TS,
    T_PHOTOMETRIC,
    T_IMAGE_TYPE,
    T_MANUFACTURER,
    T_SERIES,
    T_CONCAT_OFFSET,
    T_DIM_ORG,
    T_FRAMES,
    T_ROWS,
    T_COLS,
    T_SPACING,
    T_TOTAL_COLS,
    T_TOTAL_ROWS,
    T_POS_COL,
    T_POS_ROW,
    T_EOT,
    T_EOT_LEN,
];

fn u16le(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}
fn u32le(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}

/// Valeurs brutes des balises utiles, TOUTES les occurrences dans l'ordre (les positions par
/// trame du TILED_SPARSE en ont une par trame) ; position du Pixel Data.
#[derive(Default)]
struct Meta {
    vals: HashMap<u32, Vec<Vec<u8>>>,
    pixel: Option<usize>,
}

impl Meta {
    fn raw(&self, tag: u32) -> Option<&[u8]> {
        self.vals
            .get(&tag)
            .and_then(|v| v.first())
            .map(|v| v.as_slice())
    }
    fn text(&self, tag: u32) -> Option<String> {
        self.raw(tag).map(|v| {
            String::from_utf8_lossy(v)
                .trim_end_matches(['\0', ' '])
                .trim()
                .to_string()
        })
    }
    /// US / UL binaires (la longueur dit lequel).
    fn uint(&self, tag: u32) -> Option<u64> {
        let v = self.raw(tag)?;
        match v.len() {
            2 => Some(u16le(v, 0) as u64),
            4 => Some(u32le(v, 0) as u64),
            _ => None,
        }
    }
    /// IS : entier écrit en texte (« 5995 » fait 4 octets, comme un UL : ne pas confondre).
    fn int_text(&self, tag: u32) -> Option<u64> {
        self.text(tag)?.parse().ok()
    }
}

fn long_vr(vr: &[u8]) -> bool {
    matches!(
        vr,
        b"OB"
            | b"OD"
            | b"OF"
            | b"OL"
            | b"OV"
            | b"OW"
            | b"SQ"
            | b"SV"
            | b"UC"
            | b"UN"
            | b"UR"
            | b"UT"
            | b"UV"
    )
}

const MAX_SQ_DEPTH: usize = 64;

/// Éléments de `p` à `end` ; s'arrête sur un délimiteur d'item / de séquence (rend la position
/// après lui) ou sur le Pixel Data (mémorisé, l'analyse s'arrête là).
fn parse(b: &[u8], mut p: usize, end: usize, m: &mut Meta, depth: usize) -> Result<usize, String> {
    if depth > MAX_SQ_DEPTH {
        return Err("séquences DICOM trop imbriquées".into());
    }
    let end = end.min(b.len());
    while p + 8 <= end && m.pixel.is_none() {
        let (g, e) = (u16le(b, p), u16le(b, p + 2));
        if g == 0xFFFE {
            if e == 0xE00D || e == 0xE0DD {
                return Ok(p + 8);
            }
            return Err(format!("item inattendu à l'octet {p}"));
        }
        let tag = ((g as u32) << 16) | e as u32;
        let vr = &b[p + 4..p + 6];
        let (len, hdr) = if long_vr(vr) {
            if p + 12 > end {
                return Err(format!("en-tête ({:04X},{:04X}) tronqué", g, e));
            }
            (u32le(b, p + 8), 12)
        } else {
            (u16le(b, p + 6) as u32, 8)
        };
        let v0 = p + hdr;
        if tag == T_PIXEL {
            if len != UNDEF {
                return Err("Pixel Data non encapsulé : seul le JPEG est pris en charge".into());
            }
            m.pixel = Some(v0);
            return Ok(v0);
        }
        if vr == b"SQ" {
            let stop = if len == UNDEF {
                end
            } else {
                v0.checked_add(len as usize)
                    .filter(|&s| s <= end)
                    .ok_or_else(|| format!("séquence ({:04X},{:04X}) tronquée", g, e))?
            };
            p = parse_items(b, v0, stop, m, depth + 1)?;
            if len != UNDEF {
                p = stop;
            }
            continue;
        }
        if len == UNDEF {
            return Err(format!(
                "longueur indéfinie hors séquence pour ({:04X},{:04X})",
                g, e
            ));
        }
        let v1 = v0
            .checked_add(len as usize)
            .filter(|&v| v <= end)
            .ok_or_else(|| format!("élément ({:04X},{:04X}) tronqué", g, e))?;
        if WANT.contains(&tag) {
            m.vals.entry(tag).or_default().push(b[v0..v1].to_vec());
        }
        p = v1;
    }
    Ok(p)
}

fn parse_items(
    b: &[u8],
    mut p: usize,
    stop: usize,
    m: &mut Meta,
    depth: usize,
) -> Result<usize, String> {
    let stop = stop.min(b.len());
    while p + 8 <= stop && m.pixel.is_none() {
        let (g, e, len) = (u16le(b, p), u16le(b, p + 2), u32le(b, p + 4));
        if g != 0xFFFE {
            return Err(format!("item attendu à l'octet {p}"));
        }
        if e == 0xE0DD {
            return Ok(p + 8);
        }
        if e != 0xE000 {
            return Err(format!(
                "délimiteur inattendu ({g:04X},{e:04X}) à l'octet {p}"
            ));
        }
        let s = p + 8;
        let next = if len == UNDEF {
            parse(b, s, stop, m, depth)?
        } else {
            let item_end = s
                .checked_add(len as usize)
                .filter(|&e| e <= stop)
                .ok_or_else(|| format!("item tronqué à l'octet {p}"))?;
            parse(b, s, item_end, m, depth)?.max(item_end)
        };
        if next <= p {
            return Err(format!("item sans progression à l'octet {p}"));
        }
        p = next;
    }
    Ok(p)
}

/// Une trame = un ou plusieurs fragments (offset, longueur) dans le fichier `file`.
#[derive(Clone)]
struct Frame {
    file: usize,
    frags: Vec<(usize, usize)>,
}

/// Codec des trames d'un fichier. `J2k(true)` : composantes YCbCr sans transformée dans le flux
/// (photométrie YBR_FULL / YBR_FULL_422, les TCGA convertis depuis l'Aperio 33003), converties par
/// les tables d'OpenSlide ; `J2k(false)` : RGB, ou YBR_ICT / YBR_RCT dont openjpeg inverse lui-même
/// la transformée.
#[derive(Clone, Copy)]
enum Codec {
    Jpeg,
    J2k(bool),
}

fn codec(m: &Meta) -> Result<Codec, String> {
    let ts = m.text(T_TS).unwrap_or_default();
    if ts == JPEG_BASELINE {
        return Ok(Codec::Jpeg);
    }
    if JPEG_2000.contains(&ts.as_str()) {
        let ph = m.text(T_PHOTOMETRIC).unwrap_or_default();
        return Ok(Codec::J2k(ph.starts_with("YBR_FULL")));
    }
    Err(format!(
        "syntaxe de transfert {ts} non prise en charge (JPEG baseline et JPEG 2000 seulement)"
    ))
}

/// Fragments du Pixel Data encapsulé, regroupés par trame.
fn frames_of(b: &[u8], m: &Meta, file: usize, n: usize) -> Result<Vec<Frame>, String> {
    let mut p = m.pixel.ok_or("pas de Pixel Data")?;
    if p.checked_add(8).is_none_or(|e| e > b.len()) {
        return Err("Pixel Data tronqué".into());
    }
    if u16le(b, p) != 0xFFFE || u16le(b, p + 2) != 0xE000 {
        return Err("table d'offsets de base absente".into());
    }
    let bot_len = u32le(b, p + 4) as usize;
    let base = p
        .checked_add(8)
        .and_then(|s| s.checked_add(bot_len))
        .filter(|&e| e <= b.len())
        .ok_or("table d'offsets de base tronquée")?;
    let bot: Vec<usize> = (0..bot_len / 4)
        .map(|i| u32le(b, p + 8 + 4 * i) as usize)
        .collect();
    p = base;
    let mut frags = Vec::new();
    while p + 8 <= b.len() {
        let (e, len) = (u16le(b, p + 2), u32le(b, p + 4) as usize);
        if u16le(b, p) != 0xFFFE || e == 0xE0DD {
            break;
        }
        let data_start = p + 8;
        let next = data_start
            .checked_add(len)
            .filter(|&end| end <= b.len())
            .ok_or("fragment Pixel Data tronqué")?;
        frags.push((p, data_start, len)); // (position de l'item, données, longueur)
        p = next;
    }
    let un = |(_, d, l): (usize, usize, usize)| Frame {
        file,
        frags: vec![(d, l)],
    };
    if let (Some(off), Some(lens)) = (m.raw(T_EOT), m.raw(T_EOT_LEN)) {
        let need = n.checked_mul(8).ok_or("nombre de trames hors limites")?;
        if off.len() < need || lens.len() < need {
            return Err("table d'offsets étendue tronquée".into());
        }
        let rd = |v: &[u8], i: usize| -> Result<usize, String> {
            let val = u64::from_le_bytes(v[8 * i..8 * i + 8].try_into().unwrap());
            usize::try_from(val).map_err(|_| "offset étendu hors limites".to_string())
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let start = base
                .checked_add(rd(off, i)?)
                .and_then(|s| s.checked_add(8))
                .ok_or("offset de trame hors limites")?;
            let len = rd(lens, i)?;
            let end = start
                .checked_add(len)
                .ok_or("longueur de trame hors limites")?;
            if end > b.len() {
                return Err("trame hors du fichier".into());
            }
            out.push(Frame {
                file,
                frags: vec![(start, len)],
            });
        }
        return Ok(out);
    }
    if frags.len() == n {
        return Ok(frags.into_iter().map(un).collect());
    }
    if bot.len() == n {
        // une trame = les fragments entre son offset et celui de la suivante
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = base.checked_add(bot[i]).ok_or("offset BOT hors limites")?;
            let z = match bot.get(i + 1) {
                Some(&o) => base.checked_add(o).ok_or("offset BOT hors limites")?,
                None => usize::MAX,
            };
            out.push(Frame {
                file,
                frags: frags
                    .iter()
                    .filter(|f| f.0 >= a && f.0 < z)
                    .map(|f| (f.1, f.2))
                    .collect(),
            });
        }
        return Ok(out);
    }
    Err(format!(
        "{} fragments pour {} trames, sans table d'offsets",
        frags.len(),
        n
    ))
}

struct Fichier {
    mmap: Mmap,
    meta: Meta,
}

fn ouvrir(path: &Path) -> Option<Fichier> {
    let mmap = unsafe { Mmap::map(&File::open(path).ok()?).ok()? };
    if mmap.len() < 144 || &mmap[128..132] != b"DICM" {
        return None;
    }
    let mut meta = Meta::default();
    let meta_end = 144usize.checked_add(u32le(&mmap, 140) as usize)?; // (0002,0000) UL
    if meta_end > mmap.len() {
        return None;
    }
    parse(&mmap, 132, meta_end, &mut meta, 0).ok()?;
    let ts = meta.text(T_TS).unwrap_or_default();
    if ts == "1.2.840.10008.1.2" || ts == "1.2.840.10008.1.2.2" {
        return None; // ponytail: VR implicite / big endian non gérés, absents des WSI réelles
    }
    parse(&mmap, meta_end, mmap.len(), &mut meta, 0).ok()?;
    Some(Fichier { mmap, meta })
}

pub(crate) struct DicomSlide {
    fichiers: Vec<Fichier>,
    geoms: Vec<Geom>,
    tiles: Vec<Vec<Option<Frame>>>, // par niveau, ligne par ligne
    associated: HashMap<String, Frame>,
    manufacturer: String,
    codecs: Vec<Codec>, // par fichier
}

impl DicomSlide {
    /// `path` = un dossier de série, ou un .dcm (on prend sa série dans son dossier).
    pub fn open(p: &Path) -> Result<Self, String> {
        let dir = if p.is_dir() {
            p.to_path_buf()
        } else {
            match p.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
                _ => PathBuf::from("."),
            }
        };
        let mut chemins: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|c| c.is_file())
            .collect();
        chemins.sort();
        let tous: Vec<(PathBuf, Fichier)> = chemins
            .into_par_iter()
            .filter_map(|c| ouvrir(&c).map(|f| (c, f)))
            .collect();
        if tous.is_empty() {
            return Err("aucun DICOM lisible".into());
        }
        // série : celle du fichier donné, sinon celle de la plus grande image
        let serie = if p.is_file() {
            tous.iter()
                .find(|(c, _)| c == p || c.file_name() == p.file_name())
                .and_then(|(_, f)| f.meta.text(T_SERIES))
        } else {
            tous.iter()
                .max_by_key(|(_, f)| f.meta.uint(T_TOTAL_COLS).unwrap_or(0))
                .and_then(|(_, f)| f.meta.text(T_SERIES))
        };
        let fichiers: Vec<Fichier> = tous
            .into_iter()
            .filter(|(_, f)| f.meta.text(T_SERIES) == serie)
            .map(|(_, f)| f)
            .collect();
        let (mut niv, associated) = construire(&fichiers)?;
        niv.sort_by_key(|(g, _)| std::cmp::Reverse(g.width));
        let manufacturer = fichiers
            .iter()
            .find_map(|f| f.meta.text(T_MANUFACTURER))
            .unwrap_or_default();
        let (geoms, tiles) = niv.into_iter().unzip();
        // fichiers à codec non pris en charge : écartés par construire(), jamais décodés
        let codecs = fichiers
            .iter()
            .map(|f| codec(&f.meta).unwrap_or(Codec::Jpeg))
            .collect();
        Ok(Self {
            fichiers,
            geoms,
            tiles,
            associated,
            manufacturer,
            codecs,
        })
    }

    fn decoder(&self, f: &Frame) -> Result<Rgb, String> {
        let b = self.bytes(f);
        match self.codecs[f.file] {
            Codec::Jpeg => decode_jpeg(&b),
            Codec::J2k(ycbcr) => decode_j2k(&b, ycbcr),
        }
    }

    fn bytes(&self, f: &Frame) -> Cow<'_, [u8]> {
        let m = &self.fichiers[f.file].mmap;
        match f.frags.as_slice() {
            [(o, l)] => Cow::Borrowed(&m[*o..*o + *l]),
            fs => Cow::Owned(
                fs.iter()
                    .flat_map(|(o, l)| m[*o..*o + *l].iter().copied())
                    .collect(),
            ),
        }
    }

    fn frame(&self, level: usize, tx: u32, ty: u32) -> Option<&Frame> {
        let g = &self.geoms[level];
        if tx >= g.tiles_x() || ty >= g.tiles_y() {
            return None;
        }
        let idx = (ty as usize)
            .checked_mul(g.tiles_x() as usize)?
            .checked_add(tx as usize)?;
        self.tiles[level].get(idx)?.as_ref()
    }
}

impl Backend for DicomSlide {
    fn vendor(&self) -> &'static str {
        "dicom"
    }
    fn levels(&self) -> &[Geom] {
        &self.geoms
    }
    fn tile(&self, level: usize, tx: u32, ty: u32) -> Option<Result<Rgb, String>> {
        self.frame(level, tx, ty).map(|f| self.decoder(f))
    }
    fn tile_exists(&self, level: usize, tx: u32, ty: u32) -> bool {
        self.frame(level, tx, ty).is_some()
    }
    fn associated(&self) -> Vec<String> {
        self.associated.keys().cloned().collect()
    }
    fn read_associated(&self, name: &str) -> Option<Result<Rgb, String>> {
        self.associated.get(name).map(|f| self.decoder(f))
    }
    fn properties(&self) -> Vec<(String, String)> {
        vec![("dicom.Manufacturer".into(), self.manufacturer.clone())]
    }
}

type Niveau = (Geom, Vec<Option<Frame>>);

/// Construit la pyramide à partir des fichiers d'UNE série.
fn construire(fichiers: &[Fichier]) -> Result<(Vec<Niveau>, HashMap<String, Frame>), String> {
    let mut levels: Vec<Niveau> = Vec::new();
    let mut associated = HashMap::new();
    for (fi, f) in fichiers.iter().enumerate() {
        let m = &f.meta;
        let it = m.text(T_IMAGE_TYPE).unwrap_or_default();
        let kind = it.split('\\').nth(2).unwrap_or("").to_string();
        let n = m.int_text(T_FRAMES).unwrap_or(1) as usize;
        if let Err(e) = codec(m) {
            if kind == "VOLUME" {
                return Err(e);
            }
            continue; // image associée dans un codec non pris en charge (vignette TCGA non compressée)
        }
        let frames = frames_of(&f.mmap, m, fi, n)?;
        let nom = match kind.as_str() {
            "LABEL" => Some("label"),
            "OVERVIEW" => Some("macro"),
            "THUMBNAIL" => Some("thumbnail"),
            _ => None,
        };
        if let Some(nom) = nom {
            if let Some(first) = frames.into_iter().next() {
                associated.insert(nom.to_string(), first);
            }
            continue;
        }
        if kind != "VOLUME" {
            continue;
        }
        let (w, h) = (
            m.uint(T_TOTAL_COLS)
                .ok_or("TotalPixelMatrixColumns absent")?,
            m.uint(T_TOTAL_ROWS).ok_or("TotalPixelMatrixRows absent")?,
        );
        let (tw, th) = (
            m.uint(T_COLS).ok_or("Columns absent")? as u32,
            m.uint(T_ROWS).ok_or("Rows absent")? as u32,
        );
        if w == 0 || h == 0 || tw == 0 || th == 0 {
            return Err("dimensions DICOM nulles".into());
        }
        if w.div_ceil(tw as u64) > u32::MAX as u64 || h.div_ceil(th as u64) > u32::MAX as u64 {
            return Err("grille de tuiles DICOM hors limites".into());
        }
        let sp: Vec<f64> = m
            .text(T_SPACING)
            .unwrap_or_default()
            .split('\\')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        let li = match levels
            .iter()
            .position(|(g, _)| g.width == w && g.height == h)
        {
            Some(i) => i,
            None => {
                let g = Geom {
                    width: w,
                    height: h,
                    tile_w: tw,
                    tile_h: th,
                    mpp_y: sp.first().copied().unwrap_or(0.0) * 1000.0,
                    mpp_x: sp.get(1).copied().unwrap_or(0.0) * 1000.0,
                };
                let n = (g.tiles_x() as usize)
                    .checked_mul(g.tiles_y() as usize)
                    .ok_or("grille de tuiles DICOM hors limites")?;
                levels.push((g, vec![None; n]));
                levels.len() - 1
            }
        };
        let (g, tiles) = &mut levels[li];
        let tx_n = g.tiles_x();
        let ty_n = g.tiles_y();
        if m.text(T_DIM_ORG).as_deref() == Some("TILED_SPARSE") {
            let (cs, rs) = (
                m.vals
                    .get(&T_POS_COL)
                    .ok_or("positions par trame absentes")?,
                m.vals
                    .get(&T_POS_ROW)
                    .ok_or("positions par trame absentes")?,
            );
            if cs.len() < frames.len() || rs.len() < frames.len() {
                return Err("positions par trame incomplètes".into());
            }
            for (k, fr) in frames.into_iter().enumerate() {
                if cs[k].len() < 4 || rs[k].len() < 4 {
                    return Err("position de trame tronquée".into());
                }
                // SL (Signed Long), 1-based
                let c = i32::from_le_bytes(cs[k][..4].try_into().unwrap()) as i64 - 1;
                let r = i32::from_le_bytes(rs[k][..4].try_into().unwrap()) as i64 - 1;
                if c < 0 || r < 0 {
                    continue;
                }
                let (a, b) = ((c / tw as i64) as u32, (r / th as i64) as u32);
                if a < tx_n && b < ty_n {
                    let idx = (b as usize) * (tx_n as usize) + (a as usize);
                    tiles[idx] = Some(fr);
                }
            }
        } else {
            // TILED_FULL : trames ligne par ligne ; une concaténation reprend à son offset
            let off = m.uint(T_CONCAT_OFFSET).unwrap_or(0) as usize;
            for (k, fr) in frames.into_iter().enumerate() {
                if let Some(s) = off.checked_add(k).and_then(|idx| tiles.get_mut(idx)) {
                    *s = Some(fr);
                }
            }
        }
    }
    if levels.is_empty() {
        return Err("aucune image VOLUME dans la série".into());
    }
    Ok((levels, associated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rejects_truncated_long_vr_and_deep_sq() {
        // Long VR ("OB") with only 10 bytes total (needs 12 for header)
        let trunc = [0x08, 0x00, 0x10, 0x00, b'O', b'B', 0x00, 0x00, 0x04, 0x00];
        let mut meta = Meta::default();
        assert!(parse(&trunc, 0, trunc.len(), &mut meta, 0).is_err());

        // Deeply nested SQ (> MAX_SQ_DEPTH) must fail cleanly rather than overflow stack
        let mut deep = Vec::new();
        for _ in 0..(MAX_SQ_DEPTH + 5) {
            // (0008,1115) SQ undefined length + item undefined length
            deep.extend_from_slice(&[
                0x08, 0x00, 0x15, 0x11, b'S', b'Q', 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE, 0xFF,
                0x00, 0xE0, 0xFF, 0xFF, 0xFF, 0xFF,
            ]);
        }
        let mut meta = Meta::default();
        assert!(parse(&deep, 0, deep.len(), &mut meta, 0).is_err());
    }

    #[test]
    fn frames_of_rejects_truncated_bot_fragment_and_eot() {
        // PixelData at EOF
        let mut meta = Meta {
            pixel: Some(4),
            ..Default::default()
        };
        assert!(frames_of(&[0u8; 4], &meta, 0, 1).is_err());

        // BOT claiming 100 bytes in a 16-byte buffer
        let mut bot_oob = vec![0xFE, 0xFF, 0x00, 0xE0];
        bot_oob.extend_from_slice(&100u32.to_le_bytes());
        meta.pixel = Some(0);
        assert!(frames_of(&bot_oob, &meta, 0, 1).is_err());

        // Fragment claiming length beyond EOF
        let mut frag_oob = vec![
            0xFE, 0xFF, 0x00, 0xE0, 0, 0, 0, 0, // empty BOT
            0xFE, 0xFF, 0x00, 0xE0, 50, 0, 0, 0, // fragment len 50, only 2 bytes left
            0xAA, 0xBB,
        ];
        assert!(frames_of(&frag_oob, &meta, 0, 1).is_err());

        // Truncated EOT (only 4 bytes for 1 frame, needs 8)
        frag_oob.truncate(8);
        meta.vals.insert(T_EOT, vec![vec![0u8; 4]]);
        meta.vals.insert(T_EOT_LEN, vec![vec![0u8; 4]]);
        assert!(frames_of(&frag_oob, &meta, 0, 1).is_err());
    }

    #[test]
    fn construire_validates_dims_and_sparse_positions() {
        // Minimal valid encapsulated PixelData buffer with 1 dummy fragment
        let tmp = std::env::temp_dir().join("omnissiah_dicom_unit.bin");
        let pix = [
            0xFE, 0xFF, 0x00, 0xE0, 0, 0, 0, 0, // empty BOT
            0xFE, 0xFF, 0x00, 0xE0, 2, 0, 0, 0, 0xFF, 0xD8, // 1 fragment
            0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0, // seq delim
        ];
        std::fs::write(&tmp, pix).unwrap();
        let make_file = |mut meta: Meta| -> Fichier {
            meta.pixel = Some(0);
            meta.vals
                .insert(T_TS, vec![JPEG_BASELINE.as_bytes().to_vec()]);
            meta.vals
                .insert(T_IMAGE_TYPE, vec![b"ORIGINAL\\PRIMARY\\VOLUME".to_vec()]);
            meta.vals.insert(T_FRAMES, vec![b"1".to_vec()]);
            let mmap = unsafe { Mmap::map(&File::open(&tmp).unwrap()).unwrap() };
            Fichier { mmap, meta }
        };

        // Zero tile width must return Err, not divide by zero
        let mut m0 = Meta::default();
        m0.vals
            .insert(T_TOTAL_COLS, vec![64u32.to_le_bytes().to_vec()]);
        m0.vals
            .insert(T_TOTAL_ROWS, vec![64u32.to_le_bytes().to_vec()]);
        m0.vals.insert(T_COLS, vec![0u16.to_le_bytes().to_vec()]);
        m0.vals.insert(T_ROWS, vec![16u16.to_le_bytes().to_vec()]);
        assert!(construire(&[make_file(m0)]).is_err());

        // TILED_SPARSE with 1-based position 0 (signed -1 after -1) must be skipped, not placed at (0,0)
        let mut ms = Meta::default();
        ms.vals
            .insert(T_TOTAL_COLS, vec![64u32.to_le_bytes().to_vec()]);
        ms.vals
            .insert(T_TOTAL_ROWS, vec![64u32.to_le_bytes().to_vec()]);
        ms.vals.insert(T_COLS, vec![16u16.to_le_bytes().to_vec()]);
        ms.vals.insert(T_ROWS, vec![16u16.to_le_bytes().to_vec()]);
        ms.vals.insert(T_DIM_ORG, vec![b"TILED_SPARSE".to_vec()]);
        ms.vals.insert(T_POS_COL, vec![0i32.to_le_bytes().to_vec()]);
        ms.vals.insert(T_POS_ROW, vec![1i32.to_le_bytes().to_vec()]);
        let (levels, _) = construire(&[make_file(ms)]).unwrap();
        assert!(levels[0].1[0].is_none());

        let _ = std::fs::remove_file(&tmp);
    }
}
