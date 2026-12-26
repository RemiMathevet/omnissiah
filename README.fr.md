*[English](README.md) | **Français***

# Omnissiah

Lecteur d'images de lames entières (MRXS, DICOM WSI, SVS, NDPI) haute performance en Rust, avec bindings Python.

Omnissiah est une réimplémentation native en Rust du parseur MRXS et de la chaîne de décodage
des tuiles JPEG, exposée à Python via PyO3. Il est conçu pour éliminer le goulot d'étranglement
d'E/S des pipelines de pathologie computationnelle en saturant le décodage CPU multi-cœur, ce
qui libère le GPU pour l'inférence.

## Performance

**Lecture, lames publiques.** Fenêtres aléatoires de 512 × 512 au niveau 0, AMD Threadripper PRO 3945WX (12C/24T), SSD NVMe, Omnissiah 2.1.2, OpenSlide 4.0.1, 1 à 32 fils appelants, `examples/bench_protocol.py` sur les lames de test CC0 d'OpenSlide. Fenêtres/s au meilleur nombre de fils de chaque bibliothèque, cache chaud :

| Lame | Format | Omnissiah | OpenSlide | × |
|---|---|---|---|---|
| CMU-1-Exported.mrxs | MIRAX (JPEG) | 6 585 | 4 024 | 1,6 |
| 3DHISTECH-1 | DICOM (JPEG) | 2 584 | 1 150 | 2,2 |
| CMU-1-JP2K-ICT | DICOM (JPEG 2000) | 332 | 314 | 1,1 |
| CMU-1.svs | SVS (JPEG) | 5 216 | 1 822 | 2,9 |
| JP2K-33003-1.svs | SVS (JPEG 2000) | 619 | 645 | 1,0 |
| CMU-1.ndpi | NDPI (JPEG) | 2 735 | 1 728 | 1,6 |

**Un seul fil appelant.** Omnissiah est multithread à l'intérieur de chaque appel : il décode les tuiles d'une fenêtre en parallèle sur tous les cœurs, sans fil à gérer en Python. OpenSlide ne l'est pas : un appel utilise un cœur. La dernière colonne limite aussi Omnissiah à un cœur, pour comparer les seuls décodeurs. Fenêtres/s, cache chaud :

| Lame | Format | Omnissiah, par défaut (cœurs utilisés) | OpenSlide (1 cœur) | × | × à un cœur chacun |
|---|---|---|---|---|---|
| CMU-1-Exported.mrxs | MIRAX (JPEG) | 2 635 (10,5) | 482 | 5,5 | 1,3 |
| 3DHISTECH-1 | DICOM (JPEG) | 354 (2,1) | 105 | 3,4 | 2,0 |
| CMU-1-JP2K-ICT | DICOM (JPEG 2000) | 130 (7,2) | 20 | 6,4 | 1,1 |
| CMU-1.svs | SVS (JPEG) | 1 829 (9,6) | 170 | 10,8 | 3,2 |
| JP2K-33003-1.svs | SVS (JPEG 2000) | 260 (7,6) | 42 | 6,2 | 1,0 |
| CMU-1.ndpi | NDPI (JPEG) | 1 685 (15,9) | 189 | 8,9 | 1,3 |

Avec un seul fil appelant, le gain vient donc surtout de ce multithread interne ; à un cœur chacun, Omnissiah est devant en SVS JPEG et en DICOM JPEG, légèrement devant en MIRAX et NDPI, et presque à égalité en JPEG 2000. Pour reproduire : `python examples/bench_protocol.py run DIR OUT --threads 1`, précédé de `RAYON_NUM_THREADS=1` pour un cœur chacun.

**De bout en bout, pipelines maison.** Ces chiffres couvrent un pipeline entier, pas le seul décodage ; ils dépendent de la façon dont le pipeline appelait le lecteur et ne sont pas un rapport de vitesse entre les deux bibliothèques :

| Pipeline | Avec OpenSlide | Avec Omnissiah | × |
|---|---|---|---|
| Conversion MIRAX -> DICOM, une lame maison (OpenSlide + Pillow, 16 processus) | 37,1 s | 12,6 s | 2,9 |
| Conversion MIRAX -> DICOM, lame publique CMU-1-Exported (mêmes convertisseurs) | 15,0 s | 10,2 s | 1,5 |

Pour repère, lecture par lots seule sur 19 lames MIRAX maison : ~5 500 tuiles/s, contre ~3 500 pour `read_region` d'OpenSlide (1,6×) ; ~3 800 avec redimensionnement Lanczos-3 en 224 × 224.

Sortie pixel-exacte validée face à OpenSlide sur plus de 600 tuiles, à plusieurs niveaux de
zoom et sur 19 lames.

## Installation

**Prérequis :** Linux x86_64, Python ≥ 3.10, Rust stable, libturbojpeg.

```bash
# Dépendances système
sudo apt install nasm libturbojpeg0-dev

# Installation depuis les sources
pip install maturin
git clone https://github.com/RemiMathevet/omnissiah.git
cd omnissiah
maturin develop --release
```

## Démarrage rapide

```python
from omnissiah import MrxsReader
import numpy as np

reader = MrxsReader("/chemin/vers/lame.mrxs")

# Métadonnées (clés compatibles OpenSlide)
print(reader.properties)        # {'openslide.mpp-x': 0.1766, ...}
print(reader.level_count)       # 10
print(reader.dimensions)        # (143360, 300544)
print(reader.level_dimensions(3))  # (17920, 37568)

# Lecture d'une tuile unique
tile = reader.read_tile(x=100, y=200, level=0)  # (256, 256, 3) uint8

# Lecture par lots avec décodage parallèle
coords = np.array([[100, 200], [101, 200], [102, 200]], dtype=np.int64)
batch = reader.read_tiles_batch(coords, level=0)  # (3, 256, 256, 3) uint8

# Lecture par lots avec redimensionnement (pour l'entrée d'un modèle)
batch_224 = reader.read_tiles_batch(coords, level=0, resize=224)  # (3, 224, 224, 3)

# Images associées
print(reader.associated_images)  # ['label', 'macro', 'thumbnail']
macro = reader.read_associated_image("macro")  # (H, W, 3) uint8
```

## Encodage de tuiles (`encode_tiles`, v2)

`MrxsReader.encode_tiles` lit, assemble, remplit le fond en blanc et encode en JPEG (4:2:2) une grille de tuiles de sortie, entièrement en Rust sur tous les cœurs (rayon, GIL relâché). Conçu pour la conversion MIRAX -> DICOM : la conversion complète est 1,5 x (lame publique) à 2,9 x (lame maison) plus rapide qu'avec OpenSlide + Pillow (voir Performance).

```python
jpegs = reader.encode_tiles(level, x0, y0, ncols, nrows, tile=1024, quality=80, optimize=True,
                            end_x=x_end, end_y=y_end)   # list[bytes], ligne par ligne
```

## Autres formats : DICOM WSI, SVS, NDPI (`WsiReader`, v2.1)

`WsiReader` ouvre le **DICOM WSI, le SVS (Aperio) et le NDPI (Hamamatsu)** selon l'extension (tout ce qui n'est pas `.svs` / `.tif(f)` / `.ndpi` est lu comme dossier de série DICOM ou `.dcm`) ; `DicomReader` en est un alias. Même API que `MrxsReader` : `slide_info`, `properties`, `read_region`, `read_tile`, `read_tiles_batch` (parallèle, GIL relâché), `associated_images` / `read_associated_image`, `encode_tiles`. Aucune nouvelle dépendance (analyseurs TIFF / DICOM maison, turbojpeg).

- **DICOM WSI** : TILED_FULL / TILED_SPARSE, niveaux **concaténés sur plusieurs fichiers** (lus par OpenSlide depuis la 4.0.1) ; JPEG baseline et **JPEG 2000** (1.2.840.10008.1.2.4.90 / .91, v2.1.1 : environ 30 % des lames TCGA de l'Imaging Data Commons, dont OpenSlide 4.0.1 refuse encore celles en YBR_FULL_422, soit 270 sur 349 dans notre recensement de 1 150 lames), YBR_FULL_422 converti par les mêmes tables qu'OpenSlide que le JPEG 2000 Aperio, y compris quand le fichier annonce à tort YBR_ICT (v2.1.2, [ticket OpenSlide 772](https://github.com/openslide/openslide/issues/772)), YBR_ICT / RGB tels que décodés par openjpeg ; validé contre OpenSlide, pydicom + Pillow et, pour le JPEG 2000, pydicom + imagecodecs (YBR_ICT : 99,99997 % de pixels identiques ; YBR_FULL_422 : à 1 niveau près).
- **SVS** : TIFF tuilé, JPEG abrégé, JPEG codé RGB ; JPEG 2000 Aperio (33003 / 33005) via openjpeg, conversion YCbCr→RGB calée sur l'arrondi exact d'OpenSlide ; validé contre OpenSlide et tifffile.
- **NDPI** : chaque niveau est UN seul JPEG géant ; les tuiles sont reconstruites à partir de `McuStarts`, sans décodage complet ; pixels identiques à OpenSlide.

`read_region((x, y), level, (w, h))` (signature OpenSlide, coordonnées du niveau 0) renvoie du RGB, **blanc** hors des tuiles numérisées ; identique à OpenSlide partout où OpenSlide est opaque, avec deux exceptions mesurées sur les lames de test publiques d'OpenSlide :

- **niveaux MIRAX au-dessus de 0** : OpenSlide rééchantillonne les niveaux dont l'origine tombe entre deux pixels ; Omnissiah rend les pixels stockés. Sur `CMU-1-Exported.mrxs`, le niveau 0 est identique (86 fenêtres sur 86), les niveaux 1 à 3 diffèrent d'un décalage de 0,1 à 0,5 px (écart moyen 2 à 5 niveaux de gris).
- **DICOM JPEG 2000, YBR_ICT** : sur `CMU-1-JP2K-ICT` (conversion DICOM de `CMU-1.svs`), Omnissiah rend exactement les pixels du SVS source, comme OpenSlide 4.0.1. OpenSlide 4.0.0 convertit les couleurs deux fois et en rend de fausses (RGB moyen ≈ 255 / 121 / 255 sur le verre blanc) sans lever d'erreur : vérifier `openslide.__library_version__`.

Vitesse face à OpenSlide : voir [Performance](#performance). DICOM JPEG 2000 sur TCGA (YBR_FULL_422, sans référence OpenSlide) : 160 à 420 fenêtres 512²/s au niveau 0 sur un fil (TCGA, cache froid).

Limites actuelles : pas d'étiquette LZW, un seul plan focal, NDPI ≤ 4 Gio (ci-dessous), MIRAX sans chevauchement des images de caméra (ci-dessous). Les petits niveaux NDPI en un seul JPEG peuvent faire une ligne / colonne de moins que ne l'annonce leur en-tête TIFF.

### MIRAX avec chevauchement des images de caméra

Les MIRAX anciens (`CURRENT_SLIDE_VERSION` 1.9, par exemple `CMU-1.mrxs` d'OpenSlide) stockent des images de caméra qui se chevauchent (`OVERLAP_X/Y` ≠ 0 dans `Slidedat.ini`) et les placent d'après un tampon de positions de platine, qu'Omnissiah ne lit pas. Leur ouverture donnait une géométrie fausse sans erreur ; elles sont désormais **refusées** avec une `OSError` qui renvoie vers OpenSlide. Les MIRAX 2.x et les exports où le chevauchement est résolu (`OVERLAP_X/Y` = 0, par exemple `CMU-1-Exported.mrxs`) sont lus normalement.

### NDPI de plus de 4 Gio

Le NDPI est un TIFF classique, dont les champs d'offset font 32 bits. Pour un fichier de plus de 4 Gio (4 294 967 295 octets), Hamamatsu ne garde dans ces champs que les 32 bits de poids faible de chaque offset et range les bits de poids fort ailleurs, dans une extension propre au NDPI qu'OpenSlide lit et qu'Omnissiah ne lit pas. Omnissiah **refuse** donc un tel fichier à l'ouverture, plutôt que de lire des tuiles à de faux offsets : `WsiReader` lève `OSError` (« NDPI files larger than 4 GiB … open this slide with OpenSlide »). Jusqu'à 4 Gio, le fichier est lu entièrement, tous niveaux compris. La limite porte sur la taille du fichier, pas sur celle de l'image. Repli :

```python
try:
    r = omnissiah.WsiReader(path)
except OSError:              # NDPI > 4 Gio (ou toute lame qu'Omnissiah ne sait pas ouvrir)
    r = openslide.OpenSlide(path)
```

## Comparaison de l'API avec OpenSlide

| Fonctionnalité | OpenSlide | Omnissiah |
|---|---|---|
| `properties` | `slide.properties` | `reader.properties` |
| `level_count` | `slide.level_count` | `reader.level_count` |
| `dimensions` | `slide.dimensions` | `reader.dimensions` |
| `level_dimensions` | `slide.level_dimensions[i]` | `reader.level_dimensions(i)` |
| `level_downsamples` | `slide.level_downsamples` | `reader.level_downsamples` |
| Lecture d'une tuile | `slide.read_region(loc, level, size)` | `reader.read_tile(x, y, level)` |
| Lecture par lots | N/A | `reader.read_tiles_batch(coords, level)` |
| Images associées | `slide.associated_images[name]` | `reader.read_associated_image(name)` |

**Différence clé :** OpenSlide utilise des coordonnées en pixels ; Omnissiah utilise des
coordonnées de grille de tuiles. Les coordonnées de grille sont plus simples pour les pipelines
ML qui itèrent sur toutes les tuiles.

## Multiprocessing : fork ou spawn

Omnissiah décode sur un pool de threads propre au processus (rayon), démarré par le premier décodage parallèle (`read_region`, `read_tiles_batch`, `encode_tiles`) ; ouvrir une lame ne le démarre pas. `fork()` ne copie que le thread appelant : un enfant forké **après** un décodage du parent hérite d'un pool dont les threads n'existent plus, et son premier décodage parallèle **bloque indéfiniment**, même avec un lecteur ouvert dans l'enfant. Observé avec `examples/fork_vs_spawn.py` sur `CMU-1.svs` (Linux, Python 3.12, l'enfant lit 64 tuiles, délai de 30 s) :

| méthode de démarrage | le parent a décodé avant de lancer l'enfant | lecteur de l'enfant | résultat |
|---|---|---|---|
| `fork` | non | le sien / hérité | ok |
| `fork` | **oui** | le sien / hérité | **bloqué** |
| `forkserver` | oui | le sien | ok |
| `spawn` | oui | le sien | ok |

Règles :

- Préférer les **threads** : Omnissiah et OpenSlide relâchent le GIL pendant le décodage, un `ThreadPoolExecutor` suffit en général.
- Avec des processus, utiliser `spawn` ou `forkserver` : `multiprocessing.get_context("spawn")`, `ProcessPoolExecutor(mp_context=...)`, ou `torch.utils.data.DataLoader(..., multiprocessing_context="spawn")`. Ouvrir le lecteur **dans** chaque worker (initialiseur du pool, `worker_init_fn`) ; les lecteurs ne sont pas sérialisables.
- `fork` (défaut sous Linux jusqu'à Python 3.13 ; 3.14 est passé à `forkserver`) n'est sûr que si le parent n'a encore rien décodé. C'est fragile : une seule vignette lue dans le processus principal avant de créer les workers suffit à les bloquer.

## Tests

Les tests comparent Omnissiah pixel par pixel face à OpenSlide :

```bash
# Définir le chemin de la lame de test (défaut : /path/to/slide.mrxs)
export OMNISSIAH_TEST_SLIDE="/chemin/vers/lame.mrxs"

# Lancer les tests
pip install pytest
pytest tests/ -v
```

Les tests sont ignorés si aucune lame MRXS n'est disponible.

## Feuille de route

- **v0.1** (actuelle) : lecteur MRXS avec métadonnées complètes, images associées, décodage par lots
- **v0.2** : convertisseur OME-Zarr, benchmarks formels, validation multi-scanner
- **v0.3** : support NDPI (Hamamatsu)
- **v2** : `encode_tiles` (retuilage MIRAX -> DICOM)
- **v2.1** : lecteurs DICOM WSI, SVS (Aperio, JPEG 2000 compris), NDPI (Hamamatsu), `read_region`
- **v2.1.1** : DICOM JPEG 2000 (YBR_FULL_422, YBR_ICT, RGB) ; une image associée dans un codec non pris en charge est ignorée au lieu de faire échouer la série
- **v2.1.2** : les trames JPEG 2000 à chroma sous-échantillonnée sont toujours converties depuis YCbCr, même quand l'étiquette DICOM annonce à tort YBR_ICT (la v2.1.1 rendait le verre rouge sur ces fichiers) ; tuiles natives NDPI de 32 lignes au lieu de 256, donc moins de lignes décodées pour rien par fenêtre (la grille de `read_tile` / `read_tiles_batch` change pour le NDPI) ; tampons de pixels réutilisés
- Ensuite : NDPI > 4 Go
- À venir : décodage JPEG sur GPU (nvjpeg)

## Auteurs

- **Rémi Mathevet** — fœtopathologiste — conception du projet, spécification, validation

## Remerciements

Implémenté avec Claude (Anthropic), assistant d'IA, sous la direction de l'auteur (rétro-ingénierie du format MRXS depuis OpenSlide, implémentation Rust/PyO3, pipeline de décodage par lots). Les outils d'IA sont remerciés, pas listés comme auteurs.

## Licence

Apache-2.0

## Citation

Article en préparation. En attendant :

```bibtex
@software{omnissiah,
  author = {Mathevet, Rémi},
  title = {Omnissiah: High-performance MRXS reader in Rust},
  url = {https://github.com/RemiMathevet/omnissiah},
  year = {2026}
}
```
