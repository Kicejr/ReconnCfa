"""
Audit en lecture seule du dossier data/ (splits train, valid, test).
Vérifie les images, les labels, les classes, les tailles, l'orientation EXIF
et les anomalies éventuelles avant de lancer l'entraînement.
"""

import hashlib
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import ExifTags, Image

# Graine aléatoire fixe pour la reproductibilité
random.seed(42)

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DATA = RACINE / "data"
SPLITS = ["train", "valid", "test"]
EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Repère le code EXIF correspondant à l'orientation
TAG_ORIENTATION = next(
    (cle for cle, nom in ExifTags.TAGS.items() if nom == "Orientation"), None
)


def hash_fichier(chemin: Path) -> str:
    """Calcule le hash SHA-256 d'un fichier pour détecter les doublons exacts."""
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        for bloc in iter(lambda: f.read(65536), b""):
            h.update(bloc)
    return h.hexdigest()


def chercher_fichiers_classes() -> list[Path]:
    """Cherche data.yaml ou classes.txt dans le dépôt."""
    trouves = []
    for motif in ("data.yaml", "data.yml", "classes.txt"):
        trouves.extend(RACINE.rglob(motif))
    return sorted(set(trouves))


def analyser_split(split: str, hashes_par_split: dict[str, list[tuple[str, str]]]) -> dict:
    """Analyse complète d'un split (train, valid ou test) en lecture seule."""
    dossier_images = DOSSIER_DATA / split / "images"
    dossier_labels = DOSSIER_DATA / split / "labels"

    images = sorted(
        p for p in dossier_images.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS_IMAGES
    ) if dossier_images.exists() else []
    autres_fichiers_img = sorted(
        p for p in dossier_images.iterdir()
        if p.is_file() and p.suffix.lower() not in EXTENSIONS_IMAGES
    ) if dossier_images.exists() else []
    labels = sorted(
        p for p in dossier_labels.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    ) if dossier_labels.exists() else []

    stems_images = {p.stem: p for p in images}
    stems_labels = {p.stem: p for p in labels}

    images_sans_label = sorted(set(stems_images) - set(stems_labels))
    labels_sans_image = sorted(set(stems_labels) - set(stems_images))

    # Vérification des images (dimensions, extensions, EXIF, illisibles, hash)
    largeurs, hauteurs = [], []
    extensions = Counter()
    exif_tournes = []
    images_illisibles = []

    for img_path in images:
        extensions[img_path.suffix.lower()] += 1
        hashes_par_split[hash_fichier(img_path)].append((split, img_path.name))
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                w, h = img.size
                largeurs.append(w)
                hauteurs.append(h)
                exif = img.getexif()
                if TAG_ORIENTATION and exif:
                    orient = exif.get(TAG_ORIENTATION, 1)
                    if orient not in (None, 1):
                        exif_tournes.append((img_path.name, orient))
        except Exception as exc:
            images_illisibles.append((img_path.name, str(exc)))

    # Échantillon aléatoire de 20 fichiers labels pour inspecter le format brut
    echantillon_labels = random.sample(labels, min(20, len(labels)))
    formats_echantillon = Counter()
    exemples_echantillon = []

    for lbl_path in echantillon_labels:
        lignes = [l.strip() for l in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if not lignes:
            formats_echantillon["vide"] += 1
            continue
        for ligne in lignes:
            parts = ligne.split()
            n_val = len(parts)
            if n_val == 5:
                formats_echantillon["yolo_bbox_5_valeurs"] += 1
            elif n_val >= 7 and (n_val - 1) % 2 == 0:
                formats_echantillon[f"yolo_polygone_{n_val}_valeurs"] += 1
            else:
                formats_echantillon[f"autre_{n_val}_valeurs"] += 1
            if len(exemples_echantillon) < 5:
                exemples_echantillon.append((lbl_path.name, ligne[:90]))

    # Analyse de tous les fichiers labels du split
    classes_presentes = Counter()
    images_par_classe = defaultdict(set)
    labels_vides = 0
    boites_hors_image = []
    lignes_invalides = []
    formats_globaux = Counter()
    correspondance_nom_id = defaultdict(Counter)

    for lbl_path in labels:
        lignes = [l.strip() for l in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if not lignes:
            labels_vides += 1
            continue

        # Extraction d'un indice éventuel depuis le nom du fichier (ex: billet_5000_...)
        prefixe_billet = None
        if lbl_path.stem.startswith("billet_"):
            morceaux = lbl_path.stem.split("_")
            if len(morceaux) >= 2 and morceaux[1].isdigit():
                prefixe_billet = morceaux[1]

        for num_ligne, ligne in enumerate(lignes, start=1):
            parts = ligne.split()
            if len(parts) < 5:
                lignes_invalides.append((lbl_path.name, num_ligne, ligne))
                continue
            try:
                cls_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                lignes_invalides.append((lbl_path.name, num_ligne, ligne))
                continue

            classes_presentes[cls_id] += 1
            images_par_classe[cls_id].add(lbl_path.stem)
            if prefixe_billet and "500_1000_5000" not in lbl_path.stem:
                correspondance_nom_id[cls_id][prefixe_billet] += 1

            if len(coords) == 4:
                formats_globaux["bbox_4_coords"] += 1
                xc, yc, bw, bh = coords
                x1, y1 = xc - bw / 2, yc - bh / 2
                x2, y2 = xc + bw / 2, yc + bh / 2
                if min(x1, y1, xc, yc, bw, bh) < -1e-4 or max(x2, y2, xc, yc, bw, bh) > 1.0 + 1e-4 or bw <= 0 or bh <= 0:
                    boites_hors_image.append((lbl_path.name, num_ligne, coords[:4]))
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                formats_globaux["polygone"] += 1
                if min(coords) < -1e-4 or max(coords) > 1.0 + 1e-4:
                    boites_hors_image.append((lbl_path.name, num_ligne, coords[:6]))
            else:
                formats_globaux[f"inconnu_{len(coords)}_coords"] += 1
                lignes_invalides.append((lbl_path.name, num_ligne, ligne))

    return {
        "nb_images": len(images),
        "autres_fichiers_img": [p.name for p in autres_fichiers_img],
        "nb_labels": len(labels),
        "images_sans_label": images_sans_label,
        "labels_sans_image": labels_sans_image,
        "extensions": dict(extensions),
        "largeur_min": min(largeurs) if largeurs else 0,
        "largeur_max": max(largeurs) if largeurs else 0,
        "largeur_med": statistics.median(largeurs) if largeurs else 0,
        "hauteur_min": min(hauteurs) if hauteurs else 0,
        "hauteur_max": max(hauteurs) if hauteurs else 0,
        "hauteur_med": statistics.median(hauteurs) if hauteurs else 0,
        "exif_tournes": exif_tournes,
        "images_illisibles": images_illisibles,
        "formats_echantillon": dict(formats_echantillon),
        "exemples_echantillon": exemples_echantillon,
        "formats_globaux": dict(formats_globaux),
        "classes_presentes": dict(classes_presentes),
        "images_par_classe": {k: len(v) for k, v in images_par_classe.items()},
        "labels_vides": labels_vides,
        "boites_hors_image": boites_hors_image,
        "lignes_invalides": lignes_invalides,
        "correspondance_nom_id": {k: dict(v) for k, v in correspondance_nom_id.items()},
    }


def main() -> None:
    print("=== AUDIT DES DONNEES (LECTURE SEULE) ===\n")

    fichiers_classes = chercher_fichiers_classes()
    print("Fichiers de classes trouvés :", [str(p.relative_to(RACINE)) for p in fichiers_classes] or "AUCUN")
    for fc in fichiers_classes:
        print(f"--- Contenu de {fc.relative_to(RACINE)} ---")
        print(fc.read_text(encoding="utf-8", errors="replace"))

    hashes_par_split: dict[str, list[tuple[str, str]]] = defaultdict(list)
    rapports = {}
    toutes_classes = set()
    corresp_globale = defaultdict(Counter)

    for split in SPLITS:
        rep = analyser_split(split, hashes_par_split)
        rapports[split] = rep
        toutes_classes.update(rep["classes_presentes"].keys())
        for cid, counts in rep["correspondance_nom_id"].items():
            corresp_globale[cid].update(counts)

    print("\n1. EFFECTIFS ET APPARIEMENT")
    for split in SPLITS:
        r = rapports[split]
        print(
            f"  {split:5s} : {r['nb_images']:3d} images | {r['nb_labels']:3d} labels | "
            f"images sans label = {len(r['images_sans_label'])} | labels sans image = {len(r['labels_sans_image'])}"
        )
        if r["images_sans_label"]:
            print(f"    -> images sans label : {r['images_sans_label'][:5]}")
        if r["labels_sans_image"]:
            print(f"    -> labels sans image : {r['labels_sans_image'][:5]}")
        if r["autres_fichiers_img"]:
            print(f"    -> autres fichiers dans images/ : {r['autres_fichiers_img']}")

    print("\n2. FORMAT DES LABELS (20 fichiers au hasard par split + bilan global)")
    for split in SPLITS:
        r = rapports[split]
        print(f"  {split:5s} échantillon (20) : {r['formats_echantillon']}")
        print(f"  {split:5s} global           : {r['formats_globaux']}")
        for nom, ex in r["exemples_echantillon"][:2]:
            print(f"    ex ({nom}): {ex}")

    print("\n3. IDENTIFIANTS DE CLASSES ET CORRESPONDANCE AVEC LES NOMS DE FICHIERS")
    print("  IDs présents :", sorted(toutes_classes))
    for cid in sorted(corresp_globale):
        print(f"  id {cid} -> préfixes fichiers observés : {dict(corresp_globale[cid])}")

    print("\n4. TABLEAU : IMAGES ET BOÎTES/OBJETS PAR CLASSE ET PAR SPLIT")
    entete = "  Classe | " + " | ".join(f"{s:13s}" for s in SPLITS)
    print(entete)
    print("  " + "-" * (len(entete) - 2))
    for cid in sorted(toutes_classes):
        cols = []
        for s in SPLITS:
            nb_img = rapports[s]["images_par_classe"].get(cid, 0)
            nb_obj = rapports[s]["classes_presentes"].get(cid, 0)
            cols.append(f"{nb_img:3d} img/{nb_obj:3d} obj")
        print(f"  {cid:6d} | " + " | ".join(cols))

    print("\n5. LABELS VIDES (SANS BILLET)")
    for split in SPLITS:
        print(f"  {split:5s} : {rapports[split]['labels_vides']} fichiers labels vides")

    print("\n6. TAILLES, EXTENSIONS ET ORIENTATION EXIF")
    for split in SPLITS:
        r = rapports[split]
        print(
            f"  {split:5s} : L=[{r['largeur_min']}..{r['largeur_max']}] (med {r['largeur_med']}), "
            f"H=[{r['hauteur_min']}..{r['hauteur_max']}] (med {r['hauteur_med']}), "
            f"ext={r['extensions']}, EXIF tournés={len(r['exif_tournes'])}"
        )
        if r["exif_tournes"]:
            print(f"    ex EXIF : {r['exif_tournes'][:5]}")

    print("\n7. ANOMALIES ET DOUBLONS")
    for split in SPLITS:
        r = rapports[split]
        print(
            f"  {split:5s} : illisibles={len(r['images_illisibles'])}, "
            f"hors_image={len(r['boites_hors_image'])}, lignes_invalides={len(r['lignes_invalides'])}"
        )
        if r["boites_hors_image"]:
            print(f"    ex hors_image : {r['boites_hors_image'][:5]}")
        if r["lignes_invalides"]:
            print(f"    ex lignes_invalides : {r['lignes_invalides'][:5]}")

    doublons_inter_splits = []
    doublons_intra_split = []
    for h, occs in hashes_par_split.items():
        if len(occs) > 1:
            splits_uniques = {s for s, _ in occs}
            if len(splits_uniques) > 1:
                doublons_inter_splits.append(occs)
            else:
                doublons_intra_split.append(occs)

    print(f"  Doublons exacts ENTRE splits : {len(doublons_inter_splits)}")
    for d in doublons_inter_splits[:10]:
        print("   ", d)
    print(f"  Doublons exacts INTRA-split  : {len(doublons_intra_split)}")
    for d in doublons_intra_split[:10]:
        print("   ", d)


if __name__ == "__main__":
    main()
