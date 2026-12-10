"""
Chargement des données de billets FCFA pour la détection d'objets (PyTorch / torchvision).
Lit les images (avec correction EXIF) et les annotations YOLO (polygones ou boîtes),
puis applique des augmentations géométriques et colorimétriques sur train uniquement.
"""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

# Correspondance vérifiée lors de l'audit :
# 0 -> 1000 F, 1 -> 10000 F, 2 -> 2000 F, 3 -> 500 F, 4 -> 5000 F
# L'indice 0 est réservé au fond pour Faster R-CNN.
NOMS_CLASSES = ["fond", "1000", "10000", "2000", "500", "5000"]

# Taille minimale (en pixels) pour filtrer les micro-artefacts d'annotation
TAILLE_MIN_BOITE = 4.0


def lire_boites_yolo(chemin_label: Path, largeur: int, hauteur: int):
    """
    Lit un fichier label YOLO (.txt) et retourne (boites, classes).
    Accepte :
      - format boîte : classe x_centre y_centre largeur hauteur
      - format polygone : classe x1 y1 x2 y2 ... xN yN
    Les boîtes retournées sont en pixels au format [x1, y1, x2, y2].
    Les classes sont décalées de +1 (0 = fond).
    """
    boites = []
    classes = []

    if not chemin_label.exists():
        return boites, classes

    contenu = chemin_label.read_text(encoding="utf-8", errors="replace").strip()
    if not contenu:
        return boites, classes

    for ligne in contenu.splitlines():
        morceaux = ligne.strip().split()
        if len(morceaux) < 5:
            continue

        cls_id = int(float(morceaux[0])) + 1
        coords = [float(v) for v in morceaux[1:]]

        if len(coords) == 4:
            # Format boîte YOLO classique (xc, yc, w, h) normalisé
            xc, yc, bw, bh = coords
            x1 = (xc - bw / 2.0) * largeur
            y1 = (yc - bh / 2.0) * hauteur
            x2 = (xc + bw / 2.0) * largeur
            y2 = (yc + bh / 2.0) * hauteur
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            # Format polygone YOLO (x1, y1, ..., xN, yN) -> rectangle englobant
            xs = coords[0::2]
            ys = coords[1::2]
            x1 = min(xs) * largeur
            y1 = min(ys) * hauteur
            x2 = max(xs) * largeur
            y2 = max(ys) * hauteur
        else:
            continue

        # Recadrage dans les limites de l'image
        x1 = max(0.0, min(float(largeur), x1))
        y1 = max(0.0, min(float(hauteur), y1))
        x2 = max(0.0, min(float(largeur), x2))
        y2 = max(0.0, min(float(hauteur), y2))

        # Ignore les boîtes dégénérées ou minuscules
        if (x2 - x1) >= TAILLE_MIN_BOITE and (y2 - y1) >= TAILLE_MIN_BOITE:
            boites.append([x1, y1, x2, y2])
            classes.append(cls_id)

    return boites, classes


def construire_transforms(est_train: bool) -> v2.Compose:
    """
    Construit le pipeline de transformations torchvision.transforms.v2.
    Les augmentations sont appliquées uniquement sur train.
    """
    if est_train:
        return v2.Compose([
            v2.ToImage(),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.88, 1.04)),
            v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.25),
            v2.ClampBoundingBoxes(),
            v2.SanitizeBoundingBoxes(min_size=TAILLE_MIN_BOITE),
            v2.ToDtype(torch.float32, scale=True),
        ])

    return v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])


class BilletDataset(Dataset):
    """Dataset PyTorch pour la détection de billets FCFA."""

    def __init__(self, dossier_split: str | Path, transforms=None):
        self.dossier_split = Path(dossier_split)
        self.dossier_images = self.dossier_split / "images"
        self.dossier_labels = self.dossier_split / "labels"
        self.transforms = transforms

        extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self.images = sorted(
            p for p in self.dossier_images.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        chemin_img = self.images[idx]
        chemin_lbl = self.dossier_labels / f"{chemin_img.stem}.txt"

        # Lecture avec correction d'orientation EXIF et conversion RGB
        with Image.open(chemin_img) as img_pil:
            img_pil = ImageOps.exif_transpose(img_pil).convert("RGB")
            largeur, hauteur = img_pil.size

        boites, classes = lire_boites_yolo(chemin_lbl, largeur, hauteur)

        if boites:
            boxes_tensor = tv_tensors.BoundingBoxes(
                boites, format="XYXY", canvas_size=(hauteur, largeur), dtype=torch.float32
            )
            labels_tensor = torch.tensor(classes, dtype=torch.int64)
        else:
            # Image sans billet : tenseurs vides conformes à torchvision
            boxes_tensor = tv_tensors.BoundingBoxes(
                torch.zeros((0, 4), dtype=torch.float32),
                format="XYXY",
                canvas_size=(hauteur, largeur),
            )
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        cible = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
        }

        if self.transforms is not None:
            image, cible = self.transforms(img_pil, cible)
        else:
            image = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])(img_pil)

        # S'assure que boxes reste un Tenseur simple (N, 4) float32
        cible["boxes"] = cible["boxes"].as_subclass(torch.Tensor)
        return image, cible


def collate_fn(batch):
    """Regroupe un lot d'images et de cibles sous forme de listes (tailles libres)."""
    images, cibles = zip(*batch)
    return list(images), list(cibles)


def get_loaders(batch_size: int = 4, dossier_data: str | Path = "data"):
    """
    Renvoie train_loader et valid_loader.
    Le jeu de test n'est jamais chargé ici pour éviter toute fuite.
    """
    racine = Path(dossier_data)
    train_ds = BilletDataset(racine / "train", transforms=construire_transforms(est_train=True))
    valid_ds = BilletDataset(racine / "valid", transforms=construire_transforms(est_train=False))

    generateur = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        generator=generateur,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    return train_loader, valid_loader


def get_test_loader(batch_size: int = 4, dossier_data: str | Path = "data"):
    """Renvoie le DataLoader du jeu de test (utilisé uniquement lors de l'évaluation finale)."""
    racine = Path(dossier_data)
    test_ds = BilletDataset(racine / "test", transforms=construire_transforms(est_train=False))
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
