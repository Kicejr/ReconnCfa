"""
Génère resultats/apercu_donnees.jpg :
affiche 8 images du jeu d'entraînement avant ET après augmentation,
avec leurs boîtes englobantes et valeurs de billets.
"""

import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from donnees import BilletDataset, NOMS_CLASSES, construire_transforms

random.seed(42)
torch.manual_seed(42)

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "resultats" / "apercu_donnees.jpg"


def tracer_image_avec_boites(ax, image_tensor, cible, titre: str) -> None:
    """Affiche une image tenseur (C, H, W) et ses boîtes [x1, y1, x2, y2]."""
    img_np = image_tensor.permute(1, 2, 0).clamp(0, 1).numpy()
    ax.imshow(img_np)
    ax.set_title(titre, fontsize=9)
    ax.axis("off")

    boites = cible["boxes"].numpy()
    labels = cible["labels"].numpy()
    for (x1, y1, x2, y2), cls_id in zip(boites, labels):
        nom = NOMS_CLASSES[int(cls_id)] if int(cls_id) < len(NOMS_CLASSES) else str(cls_id)
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="lime", facecolor="none"
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            max(12.0, y1 - 4.0),
            f"{nom} F",
            color="black",
            fontsize=8,
            fontweight="bold",
            bbox=dict(facecolor="lime", edgecolor="none", pad=1.5),
        )


def main() -> None:
    dossier_train = RACINE / "data" / "train"
    ds_brut = BilletDataset(dossier_train, transforms=construire_transforms(est_train=False))
    ds_aug = BilletDataset(dossier_train, transforms=construire_transforms(est_train=True))

    # Sélectionne 8 images qui contiennent au moins un billet pour bien vérifier les boîtes
    indices_valides = []
    indices_candidats = list(range(len(ds_brut)))
    random.shuffle(indices_candidats)
    for idx in indices_candidats:
        _, cible = ds_brut[idx]
        if len(cible["boxes"]) > 0:
            indices_valides.append(idx)
        if len(indices_valides) == 8:
            break

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for i, idx in enumerate(indices_valides):
        r = i // 2
        c = (i % 2) * 2
        img_brut, cible_brut = ds_brut[idx]
        img_aug, cible_aug = ds_aug[idx]
        tracer_image_avec_boites(axes[r, c], img_brut, cible_brut, f"Train #{idx} - Original")
        tracer_image_avec_boites(axes[r, c + 1], img_aug, cible_aug, f"Train #{idx} - Augmentée")

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(SORTIE, dpi=150)
    plt.close(fig)
    print(f"Aperçu sauvegardé dans : {SORTIE}")


if __name__ == "__main__":
    main()
