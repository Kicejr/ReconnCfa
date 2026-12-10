"""
Script d'entraînement du détecteur Faster R-CNN MobileNetV3 sur les billets FCFA.
Utilise uniquement data/train et data/valid (jamais data/test).
"""

import argparse
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.donnees import BilletDataset, NOMS_CLASSES, collate_fn, construire_transforms, get_loaders
from src.modele import construire_modele, obtenir_groupes_parametres

RACINE = Path(__file__).resolve().parent


def fixer_graine(graine: int = 42) -> None:
    """Fixe toutes les graines aléatoires pour la reproductibilité."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(graine)


def executer_epoch_train(modele, loader, optimizer, device) -> float:
    """Exécute une epoch d'entraînement et retourne la perte moyenne."""
    modele.train()
    perte_totale = 0.0
    nb_lots = 0
    total_lots = len(loader)

    for idx_lot, (images, cibles) in enumerate(loader, start=1):
        images = [img.to(device) for img in images]
        cibles = [{k: v.to(device) for k, v in t.items()} for t in cibles]

        loss_dict = modele(images, cibles)
        perte = sum(loss_dict.values())

        optimizer.zero_grad()
        perte.backward()
        optimizer.step()

        perte_val = float(perte.item())
        perte_totale += perte_val
        nb_lots += 1
        print(f"  Batch {idx_lot}/{total_lots} | perte={perte_val:.4f}", flush=True)

    return perte_totale / max(1, nb_lots)


def evaluer_perte_validation(modele, loader, device) -> float:
    """Calcule la perte moyenne sur le jeu de validation sans mise à jour des poids."""
    # Faster R-CNN ne renvoie les pertes qu'en mode train(), sans calcul de gradient ici
    modele.train()
    perte_totale = 0.0
    nb_lots = 0

    with torch.no_grad():
        for images, cibles in loader:
            images = [img.to(device) for img in images]
            cibles = [{k: v.to(device) for k, v in t.items()} for t in cibles]
            loss_dict = modele(images, cibles)
            perte = sum(loss_dict.values())
            perte_totale += float(perte.item())
            nb_lots += 1

    return perte_totale / max(1, nb_lots)


def tracer_courbes(pertes_train: list[float], pertes_valid: list[float], chemin_sortie: Path) -> None:
    """Sauvegarde les courbes de perte d'entraînement et de validation."""
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(pertes_train) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, pertes_train, marker="o", label="Perte train")
    plt.plot(epochs, pertes_valid, marker="s", label="Perte validation")
    plt.xlabel("Epoch")
    plt.ylabel("Perte totale Faster R-CNN")
    plt.title("Courbes d'entraînement (Faster R-CNN MobileNetV3)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(chemin_sortie, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement du détecteur de billets FCFA")
    parser.add_argument("--epochs", type=int, default=15, help="Nombre maximal d'epochs")
    parser.add_argument("--batch", type=int, default=4, help="Taille des lots")
    parser.add_argument("--lr", type=float, default=0.005, help="Taux d'apprentissage initial")
    parser.add_argument("--degeler", action="store_true", help="Dégeler la fin du backbone (phase 2)")
    parser.add_argument("--reprendre", type=str, default=None, help="Chemin d'un modèle .pt à affiner (phase 2)")
    parser.add_argument("--sortie", type=str, default="models/modele_billets.pt", help="Chemin du modèle sauvegardé")
    parser.add_argument("--patience", type=int, default=4, help="Patience pour l'arrêt anticipé")
    parser.add_argument("--max-images", type=int, default=None, help="Limiter le nombre d'images (pour test rapide)")
    args = parser.parse_args()

    fixer_graine(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Périphérique détecté : {device}")

    if args.max_images is not None:
        train_ds = BilletDataset(RACINE / "data" / "train", transforms=construire_transforms(est_train=True))
        valid_ds = BilletDataset(RACINE / "data" / "valid", transforms=construire_transforms(est_train=False))
        train_sub = Subset(train_ds, range(min(args.max_images, len(train_ds))))
        valid_sub = Subset(valid_ds, range(min(args.max_images, len(valid_ds))))
        train_loader = DataLoader(train_sub, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_fn)
        valid_loader = DataLoader(valid_sub, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)
    else:
        train_loader, valid_loader = get_loaders(batch_size=args.batch, dossier_data=RACINE / "data")

    modele = construire_modele(
        nb_classes_avec_fond=len(NOMS_CLASSES),
        degeler_fin=args.degeler,
        pre_entraine=(args.reprendre is None),
    )
    if args.reprendre:
        ckpt = torch.load(RACINE / args.reprendre, map_location=device, weights_only=True)
        modele.load_state_dict(ckpt["state_dict"])
        print(f"Poids chargés depuis : {args.reprendre}")
    modele.to(device)

    groupes_params = obtenir_groupes_parametres(modele, lr_tete=args.lr, facteur_backbone=0.1)
    optimizer = torch.optim.SGD(groupes_params, momentum=0.9, weight_decay=5e-4)

    chemin_sortie = RACINE / args.sortie
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    chemin_courbes = RACINE / "resultats" / "courbes_entrainement.png"

    meilleure_perte_val = float("inf")
    sans_amelioration = 0
    pertes_train = []
    pertes_valid = []

    print(
        f"Début entraînement : epochs={args.epochs}, batch={args.batch}, "
        f"lr={args.lr}, degeler={args.degeler}, patience={args.patience}"
    )

    for epoch in range(1, args.epochs + 1):
        debut = time.time()
        perte_tr = executer_epoch_train(modele, train_loader, optimizer, device)
        perte_va = evaluer_perte_validation(modele, valid_loader, device)
        duree = time.time() - debut

        pertes_train.append(perte_tr)
        pertes_valid.append(perte_va)

        etat = ""
        if perte_va < meilleure_perte_val:
            meilleure_perte_val = perte_va
            sans_amelioration = 0
            torch.save(
                {
                    "state_dict": modele.state_dict(),
                    "classes": NOMS_CLASSES,
                    "epoch": epoch,
                    "val_loss": perte_va,
                },
                chemin_sortie,
            )
            etat = " -> meilleur modèle sauvegardé"
        else:
            sans_amelioration += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"perte train={perte_tr:.4f} | perte valid={perte_va:.4f} | "
            f"temps={duree:.1f}s{etat}"
        )

        tracer_courbes(pertes_train, pertes_valid, chemin_courbes)

        if sans_amelioration >= args.patience:
            print(f"Arrêt anticipé déclenché après {args.patience} epochs sans amélioration.")
            break

    print(f"Entraînement terminé. Meilleure perte validation : {meilleure_perte_val:.4f}")
    print(f"Modèle enregistré : {chemin_sortie}")
    print(f"Courbes enregistrées : {chemin_courbes}")


if __name__ == "__main__":
    main()
