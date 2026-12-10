"""
Évaluation du modèle Faster R-CNN :
1. Balayage des seuils de confiance sur data/valid -> models/config.json et resultats/choix_seuil.png.
2. Évaluation unique sur data/test avec ce seuil -> resultats/matrice_confusion.png,
   resultats/metriques.json et sauvegarde des images mal classées/rejetées dans resultats/erreurs/.
"""

import json
import os
import sys
from pathlib import Path

# Évite un blocage aléatoire du pool OpenMP PyTorch à la fermeture sous Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from torchvision.transforms import v2

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))

from donnees import NOMS_CLASSES, lire_boites_yolo
from modele import construire_modele

ORDRE_VALEURS = ["500", "1000", "2000", "5000", "10000"]


def formater_billet(nom_classe: str) -> str:
    """Formate une valeur de classe (ex: '5000' -> '5 000 F')."""
    if nom_classe.isdigit():
        return f"{int(nom_classe):,} F".replace(",", " ")
    return nom_classe


def calculer_iou(boite_a, boite_b) -> float:
    """Calcule l'IoU entre deux boîtes [x1, y1, x2, y2]."""
    x1 = max(boite_a[0], boite_b[0])
    y1 = max(boite_a[1], boite_b[1])
    x2 = min(boite_a[2], boite_b[2])
    y2 = min(boite_a[3], boite_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    aire_a = max(0.0, (boite_a[2] - boite_a[0]) * (boite_a[3] - boite_a[1]))
    aire_b = max(0.0, (boite_b[2] - boite_b[0]) * (boite_b[3] - boite_b[1]))
    union = aire_a + aire_b - inter
    return inter / union if union > 0.0 else 0.0


def inferer_split(modele, dossier_split: Path, device):
    """
    Exécute le modèle une seule fois sur toutes les images d'un split.
    Retourne une liste de dictionnaires contenant vérité terrain et meilleure détection.
    """
    dossier_images = dossier_split / "images"
    dossier_labels = dossier_split / "labels"
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images_paths = sorted(
        p for p in dossier_images.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    modele.eval()
    resultats = []

    with torch.no_grad():
        for idx, img_path in enumerate(images_paths, start=1):
            with Image.open(img_path) as img_pil:
                img_pil = ImageOps.exif_transpose(img_pil).convert("RGB")
                largeur, hauteur = img_pil.size
                tenseur = transform(img_pil).to(device)

            lbl_path = dossier_labels / f"{img_path.stem}.txt"
            boites_gt, classes_gt = lire_boites_yolo(lbl_path, largeur, hauteur)

            sortie = modele([tenseur])[0]
            scores = sortie["scores"].cpu().numpy()
            labels = sortie["labels"].cpu().numpy()
            boxes = sortie["boxes"].cpu().numpy()

            if len(scores) > 0:
                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])
                best_cls_id = int(labels[best_idx])
                best_label = NOMS_CLASSES[best_cls_id]
                best_box = boxes[best_idx].tolist()
            else:
                best_score = 0.0
                best_label = "rejet"
                best_box = None

            resultats.append({
                "chemin": img_path,
                "nom": img_path.name,
                "boites_gt": boites_gt,
                "classes_gt": [NOMS_CLASSES[c] for c in classes_gt],
                "best_score": best_score,
                "best_label": best_label,
                "best_box": best_box,
            })

            if idx % 16 == 0 or idx == len(images_paths):
                print(f"  Inférence {dossier_split.name}: {idx}/{len(images_paths)}", flush=True)

    return resultats


def determiner_verite_et_prediction(item: dict, seuil: float):
    """
    Applique le seuil de confiance pour obtenir (verite, prediction).
    En présence de plusieurs boîtes vérité terrain, on associe celle ayant le plus fort IoU
    avec la boîte prédite (ou la première boîte en cas de rejet).
    """
    classes_gt = item["classes_gt"]
    boites_gt = item["boites_gt"]

    if not classes_gt:
        verite = "aucun billet"
    elif len(classes_gt) == 1 or item["best_box"] is None:
        verite = classes_gt[0]
    else:
        ious = [calculer_iou(item["best_box"], b_gt) for b_gt in boites_gt]
        verite = classes_gt[int(np.argmax(ious))]

    if item["best_score"] >= seuil and item["best_label"] != "fond":
        prediction = item["best_label"]
    else:
        prediction = "rejet"

    return verite, prediction


def evaluer_seuil(items: list[dict], seuil: float) -> dict:
    """Calcule les taux d'exactitude et de rejet pour un seuil donné."""
    total = len(items)
    corrects = 0
    nb_billets = 0
    rejets_billets = 0
    nb_sans_billet = 0
    rejets_sans_billet = 0

    for item in items:
        verite, pred = determiner_verite_et_prediction(item, seuil)
        if verite == "aucun billet":
            nb_sans_billet += 1
            if pred == "rejet":
                rejets_sans_billet += 1
                corrects += 1
        else:
            nb_billets += 1
            if pred == "rejet":
                rejets_billets += 1
            elif pred == verite:
                corrects += 1

    return {
        "seuil": round(seuil, 2),
        "taux_bonnes_reponses": corrects / total if total else 0.0,
        "taux_rejet_billets": rejets_billets / nb_billets if nb_billets else 0.0,
        "taux_rejet_sans_billet": (
            rejets_sans_billet / nb_sans_billet if nb_sans_billet else None
        ),
        "nb_billets": nb_billets,
        "nb_sans_billet": nb_sans_billet,
    }


def choisir_meilleur_seuil(courbe_valid: list[dict]) -> tuple[float, str]:
    """
    Choisit le seuil sur valid maximisant le taux de bonnes réponses,
    en privilégiant le seuil le plus élevé en cas d'égalité (meilleur rejet).
    """
    meilleur = max(
        courbe_valid,
        key=lambda d: (round(d["taux_bonnes_reponses"], 6), d["seuil"]),
    )
    seuil = meilleur["seuil"]
    acc = meilleur["taux_bonnes_reponses"] * 100
    rej = meilleur["taux_rejet_billets"] * 100
    justification = (
        f"Seuil {seuil:.2f} choisi sur data/valid : meilleur taux de bonnes réponses "
        f"({acc:.1f} %) avec un taux de rejet des vrais billets de {rej:.1f} %."
    )
    return seuil, justification


def tracer_choix_seuil(courbe_valid: list[dict], seuil_choisi: float, sortie: Path) -> None:
    """Trace l'évolution des métriques sur valid en fonction du seuil."""
    seuils = [d["seuil"] for d in courbe_valid]
    acc = [d["taux_bonnes_reponses"] * 100 for d in courbe_valid]
    rej_b = [d["taux_rejet_billets"] * 100 for d in courbe_valid]

    plt.figure(figsize=(8, 5))
    plt.plot(seuils, acc, marker="o", label="Bonnes réponses (%)")
    plt.plot(seuils, rej_b, marker="s", label="Rejet des vrais billets (%)")

    if any(d["taux_rejet_sans_billet"] is not None for d in courbe_valid):
        rej_sb = [
            (d["taux_rejet_sans_billet"] * 100 if d["taux_rejet_sans_billet"] is not None else 0.0)
            for d in courbe_valid
        ]
        plt.plot(seuils, rej_sb, marker="^", label="Rejet sans billet (%)")

    plt.axvline(seuil_choisi, color="red", linestyle="--", label=f"Seuil retenu ({seuil_choisi:.2f})")
    plt.xlabel("Seuil de confiance")
    plt.ylabel("Pourcentage (%)")
    plt.title("Choix du seuil de confiance sur le jeu de validation")
    plt.ylim(-5, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(sortie, dpi=150)
    plt.close()


def tracer_matrice_confusion(y_true: list[str], y_pred: list[str], etiquettes: list[str], sortie: Path) -> np.ndarray:
    """Calcule et sauvegarde la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred, labels=etiquettes)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    noms_affiches = [formater_billet(e) if e in ORDRE_VALEURS else e for e in etiquettes]
    ax.set_xticks(range(len(etiquettes)))
    ax.set_yticks(range(len(etiquettes)))
    ax.set_xticklabels(noms_affiches, rotation=30, ha="right")
    ax.set_yticklabels(noms_affiches)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    ax.set_title("Matrice de confusion sur data/test")

    seuil_couleur = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > seuil_couleur else "black",
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(sortie, dpi=150)
    plt.close()
    return cm


def annoter_et_sauver_erreur(item: dict, verite: str, pred: str, dossier_erreurs: Path) -> str:
    """Annote une image en erreur ou rejetée et la sauvegarde dans resultats/erreurs/."""
    with Image.open(item["chemin"]) as img_pil:
        img_pil = ImageOps.exif_transpose(img_pil).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    if item["best_box"] is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in item["best_box"]]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)

    ligne1 = f"Verite: {formater_billet(verite)} | Pred: {formater_billet(pred)}"
    ligne2 = f"Score: {item['best_score']:.2f} ({item['best_label']})"
    cv2.rectangle(img_bgr, (0, 0), (img_bgr.shape[1], 56), (20, 20, 20), -1)
    cv2.putText(img_bgr, ligne1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    cv2.putText(img_bgr, ligne2, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    nom_sortie = f"err_{item['nom']}"
    cv2.imwrite(str(dossier_erreurs / nom_sortie), img_bgr)
    return nom_sortie


def main() -> None:
    chemin_modele = RACINE / "models" / "modele_billets.pt"
    if not chemin_modele.exists():
        print(f"Erreur : modèle introuvable ({chemin_modele}). Lancez d'abord entrainer.py.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(chemin_modele, map_location=device, weights_only=True)
    classes = checkpoint.get("classes", NOMS_CLASSES)

    modele = construire_modele(nb_classes_avec_fond=len(classes), pre_entraine=False)
    modele.load_state_dict(checkpoint["state_dict"])
    modele.to(device)

    # 1. Balayage du seuil sur VALID uniquement
    print("1/2 — Évaluation sur data/valid...")
    res_valid = inferer_split(modele, RACINE / "data" / "valid", device)
    seuils = [round(0.30 + 0.05 * i, 2) for i in range(14)]
    courbe_valid = [evaluer_seuil(res_valid, s) for s in seuils]

    print("\nTableau VALID par seuil :")
    for d in courbe_valid:
        rej_sb = "N/A" if d["taux_rejet_sans_billet"] is None else f"{d['taux_rejet_sans_billet']*100:.1f}%"
        print(
            f"  seuil={d['seuil']:.2f} | bonnes_rep={d['taux_bonnes_reponses']*100:5.1f}% | "
            f"rejet_billets={d['taux_rejet_billets']*100:5.1f}% | rejet_sans_billet={rej_sb}"
        )

    seuil_choisi, justification = choisir_meilleur_seuil(courbe_valid)
    print("\n" + justification)

    dossier_resultats = RACINE / "resultats"
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    tracer_choix_seuil(courbe_valid, seuil_choisi, dossier_resultats / "choix_seuil.png")

    config = {
        "seuil": seuil_choisi,
        "justification": justification,
        "classes": classes,
    }
    chemin_config = RACINE / "models" / "config.json"
    chemin_config.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Évaluation finale unique sur TEST avec le seuil retenu
    print("\n2/2 — Évaluation finale sur data/test...")
    res_test = inferer_split(modele, RACINE / "data" / "test", device)

    y_true, y_pred = [], []
    erreurs = []
    dossier_erreurs = dossier_resultats / "erreurs"
    dossier_erreurs.mkdir(parents=True, exist_ok=True)
    # Nettoie d'éventuelles anciennes images d'erreur
    for ancien in dossier_erreurs.glob("err_*"):
        ancien.unlink()

    for item in res_test:
        verite, pred = determiner_verite_et_prediction(item, seuil_choisi)
        y_true.append(verite)
        y_pred.append(pred)
        est_correct = (pred == verite) or (verite == "aucun billet" and pred == "rejet")
        if not est_correct:
            fichier_err = annoter_et_sauver_erreur(item, verite, pred, dossier_erreurs)
            erreurs.append({
                "image": item["nom"],
                "fichier_annote": f"resultats/erreurs/{fichier_err}",
                "verite": verite,
                "prediction": pred,
                "score": round(item["best_score"], 4),
                "classe_brute": item["best_label"],
            })

    bilan_test = evaluer_seuil(res_test, seuil_choisi)
    etiquettes = list(ORDRE_VALEURS)
    if "aucun billet" in y_true:
        etiquettes.append("aucun billet")
    etiquettes.append("rejet")

    cm = tracer_matrice_confusion(y_true, y_pred, etiquettes, dossier_resultats / "matrice_confusion.png")
    rapport = classification_report(
        y_true, y_pred, labels=ORDRE_VALEURS, output_dict=True, zero_division=0
    )

    print(f"\nTaux de bonnes réponses sur data/test : {bilan_test['taux_bonnes_reponses']*100:.2f} %")
    print(f"Taux de rejet des vrais billets       : {bilan_test['taux_rejet_billets']*100:.2f} %")
    print(f"Nombre d'erreurs / rejets             : {len(erreurs)} / {len(res_test)}")
    print("\nPrécision et rappel par classe (test) :")
    for cls in ORDRE_VALEURS:
        m = rapport[cls]
        print(
            f"  {formater_billet(cls):9s} : precision={m['precision']*100:5.1f}% | "
            f"rappel={m['recall']*100:5.1f}% | support={int(m['support'])}"
        )

    metriques = {
        "seuil_choisi": seuil_choisi,
        "justification_seuil": justification,
        "validation": {
            "nb_images": len(res_valid),
            "courbe_seuils": courbe_valid,
        },
        "test": {
            "nb_images": len(res_test),
            "taux_bonnes_reponses": round(bilan_test["taux_bonnes_reponses"], 4),
            "taux_rejet_billets": round(bilan_test["taux_rejet_billets"], 4),
            "taux_rejet_sans_billet": bilan_test["taux_rejet_sans_billet"],
            "etiquettes_matrice": etiquettes,
            "matrice_confusion": cm.tolist(),
            "par_classe": {
                cls: {
                    "precision": round(rapport[cls]["precision"], 4),
                    "rappel": round(rapport[cls]["recall"], 4),
                    "f1": round(rapport[cls]["f1-score"], 4),
                    "support": int(rapport[cls]["support"]),
                }
                for cls in ORDRE_VALEURS
            },
            "erreurs": erreurs,
        },
    }
    chemin_metriques = dossier_resultats / "metriques.json"
    chemin_metriques.write_text(json.dumps(metriques, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMétriques sauvegardées dans : {chemin_metriques}")


if __name__ == "__main__":
    main()
