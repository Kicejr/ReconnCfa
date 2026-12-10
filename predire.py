"""
Script de prédiction sur une photo de billet FCFA :
  python predire.py photo.jpg [--sortie resultat.jpg] [--sans-fenetre]
Charge models/modele_billets.pt et models/config.json sans accès réseau.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Évite un blocage aléatoire du pool OpenMP PyTorch à la fermeture sous Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))

from contour import dessiner_resultat_billet, detecter_quadrilatere_billet
from donnees import NOMS_CLASSES
from modele import construire_modele


def formater_valeur(nom_classe: str) -> str:
    """Formate la valeur du billet (ex: '5000' -> '5 000 F')."""
    if nom_classe.isdigit():
        return f"{int(nom_classe):,} F".replace(",", " ")
    return nom_classe


def charger_modele_et_config(
    chemin_modele: Path = RACINE / "models" / "modele_billets.pt",
    chemin_config: Path = RACINE / "models" / "config.json",
):
    """Charge le modèle entraîné et la configuration (seuil, classes) hors ligne."""
    if not chemin_modele.exists():
        raise FileNotFoundError(f"Modèle introuvable : {chemin_modele}")
    if not chemin_config.exists():
        raise FileNotFoundError(f"Configuration introuvable : {chemin_config}")

    config = json.loads(chemin_config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(chemin_modele, map_location=device, weights_only=True)
    classes = checkpoint.get("classes", config.get("classes", NOMS_CLASSES))

    modele = construire_modele(nb_classes_avec_fond=len(classes), pre_entraine=False)
    modele.load_state_dict(checkpoint["state_dict"])
    modele.to(device)
    modele.eval()
    return modele, config, classes, device


def predire_image(image_source, modele, config: dict, classes: list[str], device) -> dict:
    """
    Prédit le billet présent sur une image (chemin Path/str ou PIL.Image).
    Retourne un dictionnaire avec :
      - accepte (bool)
      - message (str)
      - valeur (str | None)
      - confiance (float)
      - image_annotee (np.ndarray BGR)
      - contour_trouve (bool)
    """
    if isinstance(image_source, (str, Path)):
        chemin = Path(image_source)
        if not chemin.exists() or not chemin.is_file():
            raise FileNotFoundError(f"Image introuvable : {chemin}")
        try:
            with Image.open(chemin) as img:
                img_pil = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Impossible de lire l'image '{chemin}' : {exc}") from exc
    elif isinstance(image_source, Image.Image):
        img_pil = ImageOps.exif_transpose(image_source).convert("RGB")
    else:
        raise ValueError("Source d'image non supportée.")

    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    tenseur = transform(img_pil).to(device)

    with torch.no_grad():
        sortie = modele([tenseur])[0]

    image_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    seuil = float(config.get("seuil", 0.5))

    scores = sortie["scores"].cpu().numpy()
    labels = sortie["labels"].cpu().numpy()
    boxes = sortie["boxes"].cpu().numpy()

    if len(scores) == 0:
        return {
            "accepte": False,
            "message": "Reprends la photo",
            "valeur": None,
            "confiance": 0.0,
            "image_annotee": image_bgr,
            "contour_trouve": False,
        }

    idx_best = int(np.argmax(scores))
    score = float(scores[idx_best])
    cls_id = int(labels[idx_best])
    nom_classe = classes[cls_id] if cls_id < len(classes) else "fond"
    boite = boxes[idx_best]

    if score < seuil or nom_classe == "fond":
        return {
            "accepte": False,
            "message": "Reprends la photo",
            "valeur": None,
            "confiance": score,
            "image_annotee": image_bgr,
            "contour_trouve": False,
        }

    valeur_lisible = formater_valeur(nom_classe)
    pourcent = int(round(score * 100))
    message = f"Billet de {valeur_lisible} (confiance {pourcent} %)"

    polygone = detecter_quadrilatere_billet(image_bgr, boite)
    etiquette = f"{valeur_lisible} ({pourcent}%)"
    image_annotee = dessiner_resultat_billet(image_bgr, boite, etiquette, polygone=polygone)

    return {
        "accepte": True,
        "message": message,
        "valeur": valeur_lisible,
        "confiance": score,
        "image_annotee": image_annotee,
        "contour_trouve": polygone is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconnaissance d'un billet FCFA sur photo")
    parser.add_argument("photo", type=str, help="Chemin vers la photo à analyser")
    parser.add_argument("--sortie", type=str, default=None, help="Chemin pour sauvegarder l'image annotée")
    parser.add_argument("--sans-fenetre", action="store_true", help="Ne pas ouvrir de fenêtre OpenCV")
    args = parser.parse_args()

    try:
        modele, config, classes, device = charger_modele_et_config()
        resultat = predire_image(args.photo, modele, config, classes, device)
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        sys.exit(1)

    print(resultat["message"])

    if args.sortie:
        chemin_sortie = Path(args.sortie)
        chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(chemin_sortie), resultat["image_annotee"])

    if not args.sans_fenetre:
        try:
            cv2.imshow("ReconnCfa - Prediction", resultat["image_annotee"])
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
