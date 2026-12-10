"""
Détection du contour réel du billet à l'intérieur de la boîte prédite par Faster R-CNN,
avec repli automatique sur le rectangle englobant si aucun quadrilatère fiable n'est trouvé.
"""

import cv2
import numpy as np


def extraire_roi_avec_marge(image_bgr: np.ndarray, boite, marge: float = 0.05):
    """
    Découpe la zone d'intérêt (ROI) autour de la boîte [x1, y1, x2, y2]
    en ajoutant une petite marge proportionnelle.
    Retourne (roi, (rx1, ry1, rx2, ry2)).
    """
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in boite]
    dx = (x2 - x1) * marge
    dy = (y2 - y1) * marge

    rx1 = max(0, int(round(x1 - dx)))
    ry1 = max(0, int(round(y1 - dy)))
    rx2 = min(w_img, int(round(x2 + dx)))
    ry2 = min(h_img, int(round(y2 + dy)))

    if rx2 <= rx1 or ry2 <= ry1:
        return None, (0, 0, 0, 0)

    return image_bgr[ry1:ry2, rx1:rx2], (rx1, ry1, rx2, ry2)


def detecter_quadrilatere_billet(
    image_bgr: np.ndarray,
    boite,
    marge: float = 0.05,
    ratio_surface_min: float = 0.25,
):
    """
    Cherche un contour quadrilatère représentant le billet dans la ROI de la boîte.
    Retourne un tableau numpy (4, 1, 2) en coordonnées image complète, ou None en cas d'échec.
    """
    roi, (rx1, ry1, _, _) = extraire_roi_avec_marge(image_bgr, boite, marge=marge)
    if roi is None or roi.size == 0:
        return None

    x1, y1, x2, y2 = [float(v) for v in boite]
    surface_boite = max(1.0, (x2 - x1) * (y2 - y1))

    # Pipeline OpenCV classique : gris -> flou -> Canny -> fermeture -> contours
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, (5, 5), 0)
    bords = cv2.Canny(flou, 40, 140)
    noyau = np.ones((5, 5), np.uint8)
    bords = cv2.morphologyEx(bords, cv2.MORPH_CLOSE, noyau)

    contours, _ = cv2.findContours(bords, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    plus_grand = max(contours, key=cv2.contourArea)
    perimetre = cv2.arcLength(plus_grand, True)
    if perimetre <= 0:
        return None

    # Essaie quelques tolérances pour obtenir un quadrilatère convexe
    for facteur in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(plus_grand, facteur * perimetre, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            surface_poly = cv2.contourArea(approx)
            if surface_poly >= ratio_surface_min * surface_boite:
                # Replace les points dans le repère de l'image d'origine
                approx_image = approx.copy()
                approx_image[:, 0, 0] += rx1
                approx_image[:, 0, 1] += ry1
                return approx_image

    return None


def dessiner_resultat_billet(
    image_bgr: np.ndarray,
    boite,
    texte: str,
    polygone=None,
    couleur=(0, 220, 0),
) -> np.ndarray:
    """
    Dessine sur une copie de l'image soit le polygone détecté, soit le rectangle de repli,
    ainsi que l'étiquette (valeur + confiance).
    """
    sortie = image_bgr.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in boite]

    if polygone is not None:
        cv2.polylines(sortie, [polygone], isClosed=True, color=couleur, thickness=3)
    else:
        cv2.rectangle(sortie, (x1, y1), (x2, y2), couleur, 3)

    # Bandeau lisible pour le texte au-dessus (ou en haut) de la boîte
    police = cv2.FONT_HERSHEY_SIMPLEX
    echelle = 0.7
    epaisseur = 2
    (tw, th), _ = cv2.getTextSize(texte, police, echelle, epaisseur)

    tx = max(4, x1)
    ty = y1 - 10 if y1 - th - 14 >= 0 else y1 + th + 12
    cv2.rectangle(
        sortie,
        (tx - 4, ty - th - 6),
        (tx + tw + 6, ty + 6),
        couleur,
        -1,
    )
    cv2.putText(sortie, texte, (tx, ty), police, echelle, (0, 0, 0), epaisseur, cv2.LINE_AA)
    return sortie
