# ReconnCfa — Reconnaissance de billets FCFA (BCEAO)

Application Python de vision par ordinateur permettant de reconnaître la valeur d'un billet FCFA BCEAO (**500 F, 1 000 F, 2 000 F, 5 000 F, 10 000 F**) à partir d'une photo, de tracer son contour avec OpenCV et de rejeter les cas incertains avec le message « Reprends la photo ».

Projet réalisé exclusivement avec des bibliothèques Python open source locales (PyTorch, torchvision, OpenCV, scikit-learn, matplotlib, Pillow, numpy, Gradio) — **sans aucun LLM ni API payante**.

---

## Structure des dossiers

```text
ReconnCfa/
├── demo/                       # Exemples de photos pour tester predire.py sans data/
├── docs/
│   └── EXPLICATIONS.md         # Fiches d'explication pour la soutenance
├── models/
│   ├── modele_billets.pt       # Modèle entraîné (versionné pour exécution hors ligne)
│   └── config.json             # Seuil de confiance retenu sur valid (0.45)
├── resultats/
│   ├── apercu_donnees.jpg      # Échantillons train avant / après augmentation
│   ├── courbes_entrainement.png
│   ├── choix_seuil.png
│   ├── matrice_confusion.png
│   ├── metriques.json
│   ├── RESULTATS.md            # Métriques, matrice de confusion et 3 erreurs analysées
│   └── erreurs/                # Images mal classées ou rejetées annotées
├── src/
│   ├── __init__.py
│   ├── audit_donnees.py        # Audit en lecture seule de data/
│   ├── donnees.py              # Dataset PyTorch, lecture YOLO, augmentations v2
│   ├── apercu_donnees.py       # Génération de resultats/apercu_donnees.jpg
│   ├── modele.py               # Faster R-CNN MobileNetV3-Large 320 FPN
│   └── contour.py              # Détection du quadrilatère OpenCV + repli boîte
├── entrainer.py                # Script d'entraînement + arrêt anticipé
├── evaluer.py                  # Calibration du seuil (valid) + évaluation finale (test)
├── predire.py                  # Script CLI de prédiction hors ligne
├── app.py                      # Interface web Gradio (upload ou webcam)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Provenance du dataset

Les données proviennent d'un jeu de données exporté au **format YOLO** (annotations polygonales normalisées et 1 boîte englobante, réparties en `data/train`, `data/valid` avec 64 images, et `data/test` avec 64 images), combinant des photos prises à la main et des images collectées. Le dossier `data/` est exclu du dépôt Git via `.gitignore` ; des images d'exemple sont fournies dans `demo/` pour exécuter `predire.py` immédiatement.

---

## Installation

Prérequis : Python 3.11+ (testé sous Python 3.11.9 sur CPU Windows).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Commandes

### 1. Prédire sur une photo (ligne de commande)

```powershell
python predire.py demo\billet_5000_0016_jpg.rf.762ad7b0bc916e1340f9d6752263251e.jpg
```

Options utiles :

```powershell
python predire.py photo.jpg --sortie resultat.jpg --sans-fenetre
```

* Si `score >= 0.45` : affiche `Billet de 5 000 F (confiance ... %)` et trace le contour du billet.
* Sinon : affiche `Reprends la photo` sans valeur.

### 2. Lancer l'interface web Gradio (`app.py`)

```powershell
python app.py
```

Permet d'envoyer une image ou d'utiliser la webcam (en appelant directement `predire_image` de `predire.py`).

### 3. Évaluer sur `data/valid` et `data/test` (nécessite `data/`)

```powershell
python evaluer.py
```

### 4. Entraîner le modèle (optionnel, nécessite `data/`)

```powershell
python entrainer.py --epochs 15 --batch 4 --lr 0.005 --sortie models/modele_billets.pt
```

---

## Choix du modèle et justification

1. **Détection avec `fasterrcnn_mobilenet_v3_large_320_fpn`** : la détection localise d'abord le billet dans un cadre contenant mains ou arrière-plan avant de le classer, et fournit la boîte servant de point de départ au tracé du contour. La base MobileNetV3-Large 320 FPN reste exécutable sur CPU local.
2. **Transfert d'apprentissage et backbone gelé** : le backbone pré-entraîné sur COCO est conservé figé pour réutiliser ses détecteurs de bords et textures sans surapprentissage, et seule la tête (`FastRCNNPredictor` à 6 classes : `fond` + 5 billets) est adaptée.
3. **Augmentation de données (`torchvision.transforms.v2`)** : retournement horizontal, légères rotations/translations/zooms (`RandomAffine`), `ColorJitter` et léger flou gaussien sur `train` uniquement.
4. **Seuil de rejet calibré sur `data/valid`** : le seuil `0.45` retenu sur `valid` (84,38 % de bonnes réponses, 4,69 % de rejet) permet de rejeter les détections douteuses sans jamais utiliser `data/test` pour le réglage.

---

## Résultats sur `data/test` (64 images)

Voir le détail complet, la matrice de confusion et les 3 erreurs expliquées dans [resultats/RESULTATS.md](resultats/RESULTATS.md) (issus de [resultats/metriques.json](resultats/metriques.json)) :

* **Taux de bonnes réponses (`data/test`)** : **82,81 %**
* **Taux de rejet des vrais billets (`data/test`)** : **6,25 %**
* **Seuil retenu (`data/valid`)** : **0.45**

---

## Limites connues

* **Fragilité avec une webcam** : le modèle est sensible aux images floues et aux écarts de colorimétrie/éclairage produits par une webcam par rapport aux images d'entraînement, et peut se tromper avec une forte confiance (ex. scores `0.8469` et `0.9654` observés sur des erreurs dans `metriques.json`).
* **Origine des données** : le jeu de données d'entraînement n'a pas été pris avec la webcam de démonstration.
* **Pistes d'amélioration** :
  * ajouter des photos capturées directement avec la webcam cible ;
  * comparer avec une classification d'image entière lorsque le billet remplit la vue ;
  * appliquer une augmentation de données plus agressive (flou directionnel, fortes variations de lumière et de teinte).
