# Résultats — Reconnaissance de billets FCFA

Toutes les métriques ci-dessous proviennent directement de [metriques.json](metriques.json) (évaluation sur 64 images de `data/valid` pour le choix du seuil, puis évaluation unique sur 64 images de `data/test`).

## 1. Courbes d'entraînement

Modèle : `fasterrcnn_mobilenet_v3_large_320_fpn` (poids COCO, backbone gelé, tête `FastRCNNPredictor` à 6 classes).

![Courbes d'entraînement](courbes_entrainement.png)

## 2. Choix du seuil de confiance sur `data/valid` (64 images)

* **Seuil retenu** : **`0.45`** (enregistré dans [models/config.json](../models/config.json)).
* **Taux de bonnes réponses sur `valid`** : **84,38 %** (`0.84375`).
* **Taux de rejet des vrais billets sur `valid`** : **4,69 %** (`0.046875`).
* **Images sans billet dans `valid`** : `0` (`taux_rejet_sans_billet` non applicable).
* Compromis : entre `0.30` et `0.45`, le taux de bonnes réponses reste maximal (`84,38 %`). Prendre `0.45` permet de rejeter les détections peu sûres tout en limitant les rejets de vrais billets à `4,69 %`.

![Choix du seuil](choix_seuil.png)

## 3. Évaluation finale sur `data/test` (64 images)

| Indicateur | Valeur |
| --- | --- |
| Nombre d'images testées | 64 |
| Taux de bonnes réponses | **82,81 %** |
| Taux de rejet des vrais billets | **6,25 %** |
| Nombre d'erreurs / rejets | 11 sur 64 |

### Précision et rappel par classe

| Billet | Précision | Rappel | F1-score | Support |
| --- | --- | --- | --- | --- |
| **500 F** | 94,12 % | 88,89 % | 91,43 % | 18 |
| **1 000 F** | 81,82 % | 69,23 % | 75,00 % | 13 |
| **2 000 F** | 93,33 % | 82,35 % | 87,50 % | 17 |
| **5 000 F** | 100,00 % | 88,89 % | 94,12 % | 9 |
| **10 000 F** | 66,67 % | 85,71 % | 75,00 % | 7 |

### Matrice de confusion

Lignes = vérité terrain, colonnes = prédiction (`rejet` = score < `0.45`).

| Vérité \ Prédiction | 500 F | 1 000 F | 2 000 F | 5 000 F | 10 000 F | rejet |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **500 F** | **16** | 2 | 0 | 0 | 0 | 0 |
| **1 000 F** | 1 | **9** | 0 | 0 | 2 | 1 |
| **2 000 F** | 0 | 0 | **14** | 0 | 1 | 2 |
| **5 000 F** | 0 | 0 | 0 | **8** | 0 | 1 |
| **10 000 F** | 0 | 0 | 1 | 0 | **6** | 0 |

![Matrice de confusion](matrice_confusion.png)

## 4. Analyse de 3 erreurs instructives

Les images annotées sont enregistrées dans [resultats/erreurs/](erreurs/).

1. **Confusion 10 000 F → 2 000 F (`score = 0.8469`)** — [err_billet_10000_0065_jpg.rf.4f4249cb95b673e32facc603b4a9ecb0.jpg](erreurs/err_billet_10000_0065_jpg.rf.4f4249cb95b673e32facc603b4a9ecb0.jpg)
   * **Ce qu'on observe** : le billet de 10 000 F est photographié en pénombre sous une lumière chaude jaunâtre, incliné, avec les doigts qui masquent les bords droit et gauche sur un fond sombre.
   * **Cause** : la dominante sombre/bleutée du centre du billet en basse lumière ressemble visuellement au verso du 2 000 F, et la valeur `10000` est peu lisible.

2. **Confusion 500 F → 1 000 F (`score = 0.9654`)** — [err_billet_500_1000_5000_0026_jpg.rf.de60a2efe2e1977aadac9a3682b777ff.jpg](erreurs/err_billet_500_1000_5000_0026_jpg.rf.de60a2efe2e1977aadac9a3682b777ff.jpg)
   * **Ce qu'on observe** : photo sombre en gros plan avec plusieurs billets tenus ensemble ; les doigts masquent le haut et le côté droit du billet de 500 F, et d'autres billets apparaissent juste derrière dans la même boîte.
   * **Cause** : les teintes orangées/brunes en faible luminosité et le chevauchement de plusieurs billets dans le cadre rapprochent la zone détectée d'un billet de 1 000 F.

3. **Rejet sur liasse de billets 5 000 F (`score = 0.2905 < 0.45`)** — [err_imgi_119_TOGO-BCEAO-BILLET-DE-BANQUE-5000-Francs-CFA_webp.rf.ad19874e6f9c3bb09a2b3260b03dda90.jpg](erreurs/err_imgi_119_TOGO-BCEAO-BILLET-DE-BANQUE-5000-Francs-CFA_webp.rf.ad19874e6f9c3bb09a2b3260b03dda90.jpg)
   * **Ce qu'on observe** : image web montrant une liasse de plusieurs billets de 5 000 F en éventail ; la boîte détectée englobe plusieurs billets superposés.
   * **Cause** : la superposition des billets fait chuter le score maximal (`0.2905`) sous le seuil (`0.45`), ce qui déclenche le rejet (« Reprends la photo ») sur une scène multi-billets hors périmètre.

## 5. Limites connues

* **Fragilité sur webcam** : le modèle devient sensible avec une webcam (images floues par flou de mouvement, balance des couleurs et éclairage différents de l'entraînement) et se trompe parfois avec une forte confiance (comme le montre déjà `score = 0.9654` et `0.8469` sur des erreurs du jeu de test).
* **Domaine d'entraînement différent** : le jeu de données d'entraînement (export au format YOLO) n'a pas été capturé avec cette webcam ; le décalage de caméra et de lumière dégrade la généralisation en direct.
* **Pistes d'amélioration** :
  * enrichir l'entraînement avec de vraies photos prises par la webcam cible dans les conditions de la démonstration ;
  * tester une approche par classification d'image entière lorsque le billet occupe l'essentiel du cadre ;
  * renforcer l'augmentation de données (flou de mouvement, variations plus fortes de teinte, luminosité et contraste).
