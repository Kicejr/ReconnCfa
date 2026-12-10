# Explications pour la soutenance orale — ReconnCfa

Ce guide résume le rôle de chaque fichier, le fonctionnement de ses blocs clés et 15 questions fréquentes du jury.

---

## 1. Rôle et explication des fichiers

### `src/donnees.py`
**Rôle** : Charge les photos et leurs annotations YOLO (polygones ou boîtes) dans un `Dataset` PyTorch en corrigeant l'orientation EXIF, puis applique les augmentations de données uniquement sur le jeu d'entraînement.

* **`NOMS_CLASSES = ["fond", "1000", "10000", "2000", "500", "5000"]`** : correspond aux identifiants `0..4` découverts lors de l'audit, décalés de `+1` car Faster R-CNN réserve l'indice `0` à la classe `fond`.
* **`lire_boites_yolo`** : lit chaque ligne `.txt`. Si elle contient 4 coordonnées `(xc, yc, w, h)`, elle les convertit en `[x1, y1, x2, y2]` en pixels ; si elle contient un polygone `(x1, y1, ..., xN, yN)`, elle prend son rectangle englobant (`min`/`max`). Les micro-boîtes `< 4 px` (artefacts d'annotation) sont filtrées pour éviter des boîtes dégénérées.
* **`construire_transforms(est_train)`** : utilise `torchvision.transforms.v2` car il transforme à la fois l'image et les boîtes `BoundingBoxes` lors des rotations/translations/retournements. `ClampBoundingBoxes` et `SanitizeBoundingBoxes` garantissent des coordonnées valides après transformation.
* **`BilletDataset.__getitem__`** : applique `ImageOps.exif_transpose` (indispensable pour les photos de téléphone qui stockent l'orientation dans les métadonnées EXIF). En cas de label vide, retourne un tenseur `boxes` de forme `(0, 4)` et `labels` `int64` vide, format attendu par `torchvision`.
* **`collate_fn` et `get_loaders`** : `collate_fn` renvoie des listes car deux photos peuvent contenir un nombre différent de boîtes ou avoir des résolutions différentes. `num_workers=0` assure la compatibilité et la stabilité sous Windows. `data/test` est isolé dans `get_test_loader` et n'est jamais appelé pendant l'entraînement.

### `src/modele.py`
**Rôle** : Construit l'architecture de détection `fasterrcnn_mobilenet_v3_large_320_fpn` adaptée à nos 5 valeurs de billets (+ fond), avec option de chargement hors ligne.

* **`construire_modele`** :
  * En entraînement (`pre_entraine=True`), charge les poids COCO pré-entraînés.
  * En prédiction/évaluation (`pre_entraine=False`), passe `weights=None, weights_backbone=None` pour ne faire aucun téléchargement internet le jour de la démo.
  * Gèle tous les paramètres de `modele.backbone` (`requires_grad = False`) pour conserver les filtres visuels généraux appris sur COCO.
  * Remplace `modele.roi_heads.box_predictor` par un `FastRCNNPredictor(in_features, nb_classes_avec_fond)` afin de prédire nos 6 classes au lieu des 91 classes COCO.
* **`degeler_derniers_blocs` et `obtenir_groupes_parametres`** : prévus pour une éventuelle phase 2 (affinage du FPN et des 4 derniers blocs avec un `lr` 10× plus petit). Lors des tests sur `valid`, l'affinage n'a pas amélioré la précision par rapport au backbone gelé (84,4 % -> 68,8 %), donc le modèle final retenu utilise le backbone gelé.

### `entrainer.py`
**Rôle** : Exécute la boucle d'entraînement et de validation sur `data/train` et `data/valid`, sauvegarde uniquement le meilleur modèle selon la perte de validation et trace les courbes de perte.

* **`fixer_graine(42)`** : fixe les graines Python, NumPy et PyTorch pour la reproductibilité.
* **`executer_epoch_train`** : envoie les images et cibles sur CPU/GPU, obtient `loss_dict = modele(images, cibles)`, somme les 4 pertes Faster R-CNN (classification RPN, régression RPN, classification RoI, régression RoI), puis applique `zero_grad()`, `backward()` et `step()` avec `SGD(momentum=0.9, weight_decay=5e-4)`.
* **`evaluer_perte_validation`** : en `torchvision`, Faster R-CNN ne renvoie le dictionnaire de pertes qu'en mode `modele.train()`. On le laisse donc en `train()` sous `with torch.no_grad():` sans appeler `backward()` ni `step()` (les couches `FrozenBatchNorm2d` du backbone restent figées).
* **Sauvegarde et arrêt anticipé** : sauvegarde `models/modele_billets.pt` uniquement quand `perte_va` bat le record précédent, et arrête si aucune amélioration n'apparaît pendant `patience = 4` epochs.

### `evaluer.py`
**Rôle** : Calibre le seuil de confiance exclusivement sur `data/valid`, puis évalue le modèle une seule fois sur `data/test` et sauvegarde toutes les métriques et erreurs.

* **`inferer_split`** : passe chaque image une fois dans le modèle en mode `eval()` et conserve la détection au score maximal (`argmax(scores)`).
* **`determiner_verite_et_prediction`** : applique le seuil. Si `score < seuil`, la prédiction vaut `"rejet"`. Sur les quelques images contenant plusieurs billets annotés, la vérité est associée à la boîte terrain ayant le plus grand `IoU` avec la boîte prédite.
* **Balayage sur `valid` (0.30 à 0.95)** : choisit le seuil maximisant le taux de bonnes réponses (en prenant le plus élevé en cas d'égalité pour mieux rejeter les cas douteux) et l'écrit dans `models/config.json`.
* **Évaluation sur `test`** : calcule taux de bonnes réponses, taux de rejet, matrice de confusion (`sklearn.metrics.confusion_matrix` incluant la colonne `rejet`), précision/rappel par classe, et sauve les images erronées annotées dans `resultats/erreurs/`.

### `src/contour.py`
**Rôle** : Cherche le contour polygonal réel du billet à l'intérieur de la boîte prédite à l'aide d'OpenCV, avec repli propre sur le rectangle si le contour est masqué ou fragmenté.

* **`extraire_roi_avec_marge`** : découpe la zone autour de la boîte détectée avec 5 % de marge, bornée aux dimensions de l'image.
* **`detecter_quadrilatere_billet`** : passe la ROI en niveaux de gris, applique un flou gaussien `(5, 5)`, détecte les bords avec `Canny(40, 140)`, ferme les petits trous avec une fermeture morphologique `(5, 5)`, extrait le plus grand contour externe et tente une approximation polygonale `approxPolyDP` pour plusieurs tolérances (`0.02` à `0.05`). Si le résultat est un quadrilatère convexe couvrant au moins 25 % de l'aire de la boîte, ses coordonnées sont replacées dans l'image complète.
* **`dessiner_resultat_billet`** : trace le polygone vert si trouvé, sinon le rectangle englobant, puis ajoute un bandeau lisible avec la valeur et la confiance.

### `predire.py`
**Rôle** : Script CLI (`python predire.py photo.jpg`) qui charge le modèle et le seuil hors ligne, prédit la valeur du billet et affiche/enregistre l'image annotée (ou « Reprends la photo »).

* **`charger_modele_et_config`** : lit `models/config.json` et charge `models/modele_billets.pt` avec `pre_entraine=False` (100 % hors ligne).
* **`predire_image`** : fonction réutilisable (appelée aussi par l'interface Gradio `app.py` sans duplication) qui corrige l'orientation EXIF, exécute l'inférence, compare le meilleur score au seuil et appelle `src/contour.py`.
* **Gestion des erreurs** : attrape les erreurs de fichier absent, image illisible ou modèle manquant pour afficher un message clair sans traceback brut.

---

## 2. Points vérifiés pour la lisibilité du code

L'ensemble des scripts reste court, modulaire et sans abstraction superflue. Un point technique mérite d'être signalé et connu pour l'oral :
1. `os.environ.setdefault("OMP_NUM_THREADS", "1")` en tête de `predire.py` et `evaluer.py` : évite un blocage aléatoire du pool de threads OpenMP de PyTorch lors de la fermeture du processus sous Windows.
2. `cible["boxes"] = cible["boxes"].as_subclass(torch.Tensor)` dans `src/donnees.py` : reconvertit l'objet `tv_tensors.BoundingBoxes` utilisé par `transforms.v2` en tenseur PyTorch standard attendu par Faster R-CNN.

---

## 3. 15 questions probables du jury et réponses courtes

1. **Pourquoi avoir choisi la détection (Faster R-CNN) plutôt qu'une simple classification d'image ?**
   Parce que sur une photo réelle, le billet peut être petit, tenu en main ou posé sur un fond encombré : la détection localise d'abord le billet avant de le classer, et fournit la zone précise pour tracer son contour.

2. **Pourquoi `fasterrcnn_mobilenet_v3_large_320_fpn` ?**
   Il combine un détecteur à deux étages précis (Faster R-CNN + FPN) avec un backbone léger (MobileNetV3-Large) et une entrée autour de 320 px, ce qui permet de l'exécuter sur CPU sans GPU.

3. **Qu'est-ce que le transfert d'apprentissage et pourquoi geler le backbone ?**
   On réutilise des poids déjà entraînés sur COCO (qui savent déjà détecter bords, coins et textures). Geler le backbone évite le surapprentissage sur notre petit jeu de 512 images ; on n'entraîne que le RPN et la tête de prédiction.

4. **Pourquoi avoir ajouté `+ 1` aux identifiants de classes ?**
   Dans `torchvision` Faster R-CNN, la classe `0` est obligatoirement réservée au fond (`background`). Nos 5 valeurs de billets occupent donc les indices `1` à `5`.

5. **À quoi servent les 4 pertes additionnées dans `entrainer.py` ?**
   Faster R-CNN calcule deux pertes pour le RPN (objet vs fond, et décalage d'ancre) et deux pertes pour la tête RoI (classification des 6 classes, et raffinement des coordonnées de la boîte). Leur somme optimise simultanément localisation et classification.

6. **Pourquoi laisser `modele.train()` lors du calcul de la perte de validation ?**
   Dans `torchvision`, en mode `eval()`, Faster R-CNN retourne les boîtes prédites et non le dictionnaire de pertes. On garde donc `train()` sous `torch.no_grad()` pour obtenir la perte de validation sans calculer de gradients ni modifier les poids.

7. **Qu'est-ce que l'IoU (Intersection over Union) ?**
   C'est le rapport entre l'aire d'intersection de deux boîtes et l'aire de leur union, compris entre `0` et `1`. On l'utilise dans `evaluer.py` pour associer la boîte prédite à la bonne boîte terrain lorsqu'une photo contient plusieurs billets.

8. **Comment interpréter le score retourné par Faster R-CNN ?**
   C'est la probabilité softmax associée à la classe gagnante sur la région proposée, comprise entre `0` et `1`.

9. **Comment avez-vous choisi le seuil `0.45` et pourquoi jamais sur `data/test` ?**
   On l'a choisi uniquement sur `data/valid` pour éviter toute fuite de données. `0.45` donne le meilleur taux de bonnes réponses sur `valid` (`84,38 %`) avec seulement `4,69 %` de rejet, tout en filtrant les détections très incertaines.

10. **Que se passe-t-il si on prend une table vide en photo ?**
    Les propositions de régions ont un score faible pour les 5 classes de billets (sous `0.45`, comme vérifié sur nos 3 tests sans billet). `predire.py` affiche alors « Reprends la photo ».

11. **Pourquoi appliquer les augmentations uniquement sur `train` ?**
    L'augmentation simule des variations (lumière, flou, inclinaison) pour aider le modèle à généraliser. `valid` et `test` doivent refléter de vraies photos non modifiées pour mesurer la performance réelle.

12. **Pourquoi corriger l'orientation EXIF des photos ?**
    Les téléphones enregistrent souvent l'image dans le capteur à l'horizontale avec un tag EXIF de rotation. Sans `ImageOps.exif_transpose`, OpenCV ou PIL peuvent charger la photo couchée ou à l'envers.

13. **Comment fonctionne `src/contour.py` et que fait-il si des doigts cachent un coin ?**
    Il cherche le plus grand quadrilatère convexe via Canny + `findContours` + `approxPolyDP` dans la boîte détectée. Si les doigts cassent les bords du billet, la condition de 4 sommets ou de surface échoue et le script se replie proprement sur le rectangle de Faster R-CNN sans planter.

14. **Pourquoi avez-vous utilisé des boîtes englobantes alors que les labels étaient des polygones ?**
    L'audit a révélé que les annotations Roboflow étaient des polygones YOLO. Prendre le rectangle englobant (`min/max` des sommets) permet d'entraîner Faster R-CNN sans ré-annoter les 640 images.

15. **Quelles sont les principales limites du modèle actuel ?**
    La précision sur `data/test` est de `82,81 %` (surtout sensible aux photos très sombres, aux doigts masquant les chiffres et aux liasses multi-billets), et `data/valid` / `data/test` ne contenaient pas d'images sans billet annotées. Pour la démo, il faut viser un billet bien à plat, éclairé et seul dans le cadre.
