"""
Construction du modèle Faster R-CNN (MobileNetV3-Large 320 FPN) pour la détection
des billets FCFA par transfert d'apprentissage.
"""

from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def construire_modele(
    nb_classes_avec_fond: int,
    degeler_fin: bool = False,
    pre_entraine: bool = True,
):
    """
    Construit un Faster R-CNN MobileNetV3-Large 320 FPN adapté à nb_classes_avec_fond.
    - pre_entraine=True : charge les poids COCO pour l'entraînement.
    - pre_entraine=False : n'effectue aucun téléchargement (pour charger un .pt hors ligne).
    - degeler_fin=True : dégèle les 4 derniers blocs du backbone et le FPN (phase 2).
    """
    if pre_entraine:
        modele = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        )
    else:
        modele = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=None,
            weights_backbone=None,
        )

    # Gèle tout le backbone (extracteur de caractéristiques + FPN) par défaut
    for param in modele.backbone.parameters():
        param.requires_grad = False

    # Option phase 2 : dégèle les derniers blocs du backbone et le FPN
    if degeler_fin:
        degeler_derniers_blocs(modele, nb_blocs=4)

    # Remplace la tête de classification/régression pour nos classes (+ fond)
    in_features = modele.roi_heads.box_predictor.cls_score.in_features
    modele.roi_heads.box_predictor = FastRCNNPredictor(in_features, nb_classes_avec_fond)
    return modele


def degeler_derniers_blocs(modele, nb_blocs: int = 4) -> None:
    """Dégèle le FPN et les nb_blocs derniers blocs du corps MobileNetV3."""
    for param in modele.backbone.fpn.parameters():
        param.requires_grad = True

    blocs = list(modele.backbone.body.children())
    for bloc in blocs[-nb_blocs:]:
        for param in bloc.parameters():
            param.requires_grad = True


def obtenir_groupes_parametres(modele, lr_tete: float, facteur_backbone: float = 0.1):
    """
    Sépare les paramètres entraînables en deux groupes :
    - tête (RPN + RoI heads) au learning rate principal lr_tete
    - fin du backbone dégelée à un learning rate beaucoup plus faible
    """
    params_backbone = [p for p in modele.backbone.parameters() if p.requires_grad]
    params_tete = [
        p
        for nom, p in modele.named_parameters()
        if p.requires_grad and not nom.startswith("backbone.")
    ]

    groupes = [{"params": params_tete, "lr": lr_tete}]
    if params_backbone:
        groupes.append({"params": params_backbone, "lr": lr_tete * facteur_backbone})
    return groupes
