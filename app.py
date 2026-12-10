"""
Interface web Gradio (bonus) pour la reconnaissance de billets FCFA :
upload ou webcam, utilisant directement la fonction predire_image de predire.py.
"""

import cv2
import gradio as gr

from predire import charger_modele_et_config, predire_image

# Charge le modèle et le seuil une seule fois au démarrage (hors ligne)
MODELE, CONFIG, CLASSES, DEVICE = charger_modele_et_config()


def analyser_billet(image_pil):
    """Appelle predire_image et retourne l'image annotée (RGB) ainsi que le message."""
    if image_pil is None:
        return None, "Veuillez envoyer ou capturer une photo."

    resultat = predire_image(image_pil, MODELE, CONFIG, CLASSES, DEVICE)
    image_rgb = cv2.cvtColor(resultat["image_annotee"], cv2.COLOR_BGR2RGB)
    return image_rgb, resultat["message"]


interface = gr.Interface(
    fn=analyser_billet,
    inputs=gr.Image(
        type="pil",
        sources=["upload", "webcam"],
        label="Photo du billet FCFA (import ou webcam)",
    ),
    outputs=[
        gr.Image(type="numpy", label="Image avec contour détecté"),
        gr.Textbox(label="Valeur détectée"),
    ],
    title="ReconnCfa — Reconnaissance de billets FCFA (BCEAO)",
    description=(
        "Importez une photo ou utilisez la webcam pour identifier un billet "
        "(500, 1 000, 2 000, 5 000 ou 10 000 F)."
    ),
)

if __name__ == "__main__":
    interface.launch()
