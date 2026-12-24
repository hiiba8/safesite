import argparse
import json
import os

import cv2
import numpy as np
import torch

from boites import nms
from predire_detection import charger

racine = os.path.join("resultats", "detection")
modele_retenu = "yolo11s"  # provisoire, à fixer d'après la comparaison sur la validation
noms_classes = ("sans_casque", "casque")
couleurs = ((40, 40, 230), (60, 200, 40))  # BGR
cote_max = 1280  # même réduction que preparer_detection.py, donc mêmes conditions que l'évaluation
extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def appareil_disponible():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def modeles_prets():
    """Détecteurs dont les poids et les seuils sont présents dans resultats/detection."""
    if not os.path.isdir(racine):
        return []
    return [n for n in sorted(os.listdir(racine))
            if os.path.exists(os.path.join(racine, n, "seuils.json"))
            and any(os.path.exists(os.path.join(racine, n, f)) for f in ("meilleur.pt", "weights/best.pt"))]


def post_traiter(boites, scores, classes, reglage):
    """NMS puis seuil de chaque classe, dans l'ordre d'evaluer_detection.py."""
    seuils = np.array([reglage["seuil_sans"], reglage["seuil_avec"]])
    # la NMS va du meilleur score au plus faible : une boîte sous les deux seuils n'en supprime aucune utile
    g = scores >= seuils.min()
    boites, scores, classes = boites[g], scores[g], classes[g]
    g = nms(boites, scores, reglage["nms"], None if reglage["commune"] else classes)
    g = g[scores[g] >= seuils[classes[g]]]
    return boites[g], scores[g], classes[g]


class Detecteur:
    def __init__(self, nom=modele_retenu, appareil=None):
        if nom not in modeles_prets():
            raise SystemExit(f"{nom} : poids ou seuils.json absents de {os.path.join(racine, nom)}"
                             f" (prêts : {', '.join(modeles_prets()) or 'aucun'})")
        self.nom = nom
        with open(os.path.join(racine, nom, "seuils.json")) as f:
            self.reglage = json.load(f)["choisi"]
        self.modele = charger(nom, appareil or appareil_disponible(), brut=True)

    def __call__(self, img):
        h, l = img.shape[:2]
        k = min(1, cote_max / max(l, h))
        entree = cv2.resize(img, (round(l * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
        boites, scores, classes = post_traiter(*self.modele(entree), self.reglage)
        eh, el = entree.shape[:2]
        boites = np.clip(boites * [l / el, h / eh, l / el, h / eh], 0, [l, h, l, h])
        return boites, scores, classes


def sortie_metier(image, taille, detections, nom, reglage):
    boites, scores, classes = detections
    sans = int((classes == 0).sum())
    return {
        "image": image,
        "largeur": taille[0],
        "hauteur": taille[1],
        "alerte": sans > 0,
        "personnes_sans_casque": sans,
        "personnes_avec_casque": int((classes == 1).sum()),
        "detections": [{"classe": noms_classes[c], "score": round(float(s), 3),
                        "boite": [round(float(v), 1) for v in b]}
                       for b, s, c in zip(boites, scores, classes)],
        "modele": nom,
        "seuils": {"sans_casque": round(reglage["seuil_sans"], 3), "casque": round(reglage["seuil_avec"], 3),
                   "nms_iou": reglage["nms"], "nms_toutes_classes": reglage["commune"]},
    }


def analyser(detecteur, img, image):
    """Sortie métier et image annotée ; la commande et la démo passent toutes les deux par ici."""
    detections = detecteur(img)
    h, l = img.shape[:2]
    return sortie_metier(image, (l, h), detections, detecteur.nom, detecteur.reglage), annoter(img, detections)


def annoter(img, detections):
    img = img.copy()
    trait = max(1, round(max(img.shape[:2]) / 500))
    police = trait * 0.35 + 0.1
    # les têtes sans casque en dernier, pour qu'aucune boîte verte ne les cache
    for b, s, c in sorted(zip(*detections), key=lambda d: (-d[2], d[1])):
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), couleurs[c], 2 * trait)
        if c == 0:
            texte = f"{s:.2f}"
            (lt, ht), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, police, trait)
            y = y1 - trait if y1 > ht + 4 * trait else y2 + ht + 4 * trait
            cv2.rectangle(img, (x1 - trait, y - ht - 3 * trait), (x1 + lt + trait, y), couleurs[0], -1)
            cv2.putText(img, texte, (x1, y - 2 * trait), cv2.FONT_HERSHEY_SIMPLEX, police, (255, 255, 255), trait,
                        cv2.LINE_AA)
    return img


def lister(chemins):
    images = []
    for c in chemins:
        if os.path.isdir(c):
            images += [os.path.join(c, n) for n in sorted(os.listdir(c))
                       if n.lower().endswith(extensions) and not n.startswith(".")]
        else:
            images.append(c)
    return images


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", help="images ou dossiers")
    p.add_argument("--modele", default=modele_retenu)
    p.add_argument("--sortie", default=os.path.join("resultats", "alertes"))
    p.add_argument("--appareil", default=None)
    args = p.parse_args()

    images = lister(args.images)
    if not images:
        raise SystemExit("Aucune image trouvée")
    bases = [os.path.splitext(os.path.basename(c))[0] for c in images]
    if len(set(bases)) < len(bases):
        raise SystemExit("Deux images portent le même nom : leurs sorties s'écraseraient")
    detecteur = Detecteur(args.modele, args.appareil)
    dossier = os.path.join(args.sortie, args.modele)
    os.makedirs(dossier, exist_ok=True)

    alertes, illisibles = 0, []
    for chemin, base in zip(images, bases):
        img = cv2.imread(chemin)
        if img is None:
            illisibles.append(chemin)
            continue
        resultat, annotee = analyser(detecteur, img, os.path.basename(chemin))
        with open(os.path.join(dossier, base + ".json"), "w") as f:
            json.dump(resultat, f, indent=1, ensure_ascii=False)
        cv2.imwrite(os.path.join(dossier, base + "_annotee.jpg"), annotee)
        alertes += resultat["alerte"]
        print(f"{'ALERTE' if resultat['alerte'] else 'ok    '} | {resultat['personnes_sans_casque']} sans casque,"
              f" {resultat['personnes_avec_casque']} avec | {resultat['image']}", flush=True)
    print(f"\n{alertes} alertes sur {len(images) - len(illisibles)} images | sorties dans {dossier}")
    if illisibles:
        # une image non analysée ne doit pas passer pour une image sans danger
        raise SystemExit("Images illisibles, non analysées : " + ", ".join(illisibles))


if __name__ == "__main__":
    main()
