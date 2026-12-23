import argparse
import json
import os
import shutil
import zipfile

import cv2
import numpy as np
from PIL import Image

from boites import xyxy_vers_yolo
from preparer_tetes import dossier_img, lire_boites

sortie = "data/detection"
cote_max = 1280  # au-dessus de la taille d'entrée des détecteurs (960)
classes = {"person": 0, "hat": 1}  # 0 = sans casque


def exporter(nom, images):
    with open("splits/" + nom + ".txt") as f:
        numeros = f.read().split()
    for sous in ("images", "labels"):
        shutil.rmtree(os.path.join(sortie, sous, nom), ignore_errors=True)
        os.makedirs(os.path.join(sortie, sous, nom))
    infos, ecartees = {}, []
    for numero in numeros:
        source = os.path.join(dossier_img, images[numero])
        img = cv2.imread(source, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        (l, h), annotees = lire_boites(numero)
        if img is None or (img.shape[1], img.shape[0]) != (l, h):
            ecartees.append(numero)
            continue
        boites = np.array([a[1:] for a in annotees], float).reshape(-1, 4)
        boites = np.clip(boites, 0, [l, h, l, h])
        valides = (boites[:, 2:] > boites[:, :2]).all(axis=1)
        boites = boites[valides]
        c = np.array([classes[a[0]] for a in annotees], int)[valides]
        surfaces = (boites[:, 2:] - boites[:, :2]).prod(axis=1)

        with Image.open(source) as brute:
            tournee = brute.getexif().get(274, 1) != 1
            jpeg = brute.format == "JPEG"
        cible = os.path.join(sortie, "images", nom, numero + ".jpg")
        k = min(1, cote_max / max(l, h))
        # Ultralytics applique la rotation EXIF alors que les boîtes sont dans le repère brut :
        # réécrire l'image supprime l'EXIF
        if k < 1 or tournee or not jpeg:
            if k < 1:
                img = cv2.resize(img, (round(l * k), round(h * k)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(cible, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            shutil.copyfile(source, cible)
        nh, nl = img.shape[:2]
        boites = boites * [nl / l, nh / h, nl / l, nh / h]
        with open(os.path.join(sortie, "labels", nom, numero + ".txt"), "w") as f:
            for classe, b in zip(c, xyxy_vers_yolo(boites, nl, nh)):
                f.write(f"{classe} " + " ".join(f"{v:.6f}" for v in b) + "\n")
        infos[numero] = {"largeur": nl, "hauteur": nh, "scut": numero.startswith(("PartA", "PartB")),
                         "boites": boites.round(2).tolist(), "classes": c.tolist(),
                         "surfaces": surfaces.tolist()}  # surface dans l'image d'origine
    with open(os.path.join(sortie, nom + ".json"), "w") as f:
        json.dump(infos, f)
    toutes = [c for i in infos.values() for c in i["classes"]]
    print(f"{nom} : {len(infos)} images | {toutes.count(0)} sans casque, {toutes.count(1)} avec"
          f" | {sum(not i['classes'] for i in infos.values())} images sans tête"
          f" | {max(len(i['classes']) for i in infos.values())} têtes au plus")
    if ecartees:
        print("  images écartées (illisibles ou taille différente du XML) :", len(ecartees), ecartees[:5])


def archiver(ensembles):
    chemin = "data/safesite_detection.zip"
    with zipfile.ZipFile(chemin, "w", zipfile.ZIP_STORED) as z:  # le JPEG ne se compresse plus
        for nom in ensembles:
            z.write(os.path.join(sortie, nom + ".json"), nom + ".json")
            for sous in ("images", "labels"):
                dossier = os.path.join(sortie, sous, nom)
                for fichier in sorted(os.listdir(dossier)):
                    z.write(os.path.join(dossier, fichier), f"{sous}/{nom}/{fichier}")
    print(f"{chemin} : {os.path.getsize(chemin) / 1e6:.0f} Mo")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ensembles", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    ensembles = p.parse_args().ensembles
    if not os.path.isdir(dossier_img):
        raise SystemExit("Dossier introuvable : " + os.path.abspath(dossier_img))
    images = {os.path.splitext(n)[0]: n for n in os.listdir(dossier_img) if not n.startswith(".")}
    for nom in ensembles:
        exporter(nom, images)
    if "test" not in ensembles:
        archiver(ensembles)
