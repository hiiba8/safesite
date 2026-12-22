import os
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np

dossier_xml = "data/VOC2028/Annotations"
dossier_img = "data/VOC2028/JPEGImages"
sortie = "data/tetes"
graine = 42
cote = 72  # 64 + 4 px de marge par bord : le recadrage central 64x64 redonne la boîte annotée
marge = 4
max_scut = 10  # têtes gardées par image SCUT-HEAD, train seulement


def lire_boites(numero):
    racine = ET.parse(os.path.join(dossier_xml, numero + ".xml")).getroot()
    taille = (int(racine.find("size/width").text), int(racine.find("size/height").text))
    boites = set()
    for obj in racine.findall("object"):
        classe = obj.find("name").text.strip()
        if classe in ("hat", "person"):
            coords = [int(float(obj.find("bndbox/" + c).text)) for c in ("xmin", "ymin", "xmax", "ymax")]
            boites.add((classe, *coords))
    return taille, sorted(boites)


def decouper(img, x1, y1, x2, y2):
    h, l = img.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, l), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return None
    # INTER_AREA évite le repliement en réduction, mais donne des blocs en agrandissement
    interp = cv2.INTER_AREA if min(x2 - x1, y2 - y1) > cote else cv2.INTER_LINEAR
    ex, ey = (x2 - x1) / (cote - 2 * marge), (y2 - y1) / (cote - 2 * marge)
    mx, my = round(marge * ex), round(marge * ey)
    haut, bas = max(my - y1, 0), max(y2 + my - h, 0)
    gauche, droite = max(mx - x1, 0), max(x2 + mx - l, 0)
    zone = img[max(y1 - my, 0):y2 + my, max(x1 - mx, 0):x2 + mx]
    if haut or bas or gauche or droite:
        zone = cv2.copyMakeBorder(zone, haut, bas, gauche, droite, cv2.BORDER_REPLICATE)
    return cv2.resize(zone, (cote, cote), interpolation=interp)


def preparer(nom, images):
    with open("splits/" + nom + ".txt") as f:
        numeros = f.read().split()
    tirage = random.Random(graine)
    vignettes, sans_casque, scut, surfaces = [], [], [], []
    ecartees = []
    for numero in numeros:
        # les boîtes sont dans le repère du fichier brut, sans rotation EXIF
        img = cv2.imread(os.path.join(dossier_img, images[numero]),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        taille, boites = lire_boites(numero)
        if img is None or (img.shape[1], img.shape[0]) != taille:
            ecartees.append(numero)
            continue
        est_scut = numero.startswith(("PartA", "PartB"))
        if nom == "train" and est_scut and len(boites) > max_scut:
            boites = tirage.sample(boites, max_scut)
        for classe, x1, y1, x2, y2 in boites:
            tete = decouper(img, x1, y1, x2, y2)
            if tete is None:
                continue
            vignettes.append(tete[..., ::-1])
            sans_casque.append(classe == "person")
            scut.append(est_scut)
            surfaces.append((x2 - x1) * (y2 - y1))

    sans_casque, scut = np.array(sans_casque), np.array(scut)
    np.save(os.path.join(sortie, nom + "_images.npy"), np.stack(vignettes))
    np.savez(os.path.join(sortie, nom + "_infos.npz"),
             sans_casque=sans_casque, scut=scut, surface=np.array(surfaces))
    print(nom, ":", len(numeros) - len(ecartees), "images,", len(vignettes), "têtes")
    print("  avec casque :", (~sans_casque).sum(),
          "| sans casque hors SCUT :", (sans_casque & ~scut).sum(),
          "| sans casque SCUT :", (sans_casque & scut).sum())
    if ecartees:
        print("  images écartées (illisibles ou taille différente du XML) :", len(ecartees), ecartees[:5])


if __name__ == "__main__":
    if not os.path.isdir(dossier_img):
        raise SystemExit("Dossier introuvable : " + os.path.abspath(dossier_img))
    images = {os.path.splitext(n)[0]: n for n in os.listdir(dossier_img) if not n.startswith(".")}
    os.makedirs(sortie, exist_ok=True)
    for nom in ("train", "val"):
        preparer(nom, images)
