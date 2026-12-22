import os
import csv
import random
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dossier_xml = "data/VOC2028/Annotations"
dossier_img = "data/VOC2028/JPEGImages"
graine = 42
cote = 16
v_min = 60  # en dessous, la teinte n'est plus fiable

# teintes OpenCV (0-179) des casques courants
teintes = [(0, 35), (90, 130), (170, 179)]  # rouge-orange-jaune, bleu, rouge

grille_haut = [0.3, 0.4, 0.5, 0.6, 0.7]
grille_s_min = [80, 100, 120, 140, 160, 180, 200]
grille_v_blanc = [None, 160, 180, 200, 220]  # None : le blanc n'est pas compté
s_max_blanc = 40
seuils = np.round(np.arange(0.05, 1.0, 0.05), 2)


def lire_split(nom):
    with open("splits/" + nom + ".txt") as f:
        return f.read().split()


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


def charger(numeros, images):
    vignettes, labels, surfaces, sources = [], [], [], []
    ecartees = []
    for numero in numeros:
        # les boîtes sont dans le repère du fichier brut, sans rotation EXIF
        img = cv2.imread(os.path.join(dossier_img, images[numero]),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        taille, boites = lire_boites(numero)
        if img is None or (img.shape[1], img.shape[0]) != taille:
            ecartees.append(numero)
            continue
        for classe, x1, y1, x2, y2 in boites:
            tete = img[max(y1, 0):y2, max(x1, 0):x2]
            if tete.size == 0:
                continue
            vignettes.append(cv2.resize(tete, (cote, cote), interpolation=cv2.INTER_AREA))
            labels.append(classe == "hat")
            surfaces.append((x2 - x1) * (y2 - y1))
            sources.append(numero.startswith("PartB"))
    if ecartees:
        print("  images écartées (illisibles ou taille différente du XML) :", len(ecartees), ecartees[:5])
    return np.array(vignettes), np.array(labels), np.array(surfaces), np.array(sources)


def en_hsv(vignettes):
    return cv2.cvtColor(vignettes.reshape(-1, cote, 3), cv2.COLOR_BGR2HSV).reshape(-1, cote, cote, 3)


def part_coloree(hsv, haut, s_min, v_blanc):
    # les bords de la boîte contiennent surtout du fond
    zone = hsv[:, :round(haut * cote), 2:-2]
    h, s, v = zone[..., 0], zone[..., 1], zone[..., 2]
    bonne_teinte = np.zeros(h.shape, dtype=bool)
    for debut, fin in teintes:
        bonne_teinte |= (h >= debut) & (h <= fin)
    masque = bonne_teinte & (s >= s_min) & (v >= v_min)
    if v_blanc is not None:
        masque |= (s <= s_max_blanc) & (v >= v_blanc)
    return masque.mean(axis=(1, 2))


def mesurer(casque, predit):
    vp, fp = (casque & predit).sum(), (~casque & predit).sum()
    fn, vn = (casque & ~predit).sum(), (~casque & ~predit).sum()

    def prf(bons, faux, rates):
        p = bons / (bons + faux) if bons + faux else 0.0
        r = bons / (bons + rates) if bons + rates else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    sans, avec = prf(vn, fn, fp), prf(vp, fp, fn)
    return {"sans": sans, "avec": avec, "f1_macro": (sans[2] + avec[2]) / 2,
            "matrice": [[int(vn), int(fp)], [int(fn), int(vp)]]}


def afficher(nom, casque, predit, lignes):
    m = mesurer(casque, predit)
    print("\n" + nom, "(" + str((~casque).sum()), "sans casque,", casque.sum(), "avec)")
    for classe, cle in [("sans casque", "sans"), ("avec casque", "avec")]:
        if (casque == (cle == "avec")).sum() == 0:
            continue
        p, r, f = m[cle]
        print("  " + classe, "| précision", format(p, ".3f"), "| rappel", format(r, ".3f"), "| F1", format(f, ".3f"))
        lignes.append([nom, classe, round(p, 4), round(r, 4), round(f, 4)])
    if casque.any() and not casque.all():
        print("  F1 macro", format(m["f1_macro"], ".3f"))
    return m


def planche_erreurs(vignettes, casque, predit, chemin):
    tirage = random.Random(graine)
    fig, axes = plt.subplots(4, 12, figsize=(12, 4.8))
    for bloc, (masque, titre) in enumerate([(~casque & predit, "sans casque, prédit avec"),
                                            (casque & ~predit, "avec casque, prédit sans")]):
        indices = np.where(masque)[0].tolist()
        choisis = tirage.sample(indices, min(24, len(indices)))
        cases = axes[2 * bloc:2 * bloc + 2].flatten()
        for case in cases:
            case.axis("off")
        for case, i in zip(cases, choisis):
            case.imshow(vignettes[i][..., ::-1])
        cases[0].set_title(titre + " (" + str(len(indices)) + ")", loc="left", fontsize=10)
    plt.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close(fig)


if not os.path.isdir(dossier_img):
    raise SystemExit("Dossier introuvable : " + os.path.abspath(dossier_img))
images = {os.path.splitext(n)[0]: n for n in os.listdir(dossier_img) if not n.startswith(".")}

# val ne contient aucune PartA : les garder ici réglerait les seuils pour des salles de classe
numeros_train = [n for n in lire_split("train") if not n.startswith("PartA")]
print("Lecture de train sans PartA :", len(numeros_train), "images")
vign_train, y_train, _, _ = charger(numeros_train, images)
hsv_train = en_hsv(vign_train)
print("  têtes :", (~y_train).sum(), "sans casque,", y_train.sum(), "avec")

meilleur = None
for haut in grille_haut:
    for s_min in grille_s_min:
        for v_blanc in grille_v_blanc:
            score = part_coloree(hsv_train, haut, s_min, v_blanc)
            for seuil in seuils:
                f1 = mesurer(y_train, score >= seuil)["f1_macro"]
                if meilleur is None or f1 > meilleur[0]:
                    meilleur = (f1, haut, s_min, v_blanc, float(seuil))

f1_train, haut, s_min, v_blanc, seuil = meilleur
print("\nRéglage retenu sur train : haut =", haut, "| s_min =", s_min, "| v_blanc =", v_blanc,
      "| seuil =", seuil, "| F1 macro =", round(f1_train, 3))

numeros_val = lire_split("val")
print("\nLecture de val :", len(numeros_val), "images")
vign_val, y_val, surf_val, partb_val = charger(numeros_val, images)

debut = time.perf_counter()
score_val = part_coloree(en_hsv(vign_val), haut, s_min, v_blanc)
duree = time.perf_counter() - debut
predit = score_val >= seuil

lignes = []
afficher("référence : toujours sans casque", y_val, np.zeros_like(y_val), lignes)
m = afficher("baseline couleur, val", y_val, predit, lignes)
print("  matrice de confusion (lignes = réel, colonnes = prédit ; ordre sans, avec) :", m["matrice"])
print("  temps :", round(1e6 * duree / len(y_val), 1), "µs par tête, hors lecture et recadrage")

groupes = [("val, têtes < 32x32", surf_val < 32 ** 2),
           ("val, têtes 32 à 96", (surf_val >= 32 ** 2) & (surf_val < 96 ** 2)),
           ("val, têtes >= 96x96", surf_val >= 96 ** 2),
           ("val, images PartB", partb_val),
           ("val, hors PartB", ~partb_val)]
for nom, g in groupes:
    if g.any():
        afficher(nom, y_val[g], predit[g], lignes)

os.makedirs("resultats", exist_ok=True)
with open("resultats/baseline_couleur.csv", "w", newline="") as f:
    ecrivain = csv.writer(f)
    ecrivain.writerow(["ensemble", "classe", "precision", "rappel", "f1"])
    ecrivain.writerows(lignes)

points = [mesurer(y_val, score_val >= s) for s in seuils]
plt.figure(figsize=(5.5, 4.5))
plt.plot([p["avec"][1] for p in points], [p["sans"][1] for p in points], marker=".", label="seuils de 0,05 à 0,95")
plt.plot(m["avec"][1], m["sans"][1], "o", color="tab:red", label="seuil retenu sur train")
plt.xlabel("rappel « avec casque »")
plt.ylabel("rappel « sans casque »")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("resultats/baseline_courbe.png", dpi=130, bbox_inches="tight")
plt.close()

planche_erreurs(vign_val, y_val, predit, "resultats/baseline_erreurs.png")
print("\nFichiers écrits dans resultats/ : baseline_couleur.csv, baseline_courbe.png, baseline_erreurs.png")
