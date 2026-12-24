import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from comparer import charger, essais_defaut
from entrainer_cnn import Tetes, predire
from mesures import mesurer, par_groupe
from preparer_tetes import dossier_img, preparer, sortie as dossier_tetes

racine = os.path.join("resultats", "cnn")
fichier = os.path.join(racine, "mesures_test.csv")
seuil = 0.5  # celui de la validation
appareil = "cpu"  # Faster R-CNN a donné des sorties fausses sur le GPU du M1
ecart_max = 0.01


def probabilites(modele, donnees):
    return torch.sigmoid(predire(modele, DataLoader(donnees, batch_size=256), appareil)).numpy()


def verifier_val(modeles):
    # les poids doivent redonner les probabilités enregistrées sur val, sinon on n'ouvre pas le test
    val = Tetes("val", False)
    for nom, modele in modeles.items():
        attendu = np.load(os.path.join(racine, nom, "proba_val.npy"))
        if len(attendu) != len(val):
            raise SystemExit(f"{nom} : {len(val)} têtes en val, {len(attendu)} attendues")
        proba = probabilites(modele, val)
        ecart, changees = np.abs(proba - attendu).max(), ((proba >= seuil) != (attendu >= seuil)).sum()
        print(f"val, {nom} : écart max {ecart:.1e}, {changees} décisions changées", flush=True)
        if not ecart <= ecart_max:
            raise SystemExit("Écart trop grand avec val : le test n'a pas été lancé")


def main():
    if os.path.exists(fichier):
        raise SystemExit(fichier + " existe déjà : le test ne se fait qu'une fois")
    absents = [n for n in essais_defaut if not os.path.exists(os.path.join(racine, n, "meilleur.pt"))]
    if absents:
        raise SystemExit("Poids absents : " + ", ".join(absents))
    if not os.path.isdir(dossier_img):
        raise SystemExit("Dossier introuvable : " + os.path.abspath(dossier_img))

    images = {os.path.splitext(n)[0]: n for n in os.listdir(dossier_img) if not n.startswith(".")}
    os.makedirs(dossier_tetes, exist_ok=True)
    if not os.path.exists(os.path.join(dossier_tetes, "val_images.npy")):
        preparer("val", images)
    modeles = {nom: charger(nom, appareil)[0] for nom in essais_defaut}
    verifier_val(modeles)

    preparer("test", images)
    test = Tetes("test", False)
    chantier = ~test.scut
    lignes, resume = [], []
    for nom, modele in modeles.items():
        proba = probabilites(modele, test)
        np.save(os.path.join(racine, nom, "proba_test.npy"), proba)
        predit = proba >= seuil
        print("\n=== " + nom)
        lignes += [[nom, *l] for l in par_groupe(test.sans, predit, test.scut, test.surface)]
        m = mesurer(test.sans[chantier], predit[chantier])
        resume.append((nom, mesurer(test.sans, predit)["f1_macro"], m["f1_macro"], m["sans"][1], m["sans"][0]))

    with open(fichier, "w", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["essai", "ensemble", "classe", "precision", "rappel", "f1"])
        ecrivain.writerows(lignes)

    print(f"\ntest, seuil {seuil} | {appareil}")
    print(f"{'essai':<22}{'F1 global':>10}{'F1 hors SCUT':>14}{'rappel sans':>13}{'précision sans':>16}")
    for nom, *valeurs in resume:
        print(f"{nom:<22}{valeurs[0]:>10.3f}{valeurs[1]:>14.3f}{valeurs[2]:>13.3f}{valeurs[3]:>16.3f}")
    print("\nFichier écrit :", fichier)


if __name__ == "__main__":
    main()
