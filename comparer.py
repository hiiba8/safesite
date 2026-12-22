import argparse
import csv
import os
import time

import numpy as np
import torch

from entrainer_cnn import Tetes
from entrainer_resnet import ResNetCasque
from mesures import mesurer
from modele_cnn import CNNCasque

racine = os.path.join("resultats", "cnn")
essais_defaut = ["sgd_lr1e-1", "sgd_lr1e-1_g43", "sgd_lr1e-1_g44", "resnet18_extraction", "resnet18_finetuning"]
rappel_vise = 0.95


def charger(nom, appareil):
    modele = ResNetCasque(geler=False, poids=None) if nom.startswith("resnet18") else CNNCasque()
    chemin = os.path.join(racine, nom, "meilleur.pt")
    modele.load_state_dict(torch.load(chemin, map_location="cpu", weights_only=True))
    return modele.to(appareil).eval(), os.path.getsize(chemin) / 1e6


def chronometrer(modele, x, repetitions=50):
    durees = []
    with torch.no_grad():
        for i in range(repetitions + 10):
            debut = time.perf_counter()
            modele(x).cpu()  # .cpu() attend la fin du calcul sur le GPU
            if i >= 10:
                durees.append(time.perf_counter() - debut)
    return 1000 * float(np.median(durees)) / len(x)


def a_rappel_vise(sans, proba):
    # plus grand seuil qui garde le rappel visé : les modèles se comparent alors à rappel égal
    tri = np.sort(proba[sans])[::-1]
    seuil = tri[int(np.ceil(rappel_vise * len(tri))) - 1]
    return float(seuil), mesurer(sans, proba >= seuil)["sans"][0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("essais", nargs="*", default=essais_defaut)
    essais = p.parse_args().essais
    appareil = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    val = Tetes("val", False)
    x = torch.stack([val[i][0] for i in range(32)]).to(appareil)
    lignes = []
    for nom in essais:
        if not os.path.exists(os.path.join(racine, nom, "mesures_val.csv")):
            print("pas encore entraîné, ignoré :", nom)
            continue
        modele, mo = charger(nom, appareil)
        proba = np.load(os.path.join(racine, nom, "proba_val.npy"))
        predit = proba >= 0.5
        tout, chantier = mesurer(val.sans, predit), mesurer(val.sans[~val.scut], predit[~val.scut])
        seuil, precision = a_rappel_vise(val.sans[~val.scut], proba[~val.scut])
        lignes.append({"essai": nom,
                       "f1_global": round(tout["f1_macro"], 4), "rappel_sans_global": round(tout["sans"][1], 4),
                       "f1_hors_scut": round(chantier["f1_macro"], 4),
                       "rappel_sans_hors_scut": round(chantier["sans"][1], 4),
                       "precision_sans_hors_scut": round(chantier["sans"][0], 4),
                       "seuil_rappel_vise": round(seuil, 4), "precision_rappel_vise": round(precision, 4),
                       "parametres": sum(q.numel() for q in modele.parameters()), "mo": round(mo, 2),
                       "ms_par_tete_lot1": round(chronometrer(modele, x[:1]), 3),
                       "ms_par_tete_lot32": round(chronometrer(modele, x), 3)})

    if not lignes:
        raise SystemExit("Aucun essai terminé dans " + racine)
    with open(os.path.join(racine, "comparaison.csv"), "w", newline="") as f:
        ecrivain = csv.DictWriter(f, lignes[0].keys())
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    print("val, seuil 0,5 | temps mesurés sur", appareil)
    for l in lignes:
        print("\n" + l["essai"])
        print(f"  global    : F1 macro {l['f1_global']:.3f} | rappel sans casque {l['rappel_sans_global']:.3f}")
        print(f"  hors SCUT : F1 macro {l['f1_hors_scut']:.3f} | rappel sans casque {l['rappel_sans_hors_scut']:.3f}"
              f" | précision {l['precision_sans_hors_scut']:.3f}")
        print(f"  hors SCUT, à rappel {rappel_vise} : précision {l['precision_rappel_vise']:.3f}"
              f" (seuil {l['seuil_rappel_vise']:.3f})")
        print(f"  {l['parametres']} paramètres | {l['mo']} Mo | {l['ms_par_tete_lot1']} ms par tête (lot de 1),"
              f" {l['ms_par_tete_lot32']} ms (lot de 32)")
    print("\nFichier écrit :", os.path.join(racine, "comparaison.csv"))


if __name__ == "__main__":
    main()
