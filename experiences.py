import argparse
import csv
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

racine = os.path.join("resultats", "cnn")
reference = {"optimiseur": "adamw", "lr": 1e-3, "wd": 0.0, "dropout": 0.0, "sans_augmentation": False, "graine": 42}

# chaque essai ne change qu'un réglage de la référence ; SGD n'a pas la même échelle de lr
# qu'AdamW, donc on le juge sur le meilleur de trois lr
plan = {
    "optimiseur": {"sgd_lr1e-3": {"optimiseur": "sgd"},
                   "sgd_lr1e-2": {"optimiseur": "sgd", "lr": 1e-2},
                   "sgd_lr1e-1": {"optimiseur": "sgd", "lr": 1e-1}},
    "taux d'apprentissage": {"adamw_lr1e-4": {"lr": 1e-4},
                             "adamw_lr1e-2": {"lr": 1e-2}},
    "régularisation": {"dropout0.3": {"dropout": 0.3},
                       "wd1e-1": {"wd": 1e-1},
                       "sans_augmentation": {"sans_augmentation": True}},
    "graine": {"graine43": {"graine": 43},
               "graine44": {"graine": 44}},
}


def lancer(nom, reglages, epoques):
    voulu = {**reference, **reglages, "epoques": epoques}
    dossier = os.path.join(racine, nom)
    # mesures_val.csv est écrit en dernier : sa présence signale un essai terminé
    if os.path.exists(os.path.join(dossier, "mesures_val.csv")):
        with open(os.path.join(dossier, "config.json")) as f:
            config = json.load(f)
        if all(config[c] == v for c, v in voulu.items()):
            print("déjà fait :", nom)
            return
    commande = [sys.executable, "entrainer_cnn.py", "--nom", nom]
    for cle, valeur in voulu.items():
        if cle == "sans_augmentation":
            commande += ["--sans-augmentation"] if valeur else []
        else:
            commande += ["--" + cle, str(valeur)]
    print("\n=== " + nom, flush=True)
    subprocess.run(commande, check=True)


def lire(nom):
    with open(os.path.join(racine, nom, "historique.csv")) as f:
        return [{c: float(v) for c, v in ligne.items()} for ligne in csv.DictReader(f)]


def resumer(facteur, nom):
    h = lire(nom)
    m = max(h, key=lambda e: e["f1_macro"])
    return {"facteur": facteur, "essai": nom, "epoque": int(m["epoque"]),
            "f1_macro": round(m["f1_macro"], 4), "rappel_sans": round(m["rappel_sans"], 4),
            "precision_sans": round(m["precision_sans"], 4),
            "perte_val_min": round(min(e["perte_val"] for e in h), 4),
            "ecart_final": round(h[-1]["perte_val"] - h[-1]["perte_train"], 4)}


def tracer(chemin):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for axe, facteur in zip(axes, list(plan)[:3]):
        for i, nom in enumerate(["reference", *plan[facteur]]):
            h = lire(nom)
            ep = [e["epoque"] for e in h]
            axe.plot(ep, [e["perte_val"] for e in h], color=f"C{i}", label=nom)
            axe.plot(ep, [e["perte_train"] for e in h], color=f"C{i}", linestyle="--", alpha=0.5)
        axe.set_title(facteur)
        axe.set_xlabel("époque")
        axe.set_yscale("log")
        axe.grid(alpha=0.3)
        axe.legend(fontsize=8)
    axes[0].set_ylabel("entropie croisée (plein : val, tirets : train)")
    fig.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epoques", type=int, default=20)
    epoques = p.parse_args().epoques

    lancer("reference", {}, epoques)
    for essais in plan.values():
        for nom, reglages in essais.items():
            lancer(nom, reglages, epoques)

    lignes = [resumer("référence", "reference")]
    lignes += [resumer(facteur, nom) for facteur, essais in plan.items() for nom in essais]
    with open(os.path.join(racine, "experiences.csv"), "w", newline="") as f:
        ecrivain = csv.DictWriter(f, lignes[0].keys())
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    tracer(os.path.join(racine, "experiences.png"))

    print("\nVal hors SCUT, seuil 0,5, meilleure époque de chaque essai")
    print(f"{'essai':<20}{'époque':>7}{'F1 macro':>10}{'rappel':>9}{'précision':>11}{'perte val':>11}{'val - train':>13}")
    for l in lignes:
        print(f"{l['essai']:<20}{l['epoque']:>7}{l['f1_macro']:>10.3f}{l['rappel_sans']:>9.3f}"
              f"{l['precision_sans']:>11.3f}{l['perte_val_min']:>11.4f}{l['ecart_final']:>13.4f}")
    graines = [l for l in lignes if l["facteur"] in ("référence", "graine")]
    for cle, nom in [("f1_macro", "F1 macro"), ("rappel_sans", "rappel sans casque")]:
        valeurs = [l[cle] for l in graines]
        print(f"écart entre graines, {nom} : {max(valeurs) - min(valeurs):.3f}")
    print("\nFichiers écrits :", os.path.join(racine, "experiences.csv"), "et experiences.png")


if __name__ == "__main__":
    main()
