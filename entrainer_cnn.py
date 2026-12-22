import argparse
import csv
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mesures import mesurer, par_groupe
from modele_cnn import CNNCasque

dossier = "data/tetes"
cote = 64
# part de chaque groupe dans un lot : avec casque, sans casque hors SCUT, sans casque SCUT
parts = np.array([0.5, 0.25, 0.25])


class Tetes(Dataset):
    def __init__(self, nom, augmenter):
        self.images = np.load(os.path.join(dossier, nom + "_images.npy"), mmap_mode="r")
        infos = np.load(os.path.join(dossier, nom + "_infos.npz"))
        self.sans, self.scut, self.surface = infos["sans_casque"], infos["scut"], infos["surface"]
        self.groupe = np.where(~self.sans, 0, np.where(self.scut, 2, 1))
        self.augmenter = augmenter
        self.bord = self.images.shape[1] - cote

    def __len__(self):
        return len(self.sans)

    def __getitem__(self, i):
        dy = dx = self.bord // 2
        if self.augmenter:
            dy, dx = random.randint(0, self.bord), random.randint(0, self.bord)
        x = self.images[i, dy:dy + cote, dx:dx + cote].astype(np.float32) / 255
        if self.augmenter:
            if random.random() < 0.5:
                x = x[:, ::-1]
            # luminosité et contraste seulement : la teinte est un indice utile pour le casque
            x = np.clip((x - x.mean()) * random.uniform(0.8, 1.2) + x.mean() * random.uniform(0.8, 1.2), 0, 1)
        x = (x - 0.5) / 0.5
        return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32)), float(self.sans[i])


def poids_groupes(groupe):
    effectifs = np.bincount(groupe, minlength=3)
    if (effectifs == 0).any():
        raise SystemExit("Un des trois groupes de têtes est vide : " + str(effectifs.tolist()))
    return (parts / effectifs)[groupe]


def predire(modele, chargeur, appareil):
    modele.eval()
    with torch.no_grad():
        return torch.cat([modele(x.to(appareil)).cpu() for x, _ in chargeur])


def creer_optimiseur(nom, params, lr, wd):
    if nom == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def tracer(historique, chemin):
    ep = [h["epoque"] for h in historique]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(ep, [h["perte_train"] for h in historique], label="train")
    a.plot(ep, [h["perte_val"] for h in historique], label="val (mêmes parts de groupes)")
    a.set_ylabel("entropie croisée")
    b.plot(ep, [h["f1_macro"] for h in historique], label="F1 macro")
    b.plot(ep, [h["rappel_sans"] for h in historique], label="rappel sans casque")
    b.set_ylabel("val hors SCUT")
    for axe in (a, b):
        axe.set_xlabel("époque")
        axe.grid(alpha=0.3)
        axe.legend()
    fig.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nom", default="reference")
    p.add_argument("--epoques", type=int, default=20)
    p.add_argument("--lot", type=int, default=128)
    p.add_argument("--optimiseur", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--sans-augmentation", action="store_true")
    p.add_argument("--graine", type=int, default=42)
    args = p.parse_args()

    random.seed(args.graine)
    np.random.seed(args.graine)
    torch.manual_seed(args.graine)
    appareil = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    train, val = Tetes("train", not args.sans_augmentation), Tetes("val", False)
    nb_tirages = 2 * int((~train.sans).sum())
    tirage = WeightedRandomSampler(torch.from_numpy(poids_groupes(train.groupe)), nb_tirages, replacement=True)
    chargeur_train = DataLoader(train, batch_size=args.lot, sampler=tirage, drop_last=True)
    chargeur_val = DataLoader(val, batch_size=512)

    modele = CNNCasque(dropout=args.dropout).to(appareil)
    optimiseur = creer_optimiseur(args.optimiseur, modele.parameters(), args.lr, args.wd)
    perte = nn.BCEWithLogitsLoss()

    sortie = os.path.join("resultats", "cnn", args.nom)
    os.makedirs(sortie, exist_ok=True)
    with open(os.path.join(sortie, "config.json"), "w") as f:
        json.dump({**vars(args), "appareil": appareil, "torch": torch.__version__}, f, indent=2)

    y_val = torch.from_numpy(val.sans.astype(np.float32))
    # val est à 92 % sans casque : sans repondération, sa perte ne serait pas comparable à celle de train
    poids_val = torch.from_numpy(poids_groupes(val.groupe).astype(np.float32))
    chantier = ~val.scut
    historique, meilleur = [], -1.0
    print("appareil :", appareil, "|", nb_tirages, "têtes par époque |", len(val), "têtes en val")

    for epoque in range(1, args.epoques + 1):
        debut = time.time()
        modele.train()
        somme = nb = 0
        for x, y in chargeur_train:
            x, y = x.to(appareil), y.float().to(appareil)
            optimiseur.zero_grad()
            cout = perte(modele(x), y)
            cout.backward()
            optimiseur.step()
            somme += cout.item() * len(y)
            nb += len(y)

        logits = predire(modele, chargeur_val, appareil)
        perte_val = nn.functional.binary_cross_entropy_with_logits(logits, y_val, weight=poids_val, reduction="sum").item()
        m = mesurer(val.sans[chantier], logits.numpy()[chantier] >= 0)
        historique.append({"epoque": epoque, "perte_train": somme / nb, "perte_val": perte_val,
                           "f1_macro": m["f1_macro"], "rappel_sans": m["sans"][1], "precision_sans": m["sans"][0]})
        marque = ""
        if m["f1_macro"] > meilleur:
            meilleur = m["f1_macro"]
            torch.save(modele.state_dict(), os.path.join(sortie, "meilleur.pt"))
            marque = " *"
        print(f"{epoque:>3} | perte train {somme / nb:.4f} val {perte_val:.4f} | hors SCUT : F1 macro {m['f1_macro']:.3f}"
              f" rappel sans {m['sans'][1]:.3f} précision sans {m['sans'][0]:.3f} | {time.time() - debut:.0f} s{marque}")

    with open(os.path.join(sortie, "historique.csv"), "w", newline="") as f:
        ecrivain = csv.DictWriter(f, historique[0].keys())
        ecrivain.writeheader()
        ecrivain.writerows(historique)
    tracer(historique, os.path.join(sortie, "courbes.png"))

    modele.load_state_dict(torch.load(os.path.join(sortie, "meilleur.pt"), map_location=appareil, weights_only=True))
    proba = torch.sigmoid(predire(modele, chargeur_val, appareil)).numpy()
    np.save(os.path.join(sortie, "proba_val.npy"), proba)
    print("\nMeilleure époque, val, seuil 0,5")
    lignes = par_groupe(val.sans, proba >= 0.5, val.scut, val.surface)
    with open(os.path.join(sortie, "mesures_val.csv"), "w", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["ensemble", "classe", "precision", "rappel", "f1"])
        ecrivain.writerows(lignes)
    print("\nFichiers écrits dans", sortie)


if __name__ == "__main__":
    main()
