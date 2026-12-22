import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18

from entrainer_cnn import Tetes, creer_optimiseur, poids_groupes, predire, tracer
from mesures import mesurer, par_groupe


class ResNetCasque(nn.Module):
    def __init__(self, geler, poids=ResNet18_Weights.IMAGENET1K_V1, cote=128):
        super().__init__()
        self.reseau = resnet18(weights=poids)
        self.reseau.fc = nn.Linear(self.reseau.fc.in_features, 1)
        self.geler = geler
        self.cote = cote
        if geler:
            for nom, p in self.reseau.named_parameters():
                p.requires_grad = nom.startswith("fc.")
        self.register_buffer("moyenne", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("ecart", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.geler:
            self.reseau.eval()  # sinon les statistiques des BatchNorm gelées dérivent
        return self

    def forward(self, x):
        # mêmes vignettes que le CNN, remises à la normalisation ImageNet
        x = (x * 0.5 + 0.5 - self.moyenne) / self.ecart
        # ResNet divise la taille par 32 : à 64 px il ne resterait qu'une carte 2x2
        x = nn.functional.interpolate(x, size=(self.cote, self.cote), mode="bilinear", align_corners=False)
        return self.reseau(x).squeeze(1)


def groupes_lr(modele):
    tete = list(modele.reseau.fc.parameters())
    if modele.geler:
        return [{"params": tete, "lr": 1e-3}]
    corps = [p for n, p in modele.reseau.named_parameters() if not n.startswith("fc.")]
    # lr plus faible sur les couches pré-entraînées pour ne pas effacer ce qu'elles savent
    return [{"params": corps, "lr": 1e-4}, {"params": tete, "lr": 1e-3}]


def entrainer(mode, args, appareil):
    random.seed(args.graine)
    np.random.seed(args.graine)
    torch.manual_seed(args.graine)

    train, val = Tetes("train", True), Tetes("val", False)
    nb_tirages = 2 * int((~train.sans).sum())
    tirage = WeightedRandomSampler(torch.from_numpy(poids_groupes(train.groupe)), nb_tirages, replacement=True)
    chargeur_train = DataLoader(train, batch_size=args.lot, sampler=tirage, drop_last=True)
    chargeur_val = DataLoader(val, batch_size=256)

    modele = ResNetCasque(geler=mode == "extraction").to(appareil)
    optimiseur = creer_optimiseur("adamw", groupes_lr(modele), 1e-3, 0.0)
    perte = nn.BCEWithLogitsLoss()

    sortie = os.path.join("resultats", "cnn", "resnet18_" + mode)
    os.makedirs(sortie, exist_ok=True)
    with open(os.path.join(sortie, "config.json"), "w") as f:
        json.dump({**vars(args), "mode": mode, "cote": modele.cote, "appareil": appareil,
                   "torch": torch.__version__}, f, indent=2)

    y_val = torch.from_numpy(val.sans.astype(np.float32))
    poids_val = torch.from_numpy(poids_groupes(val.groupe).astype(np.float32))
    chantier = ~val.scut
    historique, meilleur = [], -1.0
    appris = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    print("\n=== resnet18", mode, "|", appareil, "|", appris, "paramètres entraînés", flush=True)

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
              f" rappel sans {m['sans'][1]:.3f} précision sans {m['sans'][0]:.3f} | {time.time() - debut:.0f} s{marque}",
              flush=True)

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=["extraction", "finetuning"], default=["extraction", "finetuning"])
    p.add_argument("--epoques", type=int, default=10)
    p.add_argument("--lot", type=int, default=128)
    p.add_argument("--graine", type=int, default=42)
    args = p.parse_args()
    appareil = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    for mode in args.modes:
        entrainer(mode, args, appareil)


if __name__ == "__main__":
    main()
