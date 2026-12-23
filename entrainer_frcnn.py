import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from mesures_detection import ap_par_seuil


class Chantier(Dataset):
    def __init__(self, donnees, nom, augmenter):
        with open(os.path.join(donnees, nom + ".json")) as f:
            self.infos = json.load(f)
        self.numeros = sorted(self.infos)
        self.dossier = os.path.join(donnees, "images", nom)
        self.augmenter = augmenter

    def __len__(self):
        return len(self.numeros)

    def __getitem__(self, i):
        info = self.infos[self.numeros[i]]
        img = cv2.imread(os.path.join(self.dossier, self.numeros[i] + ".jpg"))[..., ::-1]
        boites = np.array(info["boites"], np.float32).reshape(-1, 4)
        if self.augmenter and random.random() < 0.5:
            img = img[:, ::-1]
            boites[:, [0, 2]] = info["largeur"] - boites[:, [2, 0]]
        x = torch.from_numpy(img.copy()).permute(2, 0, 1)
        # torchvision réserve la classe 0 au fond
        return x, {"boxes": torch.from_numpy(boites),
                   "labels": torch.tensor(info["classes"], dtype=torch.int64) + 1}


def creer_modele(taille=960, preentraine=True, **reglages):
    # têtes souvent sous 32 px : ancres deux fois plus petites que celles de COCO (32 à 512)
    ancres = AnchorGenerator(((16,), (32,), (64,), (128,), (256,)), ((0.5, 1.0, 2.0),) * 5)
    poids = FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if preentraine else None
    modele = fasterrcnn_resnet50_fpn(weights=poids, weights_backbone=None,
                                     trainable_backbone_layers=3 if preentraine else None,
                                     rpn_anchor_generator=ancres, min_size=taille, max_size=taille,
                                     **{"box_detections_per_img": 1000, **reglages})
    modele.roi_heads.box_predictor = FastRCNNPredictor(modele.roi_heads.box_predictor.cls_score.in_features, 3)
    return modele


def regrouper(lot):
    return tuple(zip(*lot))


def evaluer(modele, chargeur, appareil):
    modele.eval()
    detections, verites = [], []
    with torch.no_grad():
        for x, cibles in chargeur:
            with torch.autocast(appareil, enabled=appareil == "cuda"):
                sorties = modele([i.to(appareil).float() / 255 for i in x])
            for s, c in zip(sorties, cibles):
                detections.append((s["boxes"].cpu().numpy(), s["scores"].cpu().numpy(), s["labels"].cpu().numpy() - 1))
                verites.append((c["boxes"].numpy(), c["labels"].numpy() - 1))
    ap = np.stack([ap_par_seuil(detections, verites, c) for c in (0, 1)])
    return ap[:, 0], float(np.nanmean(ap))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--donnees", default="data/detection")
    p.add_argument("--nom", default="frcnn_r50")
    p.add_argument("--taille", type=int, default=960)
    p.add_argument("--epoques", type=int, default=12)
    p.add_argument("--lot", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--heures", type=float, default=8)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--sans-preentrainement", action="store_true")
    args = p.parse_args()

    random.seed(args.graine)
    np.random.seed(args.graine)
    torch.manual_seed(args.graine)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    dossier = os.path.join("resultats", "detection", args.nom)
    os.makedirs(dossier, exist_ok=True)

    train, val = Chantier(args.donnees, "train", True), Chantier(args.donnees, "val", False)
    if args.fraction < 1:
        for jeu in (train, val):
            jeu.numeros = jeu.numeros[::max(1, round(1 / args.fraction))]
    options = {"collate_fn": regrouper, "num_workers": 2, "pin_memory": appareil == "cuda"}
    train_dl = DataLoader(train, args.lot, shuffle=True, drop_last=True, **options)
    val_dl = DataLoader(val, 4, **options)

    modele = creer_modele(args.taille, not args.sans_preentrainement).to(appareil)
    poids = [q for q in modele.parameters() if q.requires_grad]
    optimiseur = torch.optim.SGD(poids, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    echelle = torch.amp.GradScaler(appareil, enabled=appareil == "cuda")

    print(f"appareil : {appareil} | {len(train)} images train, {len(val)} val", flush=True)
    journal, meilleur, epoques, pas = [], -1.0, args.epoques, 0
    chauffe = min(500, len(train_dl))
    debut, e = time.time(), 0
    while e < epoques:
        e += 1
        modele.train()
        t, total = time.time(), 0.0
        # lr divisé par 10 aux 2/3 puis aux 11/12 de l'entraînement, comme le schéma « 1x » de Detectron
        lr = args.lr * 0.1 ** ((e > epoques * 2 / 3) + (e > epoques * 11 / 12))
        for x, cibles in train_dl:
            pas += 1
            for g in optimiseur.param_groups:
                g["lr"] = lr * min(1, pas / chauffe)
            x = [i.to(appareil, non_blocking=True).float() / 255 for i in x]
            cibles = [{k: v.to(appareil, non_blocking=True) for k, v in c.items()} for c in cibles]
            with torch.autocast(appareil, enabled=appareil == "cuda"):
                perte = sum(modele(x, cibles).values())
            if not torch.isfinite(perte):
                raise SystemExit(f"Perte non finie à l'époque {e} : baisser --lr")
            optimiseur.zero_grad()
            echelle.scale(perte).backward()
            echelle.step(optimiseur)
            echelle.update()
            total += perte.item()
        ap50, map5095 = evaluer(modele, val_dl, appareil)
        mieux = map5095 > meilleur
        if mieux:
            meilleur = map5095
            torch.save(modele.state_dict(), os.path.join(dossier, "meilleur.pt"))
        duree = time.time() - t
        journal.append([e, round(total / len(train_dl), 4), *ap50.round(4), round(map5095, 4), round(duree)])
        with open(os.path.join(dossier, "journal.csv"), "w", newline="") as f:
            ecrivain = csv.writer(f)
            ecrivain.writerow(["epoque", "perte_train", "ap50_sans", "ap50_avec", "map50_95", "secondes"])
            ecrivain.writerows(journal)
        print(f"  {e:2d} | perte train {total / len(train_dl):.4f} | AP50 sans {ap50[0]:.3f} avec {ap50[1]:.3f}"
              f" | mAP50-95 {map5095:.3f} | {duree:.0f} s{' *' if mieux else ''}", flush=True)
        # le nombre d'époques s'ajuste au temps disponible, pour que les baisses de lr aient bien lieu
        possibles = e + int((args.heures * 3600 - (time.time() - debut)) / duree)
        if possibles < epoques:
            epoques = max(possibles, e)
            print("  temps limité :", epoques, "époques au lieu de", args.epoques, flush=True)


if __name__ == "__main__":
    main()
