import argparse
import json
import os
import time

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--donnees", default="data/detection")
p.add_argument("--nom", default="yolo11s")
p.add_argument("--poids", default="yolo11s.pt")
p.add_argument("--taille", type=int, default=960)
p.add_argument("--epoques", type=int, default=60)
p.add_argument("--lot", type=int, default=12)
p.add_argument("--graine", type=int, default=42)
p.add_argument("--heures", type=float, default=8)
p.add_argument("--fraction", type=float, default=1.0)
p.add_argument("--appareil", default=None)
args = p.parse_args()

racine = os.path.abspath(os.path.join("resultats", "detection"))
os.makedirs(racine, exist_ok=True)
config = os.path.join(racine, "donnees.yaml")
with open(config, "w") as f:
    # le JSON est du YAML valide : pas de dépendance de plus
    json.dump({"path": os.path.abspath(args.donnees), "train": "images/train", "val": "images/val",
               "names": {0: "sans_casque", 1: "casque"}}, f)

debut = time.time()


def garder_le_temps(trainer):
    if time.time() - debut + trainer.epoch_time > args.heures * 3600:
        trainer.stop = True


modele = YOLO(args.poids)
modele.add_callback("on_fit_epoch_end", garder_le_temps)
modele.train(data=config, imgsz=args.taille, epochs=args.epoques, batch=args.lot, seed=args.graine,
             optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=5e-4, patience=15,
             # scènes denses : la limite par défaut (300) couperait des détections
             max_det=1000, fraction=args.fraction, cache="ram", workers=2, device=args.appareil,
             project=racine, name=args.nom, exist_ok=True)
