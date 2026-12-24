import argparse
import json
import os
import platform
import time

import cv2
import numpy as np
import torch

from entrainer_frcnn import creer_modele

taille = 960
score_min = 0.01


class Yolo:
    def __init__(self, dossier, appareil, brut):
        from ultralytics import YOLO
        self.chemin = os.path.join(dossier, "weights", "best.pt")
        self.modele = YOLO(self.chemin)
        self.reseau = self.modele.model
        # brut : IoU 1 désactive la NMS du modèle, la nôtre passe ensuite
        self.options = dict(imgsz=taille, device=appareil, verbose=False, conf=score_min if brut else 0.25,
                            iou=1.0 if brut else 0.5, max_det=3000 if brut else 1000)

    def __call__(self, img):
        r = self.modele.predict(img, **self.options)[0].boxes
        return r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int)


class FasterRCNN:
    def __init__(self, dossier, appareil, brut):
        self.chemin = os.path.join(dossier, "meilleur.pt")
        self.reseau = creer_modele(taille, False, box_score_thresh=score_min if brut else 0.25,
                                   box_nms_thresh=1.0 if brut else 0.5,
                                   box_detections_per_img=3000 if brut else 1000)
        self.reseau.load_state_dict(torch.load(self.chemin, map_location="cpu", weights_only=True))
        self.reseau.to(appareil).eval()
        self.appareil = appareil

    def __call__(self, img):
        x = torch.from_numpy(img[..., ::-1].copy()).to(self.appareil).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            r = self.reseau([x])[0]
        return r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), r["labels"].cpu().numpy() - 1


def est_frcnn(nom):
    return nom.startswith("frcnn")


def appareil_par_defaut(nom):
    if torch.cuda.is_available():
        return "cuda"
    # sur un Mac M1, Faster R-CNN rend des boîtes fausses avec mps (erreurs Metal), sans lever d'exception
    return "mps" if torch.backends.mps.is_available() and not est_frcnn(nom) else "cpu"


def charger(nom, appareil, brut):
    famille = FasterRCNN if est_frcnn(nom) else Yolo
    return famille(os.path.join("resultats", "detection", nom), appareil, brut)


def chronometrer(modele, images, chauffe=10):
    # image décodée en entrée, boîtes sur le CPU en sortie : prétraitement et NMS compris
    durees = []
    for i, img in enumerate(images[:chauffe] + images):
        debut = time.perf_counter()
        modele(img)
        if i >= chauffe:
            durees.append(1000 * (time.perf_counter() - debut))
    return durees


def main():
    p = argparse.ArgumentParser()
    p.add_argument("essais", nargs="*", default=["yolo11s", "frcnn_r50"])
    p.add_argument("--donnees", default="data/detection")
    p.add_argument("--ensemble", default="val", choices=["val", "test"])
    p.add_argument("--appareil", default=None)
    p.add_argument("--vitesse-seule", action="store_true")
    args = p.parse_args()

    with open(os.path.join(args.donnees, args.ensemble + ".json")) as f:
        numeros = sorted(json.load(f))

    def lire(numero):
        return cv2.imread(os.path.join(args.donnees, "images", args.ensemble, numero + ".jpg"))

    echantillon = [lire(n) for n in numeros[::max(1, len(numeros) // 100)][:100]]
    for nom in args.essais:
        dossier = os.path.join("resultats", "detection", nom)
        appareil = args.appareil or appareil_par_defaut(nom)
        materiel = torch.cuda.get_device_name() if appareil.startswith("cuda") else f"{platform.machine()} {appareil}"
        if not args.vitesse_seule:
            modele = charger(nom, appareil, brut=True)
            boites, scores, classes = zip(*[modele(lire(n)) for n in numeros])
            np.savez_compressed(os.path.join(dossier, f"predictions_{args.ensemble}.npz"), numeros=np.array(numeros),
                                fin=np.cumsum([len(s) for s in scores]), boites=np.concatenate(boites),
                                scores=np.concatenate(scores), classes=np.concatenate(classes))
        modele = charger(nom, appareil, brut=False)
        durees = chronometrer(modele, echantillon)
        cout = {"materiel": materiel, "torch": torch.__version__, "ms_par_image": round(float(np.mean(durees)), 1),
                "ms_p95": round(float(np.percentile(durees, 95)), 1),
                "parametres": sum(q.numel() for q in modele.reseau.parameters()),
                "mo": round(os.path.getsize(modele.chemin) / 1e6, 1)}
        with open(os.path.join(dossier, "cout_" + appareil.split(":")[0] + ".json"), "w") as f:
            json.dump(cout, f, indent=1)
        print(nom, "|", cout["materiel"], "|", cout["ms_par_image"], "ms par image, p95", cout["ms_p95"], "|",
              cout["parametres"], "paramètres |", cout["mo"], "Mo", flush=True)


if __name__ == "__main__":
    main()
