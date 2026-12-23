import glob
import os
import subprocess
import sys

import torch

trouve = glob.glob("/kaggle/input/**/val.json", recursive=True)
if not trouve:
    raise SystemExit("Jeu de données absent : l'ajouter au notebook avec Add Input")
donnees = os.path.dirname(trouve[0])
nb_gpu = torch.cuda.device_count()
if nb_gpu == 0:
    raise SystemExit("Pas de GPU : Settings > Accelerator > GPU T4 x2")
print("données :", donnees, "|", nb_gpu, "GPU", torch.cuda.get_device_name(), "| torch", torch.__version__, flush=True)


def lancer(script, *options, gpu=0, journal=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    sortie = open(journal, "w") if journal else None
    return subprocess.Popen([sys.executable, script, "--donnees", donnees, *options], env=env,
                            stdout=sortie, stderr=subprocess.STDOUT if journal else None)


def fin_journal(chemin, n=30):
    with open(chemin, errors="replace") as f:
        print("".join(f.readlines()[-n:]), flush=True)


def entrainer(suffixe="", options=(), heures=8):
    # un détecteur par GPU ; sur un seul GPU, l'un après l'autre
    travaux, codes = [("entrainer_yolo.py", "yolo11s"), ("entrainer_frcnn.py", "frcnn_r50")], []
    heures = heures if nb_gpu > 1 else heures / 2
    os.makedirs("resultats/detection", exist_ok=True)
    en_cours = []
    for i, (script, nom) in enumerate(travaux):
        journal = f"resultats/detection/{nom}{suffixe}.log"
        proc = lancer(script, "--nom", nom + suffixe, "--heures", str(heures), *options, gpu=i % nb_gpu, journal=journal)
        if nb_gpu == 1:
            proc.wait()
        en_cours.append((nom, proc, journal))
    for nom, proc, journal in en_cours:
        codes.append(proc.wait())
        print(f"\n--- {nom}{suffixe} : {'terminé' if codes[-1] == 0 else 'ÉCHEC'}", flush=True)
        if codes[-1] or not suffixe:
            fin_journal(journal)
    return codes


# répétition de quelques minutes, pour ne pas découvrir une erreur après des heures de calcul
if any(entrainer("_essai", ("--epoques", "1", "--fraction", "0.02"))):
    raise SystemExit("Répétition en échec, entraînement non lancé")
codes = entrainer()
reussis = [n for n, c in zip(("yolo11s", "frcnn_r50"), codes) if c == 0]
if reussis:
    lancer("predire_detection.py", *reussis).wait()
    lancer("evaluer_detection.py", *reussis).wait()
