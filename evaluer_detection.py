import argparse
import csv
import json
import os

import numpy as np

from boites import nms
from mesures_detection import ap_par_seuil, associer

racine = os.path.join("resultats", "detection")
nms_testes = (0.3, 0.4, 0.5, 0.6, 0.7)
beta = 2  # le client préfère une fausse alerte à une tête sans casque manquée


def f_beta(p, r):
    return (1 + beta ** 2) * p * r / np.maximum(beta ** 2 * p + r, 1e-9)


def charger(nom, ensemble, infos):
    d = np.load(os.path.join(racine, nom, f"predictions_{ensemble}.npz"))
    if d["numeros"].tolist() != sorted(infos):
        raise SystemExit(nom + " : prédictions calculées sur d'autres images")
    coupes = d["fin"][:-1]
    return list(zip(np.split(d["boites"], coupes), np.split(d["scores"], coupes), np.split(d["classes"], coupes)))


def filtrer(brutes, seuil_nms, commune):
    sortie = []
    for b, s, c in brutes:
        g = nms(b, s, seuil_nms, None if commune else c)
        sortie.append((b[g], s[g], c[g]))
    return sortie


def courbe(detections, verites, classe):
    """Précision et rappel pour chaque seuil de confiance possible, à IoU 0,5."""
    s = np.concatenate([d[1][d[2] == classe] for d in detections])
    vp = np.concatenate([associer(d[0][d[2] == classe], d[1][d[2] == classe], v[0][v[1] == classe], 0.5) >= 0
                         for d, v in zip(detections, verites)])
    ordre = np.argsort(-s, kind="stable")
    cumul = np.cumsum(vp[ordre])
    nb = sum((v[1] == classe).sum() for v in verites)
    return s[ordre], cumul / np.arange(1, len(s) + 1), cumul / max(nb, 1)


def choisir(brutes, verites):
    """Seuils réglés sur l'ensemble reçu : F2 pour « sans casque », F1 pour « casque »."""
    # sous 0,05 de score, rien d'utile pour choisir un seuil, et la NMS est bien plus rapide
    brutes = [(b[s >= 0.05], s[s >= 0.05], c[s >= 0.05]) for b, s, c in brutes]
    essais = []
    for commune in (False, True):
        for t in nms_testes:
            d = filtrer(brutes, t, commune)
            s, p, r = courbe(d, verites, 0)
            if not len(s):
                raise SystemExit("Aucune détection « sans casque » au-dessus de 0,05")
            f = f_beta(p, r)
            i = int(f.argmax())
            s1, p1, r1 = courbe(d, verites, 1)
            f1 = 2 * p1 * r1 / np.maximum(p1 + r1, 1e-9)
            essais.append({"nms": t, "commune": commune, "seuil_sans": float(s[i]), "precision_sans": float(p[i]),
                           "rappel_sans": float(r[i]), "f2_sans": float(f[i]),
                           "seuil_avec": float(s1[f1.argmax()]) if len(s1) else 0.5})
    return essais, max(essais, key=lambda e: e["f2_sans"])


def compter(detections, verites, reglage, classe):
    seuil = reglage["seuil_avec" if classe else "seuil_sans"]
    trouvees, nb_pred = [], 0
    for (b, s, c), (vb, vc) in zip(detections, verites):
        g = (c == classe) & (s >= seuil)
        a = associer(b[g], s[g], vb[vc == classe], 0.5)
        vu = np.zeros((vc == classe).sum(), bool)
        vu[a[a >= 0]] = True
        trouvees.append(vu)
        nb_pred += int(g.sum())
    vu = np.concatenate(trouvees)
    return vu, vu.sum() / max(nb_pred, 1), vu.mean() if len(vu) else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("essais", nargs="*", default=["yolo11s", "frcnn_r50"])
    p.add_argument("--donnees", default="data/detection")
    p.add_argument("--ensemble", default="val", choices=["val", "test"])
    args = p.parse_args()
    with open(os.path.join(args.donnees, args.ensemble + ".json")) as f:
        infos = json.load(f)
    numeros = sorted(infos)
    verites = [(np.array(infos[n]["boites"], float).reshape(-1, 4), np.array(infos[n]["classes"], int)) for n in numeros]
    surfaces = [np.array(infos[n]["surfaces"], float) for n in numeros]
    scut = np.array([infos[n]["scut"] for n in numeros])
    densite = np.array([len(v[1]) for v in verites])
    lignes = []

    for nom in args.essais:
        if not os.path.exists(os.path.join(racine, nom, f"predictions_{args.ensemble}.npz")):
            print("pas de prédictions, ignoré :", nom)
            continue
        brutes = charger(nom, args.ensemble, infos)
        chemin = os.path.join(racine, nom, "seuils.json")
        if args.ensemble == "val":
            chantier = np.where(~scut)[0]
            essais, reglage = choisir([brutes[i] for i in chantier], [verites[i] for i in chantier])
            with open(chemin, "w") as f:
                json.dump({"choisi": reglage, "essais": essais}, f, indent=1)
        else:
            with open(chemin) as f:  # le test ne règle rien
                reglage = json.load(f)["choisi"]
        print(f"\n{nom} | {args.ensemble} | NMS {reglage['nms']} {'toutes classes' if reglage['commune'] else 'par classe'}"
              f" | seuils : sans casque {reglage['seuil_sans']:.3f}, casque {reglage['seuil_avec']:.3f}")
        if args.ensemble == "val":
            print("  F2 sans casque hors SCUT selon la NMS :")
            for commune in (False, True):
                print("   ", "toutes classes" if commune else "par classe    ",
                      " ".join(f"{e['nms']}: {e['f2_sans']:.3f}" for e in essais if e["commune"] == commune))

        d = filtrer(brutes, reglage["nms"], reglage["commune"])
        groupes = [("global", np.ones_like(scut)), ("hors SCUT", ~scut), ("SCUT", scut),
                   ("1 à 5 têtes", (densite > 0) & (densite <= 5)), ("6 à 20 têtes", (densite > 5) & (densite <= 20)),
                   ("> 20 têtes", densite > 20)]
        for groupe, g in groupes:
            if not g.any():
                continue
            dg, vg = [d[i] for i in np.where(g)[0]], [verites[i] for i in np.where(g)[0]]
            ap = np.stack([ap_par_seuil(dg, vg, c) for c in (0, 1)])
            _, ps, rs = compter(dg, vg, reglage, 0)
            _, pa, ra = compter(dg, vg, reglage, 1)
            presents = ap[~np.isnan(ap[:, 0])]
            m50, m5095 = (presents[:, 0].mean(), presents.mean()) if len(presents) else (float("nan"),) * 2
            print(f"  {groupe} ({g.sum()} images) : mAP50 {m50:.3f}, mAP50-95 {m5095:.3f}"
                  f" | sans casque AP50 {ap[0, 0]:.3f} rappel {rs:.3f} précision {ps:.3f}"
                  f" | casque AP50 {ap[1, 0]:.3f} rappel {ra:.3f} précision {pa:.3f}")
            lignes.append([nom, groupe, *(round(float(v), 4) for v in (m50, m5095, ap[0, 0], rs, ps, ap[1, 0], ra, pa))])
        for groupe, g in (("global", np.ones_like(scut)), ("hors SCUT", ~scut)):
            ids = np.where(g)[0]
            vu = compter([d[i] for i in ids], [verites[i] for i in ids], reglage, 0)[0]
            s = np.concatenate([surfaces[i][verites[i][1] == 0] for i in ids])
            morceaux = [(n, m) for n, m in (("< 32x32", s < 32 ** 2), ("32 à 96", (s >= 32 ** 2) & (s < 96 ** 2)),
                                            (">= 96x96", s >= 96 ** 2)) if m.any()]
            print(f"  rappel sans casque par taille, {groupe} : "
                  + " | ".join(f"{n} {vu[m].mean():.3f} ({m.sum()})" for n, m in morceaux))
            lignes += [[nom, f"{groupe}, {n}", "", "", "", round(float(vu[m].mean()), 4), "", "", "", ""] for n, m in morceaux]

    if lignes:
        chemin = os.path.join(racine, f"comparaison_{args.ensemble}.csv")
        with open(chemin, "w", newline="") as f:
            ecrivain = csv.writer(f)
            ecrivain.writerow(["modele", "groupe", "map50", "map50_95", "ap50_sans", "rappel_sans", "precision_sans",
                               "ap50_avec", "rappel_avec", "precision_avec"])
            ecrivain.writerows(lignes)
        print("\nFichier écrit :", chemin)


if __name__ == "__main__":
    main()
