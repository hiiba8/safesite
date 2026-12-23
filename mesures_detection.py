import numpy as np

from boites import iou

seuils_iou = np.arange(0.5, 1.0, 0.05)


def associer(boites, scores, verite, seuil):
    """Une boîte réelle ne valide qu'une détection : les doublons comptent comme faux positifs.

    Renvoie, pour chaque détection, l'indice de la boîte réelle associée ou -1."""
    trouve = np.full(len(boites), -1)
    if not len(boites) or not len(verite):
        return trouve
    m = iou(boites, verite)
    for d in np.argsort(-scores, kind="stable"):
        g = m[d].argmax()
        if m[d, g] >= seuil:
            trouve[d] = g
            m[:, g] = -1
    return trouve


def precision_moyenne(scores, vp, nb_reel):
    """AP interpolée sur 101 points de rappel, comme COCO."""
    if nb_reel == 0:
        return float("nan")
    if not len(scores):
        return 0.0
    vp = vp[np.argsort(-scores, kind="stable")]
    cumul = np.cumsum(vp)
    rappel = cumul / nb_reel
    precision = cumul / np.arange(1, len(vp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    rang = np.searchsorted(rappel, np.linspace(0, 1, 101), side="left")
    return float(np.append(precision, 0.0)[rang].mean())


def ap_par_seuil(detections, verites, classe):
    """detections : liste de (boites, scores, classes) par image ; verites : liste de (boites, classes)."""
    scores, vp, nb = [], [], 0
    for (b, s, c), (vb, vc) in zip(detections, verites):
        b, s, vb = b[c == classe], s[c == classe], vb[vc == classe]
        nb += len(vb)
        scores.append(s)
        vp.append(np.array([associer(b, s, vb, t) >= 0 for t in seuils_iou]).reshape(len(seuils_iou), len(b)))
    scores, vp = np.concatenate(scores), np.concatenate(vp, axis=1)
    return np.array([precision_moyenne(scores, v, nb) for v in vp])
