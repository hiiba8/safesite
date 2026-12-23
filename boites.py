import numpy as np


# formats : xyxy = coins en pixels (VOC, Faster R-CNN), xywh = coin + taille (COCO),
# yolo = centre + taille divisés par la taille de l'image


def xyxy_vers_xywh(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.column_stack([b[:, :2], b[:, 2:] - b[:, :2]])


def xywh_vers_xyxy(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.column_stack([b[:, :2], b[:, :2] + b[:, 2:]])


def xyxy_vers_yolo(b, largeur, hauteur):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.column_stack([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]]) / [largeur, hauteur, largeur, hauteur]


def yolo_vers_xyxy(b, largeur, hauteur):
    b = np.asarray(b, float).reshape(-1, 4) * [largeur, hauteur, largeur, hauteur]
    return np.column_stack([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2])


def iou(a, b):
    """IoU de chaque boîte de a avec chaque boîte de b (xyxy), matrice len(a) x len(b)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    coin1 = np.maximum(a[:, None, :2], b[None, :, :2])
    coin2 = np.minimum(a[:, None, 2:], b[None, :, 2:])
    # sans le clip, deux boîtes disjointes sur les deux axes auraient une intersection positive
    inter = np.clip(coin2 - coin1, 0, None).prod(axis=2)
    aire_a, aire_b = (a[:, 2:] - a[:, :2]).prod(axis=1), (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = aire_a[:, None] + aire_b[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(boites, scores, seuil_iou, classes=None):
    """Indices gardés, par score décroissant. Avec classes, seules les boîtes de même classe se suppriment."""
    boites = np.asarray(boites, float).reshape(-1, 4)
    ordre = np.argsort(-np.asarray(scores, float), kind="stable")
    gardes = []
    while len(ordre):
        i, reste = ordre[0], ordre[1:]
        gardes.append(i)
        doublon = iou(boites[i], boites[reste])[0] > seuil_iou
        if classes is not None:
            doublon &= np.asarray(classes)[reste] == classes[i]
        ordre = reste[~doublon]
    return np.array(gardes, dtype=int)
