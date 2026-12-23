import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou, nms as nms_torchvision

from boites import iou, nms, xywh_vers_xyxy, xyxy_vers_xywh, xyxy_vers_yolo, yolo_vers_xyxy
from mesures_detection import associer, precision_moyenne

hasard = np.random.default_rng(42)


def boites_hasard(n):
    coin = hasard.uniform(0, 300, (n, 2))
    return np.column_stack([coin, coin + hasard.uniform(5, 120, (n, 2))])


def test_conversions():
    assert np.allclose(xyxy_vers_yolo([10, 20, 30, 60], 100, 200), [[0.2, 0.2, 0.2, 0.2]])
    assert np.allclose(xyxy_vers_xywh([10, 20, 30, 60]), [[10, 20, 20, 40]])
    b = boites_hasard(50)
    assert np.allclose(yolo_vers_xyxy(xyxy_vers_yolo(b, 640, 480), 640, 480), b)
    assert np.allclose(xywh_vers_xyxy(xyxy_vers_xywh(b)), b)


def test_iou_a_la_main():
    a = [0, 0, 10, 10]
    cas = [([0, 0, 10, 10], 1.0),         # identiques
           ([20, 20, 30, 30], 0.0),       # disjointes
           ([10, 0, 20, 10], 0.0),        # un bord en commun
           ([5, 5, 15, 15], 25 / 175),    # 25 / (100 + 100 - 25)
           ([2, 2, 7, 7], 25 / 100),      # incluse
           ([5, 5, 5, 5], 0.0)]           # aire nulle
    for b, attendu in cas:
        assert np.isclose(iou(a, b)[0, 0], attendu), b


def test_nms_a_la_main():
    b = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]])  # IoU des deux premières : 90/110
    s = np.array([0.8, 0.9, 0.7])
    assert nms(b, s, 0.5).tolist() == [1, 2]
    assert nms(b, s, 0.85).tolist() == [1, 0, 2]
    assert nms(b, s, 0.5, np.array([0, 1, 0])).tolist() == [1, 0, 2]
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5).tolist() == []


def test_nms_en_chaine():
    # B recouvre A et C, mais A et C se recouvrent peu : B supprimée par A ne doit pas supprimer C
    b = np.array([[0, 0, 10, 10], [4, 0, 14, 10], [8, 0, 18, 10]])
    assert nms(b, np.array([0.9, 0.8, 0.7]), 0.4).tolist() == [0, 2]


def test_contre_torchvision():
    for _ in range(20):
        a, b = boites_hasard(200), boites_hasard(80)
        s, c = hasard.permutation(200) / 200, hasard.integers(0, 2, 200)
        assert np.allclose(iou(a, b), box_iou(torch.tensor(a), torch.tensor(b)).numpy())
        for seuil in (0.3, 0.5, 0.7):
            ta, ts = torch.tensor(a), torch.tensor(s)
            assert nms(a, s, seuil).tolist() == nms_torchvision(ta, ts, seuil).tolist()
            assert nms(a, s, seuil, c).tolist() == batched_nms(ta, ts, torch.tensor(c), seuil).tolist()


def test_association_et_ap():
    verite = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float)
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [100, 100, 110, 110], [50, 50, 60, 60]], float)
    s = np.array([0.9, 0.8, 0.7, 0.6])
    assert associer(b, s, verite, 0.5).tolist() == [0, -1, -1, 1]
    # précision 1 jusqu'au rappel 0,5 (51 points) puis 2/4 (50 points)
    vp = np.array([True, False, False, True])
    assert np.isclose(precision_moyenne(s, vp, 2), (51 * 1 + 50 * 0.5) / 101)


if __name__ == "__main__":
    for nom, test in list(globals().items()):
        if nom.startswith("test_"):
            test()
            print("ok", nom)
