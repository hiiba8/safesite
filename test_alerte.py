import json
from unittest.mock import mock_open, patch

import numpy as np

from alerte import Detecteur, annoter, post_traiter, sortie_metier
from evaluer_detection import filtrer
from predire_detection import appareil_par_defaut

hasard = np.random.default_rng(42)
reglage = {"nms": 0.5, "commune": True, "seuil_sans": 0.2, "seuil_avec": 0.5}


def test_seuil_par_classe():
    b = np.array([[0, 0, 10, 10], [50, 0, 60, 10], [100, 0, 110, 10]], float)
    _, s, c = post_traiter(b, np.array([0.3, 0.3, 0.1]), np.array([0, 1, 0]), reglage)
    assert s.tolist() == [0.3] and c.tolist() == [0]


def test_memes_detections_que_l_evaluation():
    for commune in (False, True):
        for _ in range(20):
            coin = hasard.uniform(0, 200, (300, 2))
            b = np.column_stack([coin, coin + hasard.uniform(10, 80, (300, 2))])
            s, c = hasard.permutation(300) / 300, hasard.integers(0, 2, 300)
            r = dict(reglage, commune=commune)
            obtenu = post_traiter(b, s, c, r)
            eb, es, ec = filtrer([(b, s, c)], r["nms"], commune)[0]
            g = es >= np.where(ec == 0, r["seuil_sans"], r["seuil_avec"])
            for x, y in zip(obtenu, (eb[g], es[g], ec[g])):
                assert np.array_equal(x, y)


def test_sortie_metier():
    d = np.array([[1, 2, 30, 40], [5, 5, 9, 9], [50, 50, 70, 70.04]]), np.array([0.9, 0.8, 0.7]), np.array([0, 1, 0])
    r = json.loads(json.dumps(sortie_metier("a.jpg", (100, 80), d, "yolo11s", reglage)))
    assert (r["alerte"], r["personnes_sans_casque"], r["personnes_avec_casque"]) == (True, 2, 1)
    assert r["detections"][2] == {"classe": "sans_casque", "score": 0.7, "boite": [50.0, 50.0, 70.0, 70.0]}
    casques = tuple(x[1:2] for x in d)
    assert sortie_metier("a.jpg", (100, 80), casques, "yolo11s", reglage)["alerte"] is False


def test_aucune_detection():
    vide = post_traiter(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), reglage)
    r = sortie_metier("a.jpg", (100, 80), vide, "yolo11s", reglage)
    assert r["alerte"] is False and r["detections"] == []
    img = np.zeros((80, 100, 3), np.uint8)
    assert np.array_equal(annoter(img, vide), img)


def test_grande_image_dans_son_repere():
    d = Detecteur.__new__(Detecteur)
    d.reglage = reglage
    vues = []

    def faux_modele(img):
        vues.append(img.shape)
        return np.array([[128.0, 96, 256, 192]]), np.array([0.9]), np.array([0])

    d.modele = faux_modele
    boites, _, _ = d(np.zeros((1920, 2560, 3), np.uint8))
    assert vues == [(960, 1280, 3)]
    assert np.allclose(boites, [[256, 192, 512, 384]])


def test_appareil_par_defaut():
    for cuda, mps, attendu in [(True, False, ("cuda", "cuda")), (False, True, ("mps", "cpu")),
                               (False, False, ("cpu", "cpu"))]:
        with patch("torch.cuda.is_available", return_value=cuda), \
                patch("torch.backends.mps.is_available", return_value=mps):
            assert (appareil_par_defaut("yolo11s"), appareil_par_defaut("frcnn_r50")) == attendu


def test_appareil_impose():
    for impose, attendu in [(None, "cpu"), ("mps", "mps")]:
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=True), \
                patch("alerte.modeles_prets", return_value=["frcnn_r50"]), \
                patch("alerte.open", mock_open(read_data='{"choisi": {}}'), create=True), \
                patch("alerte.charger") as charger:
            Detecteur("frcnn_r50", impose)
        assert charger.call_args[0][1] == attendu


if __name__ == "__main__":
    for nom, test in list(globals().items()):
        if nom.startswith("test_"):
            test()
            print("ok", nom)
