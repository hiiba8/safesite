import numpy as np


def precision_rappel_f1(reel, predit):
    vp = (reel & predit).sum()
    p = vp / predit.sum() if predit.any() else 0.0
    r = vp / reel.sum() if reel.any() else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def mesurer(sans, predit):
    """sans, predit : booléens, True = sans casque."""
    m_sans, m_avec = precision_rappel_f1(sans, predit), precision_rappel_f1(~sans, ~predit)
    return {"sans": m_sans, "avec": m_avec, "f1_macro": (m_sans[2] + m_avec[2]) / 2,
            "matrice": [[int((sans & predit).sum()), int((sans & ~predit).sum())],
                        [int((~sans & predit).sum()), int((~sans & ~predit).sum())]]}


def par_groupe(sans, predit, scut, surface):
    groupes = [("global", np.ones_like(sans)), ("hors SCUT", ~scut), ("SCUT", scut),
               ("< 32x32", surface < 32 ** 2),
               ("32 à 96", (surface >= 32 ** 2) & (surface < 96 ** 2)),
               (">= 96x96", surface >= 96 ** 2),
               ("hors SCUT, < 32x32", ~scut & (surface < 32 ** 2))]
    lignes = []
    for nom, g in groupes:
        if not g.any():
            continue
        m = mesurer(sans[g], predit[g])
        print(f"\n{nom} ({sans[g].sum()} sans casque, {(~sans[g]).sum()} avec)")
        for classe, cle, present in [("sans casque", "sans", sans[g].any()), ("avec casque", "avec", (~sans[g]).any())]:
            if present:
                p, r, f = m[cle]
                print(f"  {classe} | précision {p:.3f} | rappel {r:.3f} | F1 {f:.3f}")
                lignes.append([nom, classe, round(p, 4), round(r, 4), round(f, 4)])
        if sans[g].any() and not sans[g].all():
            print(f"  F1 macro {m['f1_macro']:.3f} | matrice (réel x prédit, ordre sans, avec) {m['matrice']}")
    return lignes
