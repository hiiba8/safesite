import torch
from torch import nn


class CNNCasque(nn.Module):
    def __init__(self, canaux=(16, 32, 64, 128), dropout=0.0):
        super().__init__()
        couches = []
        entree = 3
        for i, c in enumerate(canaux):
            if i > 0:
                couches.append(nn.MaxPool2d(2))
            for _ in range(2):
                # pas de biais : le décalage appris par la BatchNorm joue déjà ce rôle
                couches += [nn.Conv2d(entree, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
                entree = c
        self.extracteur = nn.Sequential(*couches)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.sortie = nn.Linear(entree, 1)

    def forward(self, x):
        x = self.gap(self.extracteur(x)).flatten(1)
        return self.sortie(self.dropout(x)).squeeze(1)  # logit de « sans casque »


def tableau(modele, cote=64):
    formes = {}
    crochets = [m.register_forward_hook(lambda m, e, s: formes.__setitem__(m, tuple(s.shape[1:])))
                for m in modele.modules() if not list(m.children())]
    modele.eval()
    with torch.no_grad():
        modele(torch.zeros(1, 3, cote, cote))
    for c in crochets:
        c.remove()

    n, canaux, champ, pas = cote, 3, 1, 1
    total = operations = 0
    print(f"{'couche':<20}{'sortie calculée':>18}{'sortie mesurée':>18}{'calcul':>10}{'code':>10}{'champ':>7}")
    for m, mesuree in formes.items():
        params = 0
        if isinstance(m, nn.Conv2d):
            k, p, s = m.kernel_size[0], m.padding[0], m.stride[0]
            params = k * k * canaux * m.out_channels
            canaux = m.out_channels
            n = (n + 2 * p - k) // s + 1
            operations += params * n * n
            champ, pas = champ + (k - 1) * pas, pas * s
            nom = f"Conv {k}x{k}, {canaux}"
        elif isinstance(m, nn.MaxPool2d):
            k, s = m.kernel_size, m.stride
            n = (n - k) // s + 1
            champ, pas = champ + (k - 1) * pas, pas * s
            nom = "MaxPool 2x2"
        elif isinstance(m, nn.BatchNorm2d):
            params = 2 * canaux
            nom = "BatchNorm"
        elif isinstance(m, nn.AdaptiveAvgPool2d):
            n = 1
            nom = "GAP"
        elif isinstance(m, nn.Linear):
            params = canaux + 1
            operations += canaux
            canaux = 1
            nom = "Linéaire"
        else:
            continue
        calculee = (1,) if isinstance(m, nn.Linear) else (canaux, n, n)
        reels = sum(p.numel() for p in m.parameters())
        assert calculee == mesuree and params == reels, nom
        total += params
        print(f"{nom:<20}{'x'.join(map(str, calculee)):>18}{'x'.join(map(str, mesuree)):>18}"
              f"{params:>10}{reels:>10}{champ if n > 1 else '-':>7}")
    assert total == sum(p.numel() for p in modele.parameters())
    print("total :", total, "paramètres |", round(operations / 1e6, 1), "M multiplications-additions |",
          round(4 * total / 1e6, 2), "Mo en float32")


if __name__ == "__main__":
    tableau(CNNCasque())
