import os
import statistics
import numpy as np
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

dossier_xml = "data/VOC2028/Annotations"

# surface relative (boîte / image) de chaque boîte, par classe
surfaces = {"hat": [], "person": []}
# nombre de boîtes petites / moyennes / grandes (en pixels, convention COCO)
tailles = {"hat": [0, 0, 0], "person": [0, 0, 0]}

for nom in sorted(os.listdir(dossier_xml)):
    if not nom.endswith(".xml"):
        continue

    racine = ET.parse(os.path.join(dossier_xml, nom)).getroot()
    largeur = int(racine.find("size/width").text)
    hauteur = int(racine.find("size/height").text)

    for obj in racine.findall("object"):
        classe = obj.find("name").text.strip()
        if classe not in surfaces:
            continue    # on ignore les dog

        xmin = int(float(obj.find("bndbox/xmin").text))
        ymin = int(float(obj.find("bndbox/ymin").text))
        xmax = int(float(obj.find("bndbox/xmax").text))
        ymax = int(float(obj.find("bndbox/ymax").text))

        surface_boite = (xmax - xmin) * (ymax - ymin)
        surfaces[classe].append(surface_boite / (largeur * hauteur))

        if surface_boite < 32 * 32:
            tailles[classe][0] += 1
        elif surface_boite < 96 * 96:
            tailles[classe][1] += 1
        else:
            tailles[classe][2] += 1

for classe in ["hat", "person"]:
    s = [x * 100 for x in surfaces[classe]]    # en % de la surface de l'image
    n = len(s)
    print(classe, ":", n, "boîtes")
    print("  surface relative (%) : min", round(min(s), 4), "| médiane", round(statistics.median(s), 4),
          "| moyenne", round(statistics.mean(s), 4), "| max", round(max(s), 4))
    print("  petites (< 32x32 px)   :", tailles[classe][0], "soit", round(100 * tailles[classe][0] / n, 1), "%")
    print("  moyennes (32 à 96 px)  :", tailles[classe][1], "soit", round(100 * tailles[classe][1] / n, 1), "%")
    print("  grandes (> 96x96 px)   :", tailles[classe][2], "soit", round(100 * tailles[classe][2] / n, 1), "%")

# Histogramme (échelle logarithmique)
os.makedirs("resultats", exist_ok=True)
bins = np.logspace(-6, 0, 60)
plt.hist(surfaces["hat"], bins=bins, alpha=0.6, label="hat")
plt.hist(surfaces["person"], bins=bins, alpha=0.6, label="person")
plt.xscale("log")
plt.xlabel("surface de la boîte / surface de l'image")
plt.ylabel("nombre de boîtes")
plt.legend()
plt.savefig("resultats/tailles_boites.png")