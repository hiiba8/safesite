import os
import csv
import random
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET

dossier_xml = "data/VOC2028/Annotations"
dossier_img = "data/VOC2028/JPEGImages"
graine = 42
seuil = 5    # distance de Hamming maximale (sur 64 bits) pour parler de quasi-doublon

# Vérification : les deux dossiers existent
for dossier in [dossier_xml, dossier_img]:
    if not os.path.isdir(dossier):
        raise SystemExit("Dossier introuvable : " + os.path.abspath(dossier)
                         + "\nRemettre les données dans data/ et lancer le script depuis le dossier du projet.")

# Étape 1 : retrouver chaque image par son numéro (extension .jpg ou .JPG)
images = {}
for nom in os.listdir(dossier_img):
    if nom.startswith("."):
        continue    # fichiers cachés de macOS (.DS_Store, ._xxx)
    images[os.path.splitext(nom)[0]] = nom

numeros = sorted(nom[:-4] for nom in os.listdir(dossier_xml) if nom.endswith(".xml") and not nom.startswith("."))

# Étape 2 : empreinte de chaque image (dHash, 64 bits) et nombre d'objets par classe
empreintes = []
nb_objets = {}    # numéro -> (nb hat, nb person)
lisibles = []     # numéros des images lues correctement
problemes = []    # (numéro, raison) des images écartées

for numero in numeros:
    if numero not in images:
        problemes.append((numero, "image absente"))
        continue
    try:
        img = Image.open(os.path.join(dossier_img, images[numero]))
        img.draft("L", (80, 80))                  # lecture JPEG rapide en petite taille
        img = img.convert("L").resize((9, 8))     # niveaux de gris, 9 colonnes x 8 lignes
        pixels = np.array(img)
    except OSError as erreur:                 # image abîmée, tronquée ou vide
        problemes.append((numero, str(erreur)))
        continue
    lisibles.append(numero)
    empreintes.append((pixels[:, 1:] > pixels[:, :-1]).flatten())   # 64 booléens

    racine = ET.parse(os.path.join(dossier_xml, numero + ".xml")).getroot()
    noms = [o.find("name").text.strip() for o in racine.findall("object")]
    nb_objets[numero] = (noms.count("hat"), noms.count("person"))

# Les images écartées sont notées dans un fichier (anomalies à citer dans le rapport, EF1)
os.makedirs("resultats", exist_ok=True)
with open("resultats/images_ecartees.csv", "w", newline="") as f:
    ecrivain = csv.writer(f)
    ecrivain.writerow(["numero", "raison"])
    ecrivain.writerows(problemes)
print("Images lues :", len(lisibles), "| images écartées :", len(problemes))
for numero, raison in problemes[:10]:
    print("  écartée :", numero, "->", raison)

numeros = lisibles
if len(numeros) == 0:
    raise SystemExit("Aucune image lisible : le dossier data/ est vide ou incomplet.")

empreintes = np.array(empreintes)    # tableau (nb images, 64)

# Étape 3 : regrouper les quasi-doublons (distance de Hamming <= seuil)
groupe = np.arange(len(numeros))     # au début, chaque image est son propre groupe
nb_paires = 0

for i in range(len(numeros) - 1):
    distances = (empreintes[i + 1:] != empreintes[i]).sum(axis=1)
    for k in np.where(distances <= seuil)[0]:
        j = i + 1 + k
        nb_paires = nb_paires + 1
        if nb_paires <= 5:
            print("paire :", numeros[i], numeros[j], "distance", distances[k])
        groupe[groupe == groupe[j]] = groupe[i]

tailles_groupes = np.bincount(groupe)
print("Paires de quasi-doublons :", nb_paires)
print("Groupes de plus d'une image :", (tailles_groupes > 1).sum())
print("Images dans ces groupes :", tailles_groupes[tailles_groupes > 1].sum())

print("Plus gros groupes :", sorted(tailles_groupes[tailles_groupes > 1].tolist(), reverse=True)[:10])
g_max = np.argmax(tailles_groupes)
print("Images du plus gros groupe :", [numeros[i] for i in np.where(groupe == g_max)[0][:6]])

# Étape 3 bis : les images PartA viennent de caméras de salles de classe (SCUT-HEAD).
# Les mêmes salles reviennent souvent : on les garde toutes dans un seul groupe.
indices_partA = [i for i in range(len(numeros)) if numeros[i].startswith("PartA")]
for i in indices_partA:
    groupe[groupe == groupe[i]] = groupe[indices_partA[0]]
print("Images PartA regroupées :", len(indices_partA))

# Étape 4 : découpage 70 / 15 / 15, en gardant chaque groupe d'un seul côté
# On équilibre 3 quantités à la fois : images, têtes hat, têtes person.
# Les plus gros groupes sont placés en premier ; chaque groupe va dans l'ensemble
# qui reste le moins rempli après l'ajout, par rapport à son objectif.
membres_groupes = {}
for i in range(len(numeros)):
    membres_groupes.setdefault(int(groupe[i]), []).append(numeros[i])

ids_groupes = sorted(membres_groupes)
random.seed(graine)
random.shuffle(ids_groupes)
ids_groupes.sort(key=lambda g: len(membres_groupes[g]), reverse=True)    # à taille égale, l'ordre aléatoire est gardé

parts = {"train": 0.70, "val": 0.15, "test": 0.15}
ensembles = {"train": [], "val": [], "test": []}
contenu = {nom: np.zeros(3) for nom in parts}    # images, hat, person déjà placés

total = np.array([len(numeros),
                  sum(nb_objets[n][0] for n in numeros),
                  sum(nb_objets[n][1] for n in numeros)], dtype=float)
total = np.maximum(total, 1)    # évite une division par zéro si une classe est absente

for g in ids_groupes:
    membres = membres_groupes[g]
    ajout = np.array([len(membres),
                      sum(nb_objets[n][0] for n in membres),
                      sum(nb_objets[n][1] for n in membres)], dtype=float)
    poids = ajout / total    # un groupe riche en hat est placé surtout selon les hat
    remplissage = {nom: (poids * (contenu[nom] + ajout) / (parts[nom] * total)).sum() for nom in parts}
    choix = min(remplissage, key=remplissage.get)
    ensembles[choix] = ensembles[choix] + membres
    contenu[choix] = contenu[choix] + ajout

train, val, test = ensembles["train"], ensembles["val"], ensembles["test"]

# Étape 5 : sauvegarde et vérifications
os.makedirs("splits", exist_ok=True)
for nom_ens, ens in [("train", train), ("val", val), ("test", test)]:
    with open("splits/" + nom_ens + ".txt", "w") as f:
        f.write("\n".join(sorted(ens)) + "\n")
    nb_hat = sum(nb_objets[n][0] for n in ens)
    nb_person = sum(nb_objets[n][1] for n in ens)
    print(nom_ens, ":", len(ens), "images (" + str(round(100 * len(ens) / total[0], 1)) + " %) |",
          nb_hat, "hat (" + str(round(100 * nb_hat / total[1], 1)) + " %) |",
          nb_person, "person (" + str(round(100 * nb_person / total[2], 1)) + " %)")

for nom_ens, ens in [("train", train), ("val", val), ("test", test)]:
    print("Images PartA dans", nom_ens, ":", sum(n.startswith("PartA") for n in ens))

print("Images communes train/val  :", len(set(train) & set(val)))
print("Images communes train/test :", len(set(train) & set(test)))
print("Images communes val/test   :", len(set(val) & set(test)))
