import os
import csv
import xml.etree.ElementTree as ET

# Contrôle qualité des annotations (EF1)
# À lancer depuis le dossier du projet : python controle_qualite.py

dossier_xml = "data/VOC2028/Annotations"
classes_valides = ["hat", "person"]

anomalies = []   # chaque anomalie = (fichier, type, détail)
nb_fichiers = 0
nb_objets = 0

# Lecture de tous les fichiers XML, un par un
for nom in sorted(os.listdir(dossier_xml)):
    if not nom.endswith(".xml"):
        continue
    nb_fichiers = nb_fichiers + 1

    racine = ET.parse(os.path.join(dossier_xml, nom)).getroot()

    # Taille de l'image
    largeur = int(racine.find("size/width").text)
    hauteur = int(racine.find("size/height").text)
    if largeur <= 0 or hauteur <= 0:
        anomalies.append((nom, "taille_image_invalide", str(largeur) + "x" + str(hauteur)))

    # Annotation vide : aucun objet dans le fichier
    objets = racine.findall("object")
    if len(objets) == 0:
        anomalies.append((nom, "annotation_vide", ""))

    # Contrôle de chaque objet du fichier
    boites_vues = []
    for obj in objets:
        nb_objets = nb_objets + 1

        classe = obj.find("name").text.strip()
        xmin = int(float(obj.find("bndbox/xmin").text))
        ymin = int(float(obj.find("bndbox/ymin").text))
        xmax = int(float(obj.find("bndbox/xmax").text))
        ymax = int(float(obj.find("bndbox/ymax").text))
        boite = (classe, xmin, ymin, xmax, ymax)

        # Classe qui n'existe pas dans le sujet
        if classe not in classes_valides:
            anomalies.append((nom, "classe_hors_sujet", classe))

        # Boîte invalide : largeur ou hauteur nulle ou négative
        if xmax <= xmin or ymax <= ymin:
            anomalies.append((nom, "boite_invalide", str(boite)))

        # Boîte qui dépasse de l'image
        if xmin < 0 or ymin < 0 or xmax > largeur or ymax > hauteur:
            anomalies.append((nom, "boite_hors_image", str(boite) + " image " + str(largeur) + "x" + str(hauteur)))

        # Boîte dupliquée : même classe et mêmes coordonnées dans le même fichier
        if boite in boites_vues:
            anomalies.append((nom, "boite_dupliquee", str(boite)))
        boites_vues.append(boite)

# Résumé affiché dans le terminal
types = ["classe_hors_sujet", "annotation_vide", "boite_invalide",
         "boite_hors_image", "boite_dupliquee", "taille_image_invalide"]

print("Fichiers XML lus :", nb_fichiers)
print("Objets lus       :", nb_objets)
print()
print("type".ljust(25), "anomalies".rjust(10), "fichiers".rjust(10))
for t in types:
    liste = [a for a in anomalies if a[1] == t]
    fichiers_concernes = set(a[0] for a in liste)
    print(t.ljust(25), str(len(liste)).rjust(10), str(len(fichiers_concernes)).rjust(10))

# Rapport complet enregistré dans un fichier CSV
os.makedirs("resultats", exist_ok=True)
with open("resultats/rapport_anomalies.csv", "w", newline="") as f:
    ecrivain = csv.writer(f)
    ecrivain.writerow(["fichier", "type", "detail"])
    ecrivain.writerows(anomalies)

print()
print("Rapport enregistré : resultats/rapport_anomalies.csv")
