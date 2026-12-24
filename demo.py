import argparse
import base64
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from alerte import Detecteur, analyser, lister, modele_retenu, modeles_prets

page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo.html")
poids_max = 50 * 1024 ** 2


class Demo:
    def __init__(self, dossier, appareil):
        self.exemples = {os.path.basename(c): c for c in lister([dossier])} if dossier else {}
        self.appareil = appareil
        self.detecteurs = {}
        self.verrou = threading.Lock()  # une seule inférence à la fois, le temps affiché reste juste

    def detecteur(self, nom):
        if nom not in self.detecteurs:
            d = Detecteur(nom, self.appareil)
            d(np.zeros((960, 960, 3), np.uint8))  # la première inférence est lente et fausserait le temps affiché
            self.detecteurs[nom] = d
        return self.detecteurs[nom]

    def analyser(self, donnees, image, nom):
        img = cv2.imdecode(np.frombuffer(donnees, np.uint8), cv2.IMREAD_COLOR) if donnees else None
        if img is None:
            raise ValueError("Image illisible : utiliser un fichier JPEG ou PNG.")
        with self.verrou:
            detecteur = self.detecteur(nom)
            debut = time.perf_counter()
            resultat, annotee = analyser(detecteur, img, image)
            ms = 1000 * (time.perf_counter() - debut)
        jpeg = cv2.imencode(".jpg", annotee, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        return {"resultat": resultat, "ms": round(ms), "annotee": base64.b64encode(jpeg).decode()}


class Requete(BaseHTTPRequestHandler):
    demo = None

    def repondre(self, code, contenu, genre="application/json"):
        if not isinstance(contenu, bytes):
            contenu = json.dumps(contenu, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", genre)
        self.send_header("Content-Length", str(len(contenu)))
        self.end_headers()
        self.wfile.write(contenu)

    def do_GET(self):
        chemin = unquote(urlsplit(self.path).path)
        if chemin == "/":
            with open(page, "rb") as f:
                self.repondre(200, f.read(), "text/html; charset=utf-8")
        elif chemin == "/config":
            self.repondre(200, {"modeles": modeles_prets(), "retenu": modele_retenu,
                                "exemples": list(self.demo.exemples)})
        elif chemin.startswith("/exemples/") and chemin[10:] in self.demo.exemples:
            with open(self.demo.exemples[chemin[10:]], "rb") as f:
                self.repondre(200, f.read(), "application/octet-stream")
        else:
            self.repondre(404, {"erreur": "Page introuvable"})

    def do_POST(self):
        url = urlsplit(self.path)
        options = {k: v[0] for k, v in parse_qs(url.query).items()}
        taille = int(self.headers.get("Content-Length", 0))
        if url.path != "/analyser" or options.get("modele") not in modeles_prets():
            return self.repondre(404, {"erreur": "Modèle introuvable"})
        if taille > poids_max:
            self.close_connection = True
            return self.repondre(413, {"erreur": "Image trop lourde (50 Mo au plus)."})
        try:
            self.repondre(200, self.demo.analyser(self.rfile.read(taille), options.get("image", ""), options["modele"]))
        except ValueError as e:
            self.repondre(400, {"erreur": str(e)})
        except Exception as e:
            self.repondre(500, {"erreur": f"{type(e).__name__} : {e}"})
            raise

    def log_message(self, *_):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", help="dossier d'images proposées dans la page")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--appareil", default=None)
    p.add_argument("--sans-navigateur", action="store_true")
    args = p.parse_args()
    if not modeles_prets():
        raise SystemExit("Aucun détecteur prêt : il faut les poids et seuils.json dans resultats/detection/<nom>")
    if args.images and not os.path.isdir(args.images):
        raise SystemExit("Dossier introuvable : " + args.images)

    Requete.demo = Demo(args.images, args.appareil)
    # accessible depuis cette machine seulement
    serveur = ThreadingHTTPServer(("127.0.0.1", args.port), Requete)
    adresse = f"http://127.0.0.1:{args.port}"
    print("Démo :", adresse, "| Ctrl+C pour arrêter", flush=True)
    if not args.sans_navigateur:
        webbrowser.open(adresse)
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
