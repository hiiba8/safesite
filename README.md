# SafeSite

Detects heads with and without a hard hat in construction site images, and writes a JSON alert for each image.
Project for the Advanced Computer Vision course(2026-2027).

Selected detector: YOLO11s, compared with Faster R-CNN ResNet50-FPN. A CNN trained from scratch is also compared with ResNet18 on cropped heads.

## Installation

Python 3.9 (tested with 3.9.6 on macOS, Apple M1).

```
git clone https://github.com/hiiba8/safesite
cd safesite
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Main versions: torch 2.8.0, torchvision 0.23.0, ultralytics 8.4.224, numpy 1.26.4, opencv-python 4.11.0.86. The detectors were trained on Kaggle (two Tesla T4 GPUs) with torch 2.11.0.

## Data

Download the [SHWD](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset) dataset and place it as follows:

```
data/VOC2028/Annotations/*.xml
data/VOC2028/JPEGImages/*.jpg
```

The split we used is in `splits/`. There is no need to run `decoupage.py` again.

## Weights

- Classifiers: in the repository, `resultats/cnn/<run>/meilleur.pt`.
- Detectors: in the [Releases](https://github.com/hiiba8/safesite/releases), because Faster R-CNN exceeds GitHub's 100 MB limit per file. Place them as follows:

| Release file | Location |
|---|---|
| `yolo11s_best.pt` | `resultats/detection/yolo11s/weights/best.pt` |
| `frcnn_r50_meilleur.pt` | `resultats/detection/frcnn_r50/meilleur.pt` |

## Demo

```
python alerte.py path/to/images
python demo.py --images path/to/images
```

`alerte.py` writes a JSON file and an annotated image for each photo in `resultats/alertes/`. `demo.py` opens a local page with the image, the annotated result and the JSON. The interface is in French.

On a Mac, Faster R-CNN runs on the CPU: the M1 GPU gave wrong outputs.

## Reproducing the experiments

Run the commands from the repository root, in this order.

```
python decoupage.py
python controle_qualite.py
python tailles_boites.py
python baseline_couleur.py

python preparer_tetes.py
python modele_cnn.py
python experiences.py
python entrainer_cnn.py --nom sgd_lr1e-1_g43 --optimiseur sgd --lr 0.1 --graine 43
python entrainer_cnn.py --nom sgd_lr1e-1_g44 --optimiseur sgd --lr 0.1 --graine 44
python entrainer_resnet.py
python comparer.py

python preparer_detection.py
```

`preparer_detection.py` creates `data/safesite_detection.zip`, to upload to Kaggle as a dataset. Then, in a notebook with that dataset attached, a T4 x2 GPU and Internet access:

```
!git clone https://github.com/hiiba8/safesite
!pip install -q ultralytics==8.4.224
!cd safesite && python lancer_kaggle.py
```

Copy the resulting `resultats/detection` folder into `resultats/`.

The default seed is 42. `experiences.py` skips runs that already exist in `resultats/cnn`: delete their folders to run them again. Thresholds are tuned on the validation set and saved in `resultats/detection/<model>/seuils.json`.

## Final test

The test set was used only once, after the models and thresholds were chosen. Results: `resultats/detection/comparaison_test.csv` and `resultats/cnn/mesures_test.csv`.

```
python preparer_detection.py --ensembles test
python predire_detection.py --ensemble test --appareil cpu
python evaluer_detection.py --ensemble test
python evaluer_classification.py
```

`evaluer_classification.py` refuses to run again if its results file already exists.

## Checks

```
python test_detection.py
python test_alerte.py
```
