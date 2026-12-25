# Détection de défauts visuels en production industrielle

Poste de contrôle visuel qui apprend uniquement à partir de pièces conformes, décide conforme ou non conforme
avec une limite de carte de contrôle, et montre où se trouve le défaut. La méthode est **PatchCore**
(Roth et al., CVPR 2022). Elle est mesurée sur quatre produits du jeu de données **MVTec AD** : vis, écrou,
câble et bois.

![Poste d'inspection : câble rejeté pour un fil tordu, la zone hors tolérance est entourée sur la carte d'anomalie](docs/screenshots/poste-cable.png)

## Pourquoi apprendre sur des pièces conformes

Sur une ligne réelle, les défauts sont rares, variés et souvent inédits : il est difficile d'en réunir assez
pour entraîner un classifieur, et un classifieur ne reconnaît que les défauts qu'il a déjà vus. PatchCore
inverse le problème : le modèle mémorise à quoi ressemble une pièce normale, zone par zone, et signale tout
ce qui s'en écarte. Aucun défaut n'est nécessaire pour l'entraîner, ni pour fixer le seuil de décision.

## Résultats

Mesurés sur les images de test de MVTec AD, jamais vues pendant l'apprentissage ni pour régler le seuil.

| Produit | Images de test | AUROC image | AUROC pixel | Exactitude | Défauts détectés | Conformes acceptées |
|---|---:|---:|---:|---:|---:|---:|
| Vis | 160 (41 conformes) | 0,948 | 0,978 | 80,6 % | 76,5 % | 92,7 % |
| Écrou | 115 (22 conformes) | 1,000 | 0,989 | 99,1 % | 100,0 % | 95,5 % |
| Câble | 150 (58 conformes) | 0,999 | 0,988 | 96,7 % | 94,6 % | 100,0 % |
| Bois | 79 (19 conformes) | 0,988 | 0,942 | 86,1 % | 100,0 % | 42,1 % |
| **Moyenne** | | **0,983** | **0,974** | **90,6 %** | **92,8 %** | **82,6 %** |

- **AUROC image** : capacité à classer les pièces défectueuses au-dessus des conformes, tous seuils confondus
  (1 = séparation parfaite). **AUROC pixel** : même mesure pour chaque pixel, par rapport aux contours de défaut
  annotés dans MVTec AD ; elle évalue la localisation.
- **Au seuil de décision** : précision moyenne 95,1 %, F1 0,934.
- **Temps d'inspection** : 0,29 s par pièce (médiane, prétraitement et zones compris) sur le processeur d'un
  portable, Intel Core i5-12500H, sans GPU.

Le détail par type de défaut, les distributions de scores et les courbes ROC sont dans l'onglet
*Performances* du poste et dans [reports/metrics.json](reports/metrics.json).

## Comment le poste décide

1. **Apprendre les pièces conformes.** Un réseau pré-entraîné sur ImageNet (Wide ResNet-50) décrit chaque zone
   de l'image (grille 32 × 32, couches 2 et 3). Les descriptions de 187 à 272 pièces conformes selon le produit
   forment une mémoire, réduite à 1 % de ses éléments par sélection gloutonne (*coreset*).
2. **Comparer chaque zone.** Pour une nouvelle pièce, chaque zone est comparée à la plus proche de la mémoire.
   La distance donne la carte d'anomalie, lissée et ramenée à la taille de l'image ; le score de la pièce est
   son point le plus haut.
3. **Décider avec une carte de contrôle.** 15 % des images conformes d'apprentissage sont mises de côté et jamais
   mémorisées. Leur score donne la dispersion normale ; le seuil est leur moyenne plus trois écarts-types, comme
   la limite haute d'une carte de contrôle. Les zones au-delà du seuil sont entourées et décrites (surface, pic).

## Le poste d'inspection

Une application web (FastAPI et JavaScript sans framework) simule le poste :

- **Ligne** : les images de test défilent dans un ordre aléatoire, environ une pièce toutes les 1,5 s. Chaque
  verdict est comparé à l'étiquette du jeu de test. Les pièces défectueuses y sont majoritaires (74 % pour la
  vis) : le taux de rejet affiché n'est pas celui d'une production réelle.
- **Caméra** : carte d'anomalie en surimpression, contours et numéros des zones hors tolérance.
- **Verdict** : tampon conforme ou non conforme, score face au seuil, zones, étiquette et accord avec le verdict.
- **Carte de contrôle** du score des dernières pièces, avec seuil, moyenne, survol et vue en tableau.
- **Import** d'une image (PNG, JPEG, BMP, TIFF ou WebP) pour l'inspecter avec le modèle du produit choisi.
- **Performances** et **Méthode** : le rapport d'évaluation complet et ses limites.

| | |
|---|---|
| ![Vis rejetée pour une rayure du col](docs/screenshots/poste-vis.png) | ![Écrou déformé rejeté](docs/screenshots/poste-ecrou.png) |
| ![Rapport de performances](docs/screenshots/performances.png) | ![Méthode](docs/screenshots/methode.png) |

## Limites

- **Vis** : près d'un quart des défauts restent sous le seuil, surtout les filets abîmés vus de côté (12 détectés
  sur 23) et les pointes déformées (14 sur 24). La séparation reste bonne (AUROC 0,948), mais ces défauts discrets
  se confondent avec la variabilité normale d'une vis à l'autre.
- **Bois** : le veinage varie beaucoup d'une planche à l'autre et les 37 images conformes de calibration ne couvrent
  pas toute cette diversité : le seuil est trop serré, 11 planches conformes sur 19 sont rejetées. Plus d'images
  conformes, ou un seuil réglé sur la production réelle, corrigeraient ce point.
- **Câble** : 4 inversions de conducteurs sur 12 passent. Chaque zone reste normale prise isolément : c'est l'ordre
  des couleurs qui est faux, ce qu'une comparaison zone par zone ne voit pas.
- **Un modèle par produit et par cadrage.** Une nouvelle référence demande quelques centaines de photos de pièces
  conformes et quelques minutes de calcul, sans annotation.
- **Cadrage** : un recadrage central à 224 px a aussi été évalué (même protocole). Il coupe la pointe et la tête des
  vis : 62,2 % des défauts de vis détectés au lieu de 76,5 %. La pleine image est retenue
  ([reports/variants.json](reports/variants.json)).
- **Export ONNX** : chaque modèle peut être exporté en un graphe ONNX autonome (vérifié contre PyTorch). Sur ce
  processeur, ONNX Runtime n'est pas plus rapide (0,32 s contre 0,29 s par pièce) : PyTorch reste le moteur par
  défaut ([reports/latency.json](reports/latency.json)).

## Lancer le projet

Python 3.11 ou plus récent (testé avec 3.12).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/download_mvtec.py --accept-license   # 4 archives, 1,4 Go, extraites dans data/mvtec
python -m inspection.train                          # environ 15 min sur CPU : models/ et reports/
uvicorn inspection.web.app:app --port 8000          # puis http://127.0.0.1:8000
```

Variables d'environnement : `MVTEC_ROOT` (jeu de données, `data/mvtec` par défaut), `MODELS_DIR`, `REPORTS_DIR`,
`INSPECTION_BACKEND` (`torch` par défaut, `onnx` ou `auto`).

Options :

```bash
python -m inspection.train --categories screw --backbone resnet18    # un produit, réseau plus léger
pip install -r requirements-onnx.txt && python scripts/export_onnx.py
python scripts/latency.py                                             # mesure la latence de ce poste
pip install -r requirements-dev.txt && pytest                         # 54 tests, sans jeu de données
```

Les tests fabriquent des pièces synthétiques au format MVTec AD et utilisent un réseau non entraîné : ils
tournent en une quinzaine de secondes, sans téléchargement.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/status` | Produits, seuils, moteur et disponibilité de la ligne |
| POST | `/api/line/{produit}/next` | Inspecte la pièce suivante de la ligne (image de test) |
| POST | `/api/inspect/{produit}` | Inspecte une image envoyée (`multipart/form-data`, champ `file`, 15 Mo au plus) |
| GET | `/api/station/{produit}` | Compteurs et historique des 60 dernières pièces |
| POST | `/api/station/{produit}/reset` | Remet le poste à zéro |
| GET | `/api/records/{id}` | Détail d'une pièce : score, zones (contours SVG), étiquette |
| GET | `/api/records/{id}/frame.jpg` | Image de la caméra (`heat.png` : carte d'anomalie, `thumb.jpg` : vignette) |
| GET | `/api/report` | Rapport d'évaluation |

La documentation interactive est servie sur `/docs`.

## Organisation

```
inspection/
  data.py        chargement MVTec AD, prétraitement, séparation apprentissage / calibration
  patchcore.py   extracteur de descripteurs, coreset, mémoire, score et carte d'anomalie, seuil
  train.py       apprentissage, calibration et évaluation de chaque produit
  metrics.py     AUROC image et pixel, décisions au seuil, résultats par type de défaut
  inference.py   service d'inspection : verdict, zones hors tolérance, contours
  render.py      couches de carte d'anomalie
  station.py     ligne simulée, historique et compteurs du poste
  web/           API FastAPI et interface
scripts/         téléchargement du jeu de données, export ONNX, mesure de latence
reports/         résultats mesurés (métriques, scores par image, exemples, latence, variantes)
tests/           tests automatisés (pytest)
```

## Données et licence

Images : **MVTec AD**, MVTec Software GmbH, licence
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (usage non commercial, attribution,
partage dans les mêmes conditions). Les images du dossier `reports/examples` et les captures de `docs/screenshots`
en dérivent et restent sous cette licence. Le jeu de données et les modèles entraînés ne sont pas versionnés :
`scripts/download_mvtec.py` les télécharge depuis le serveur officiel, après acceptation explicite de la licence.

- P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, *MVTec AD: A Comprehensive Real-World Dataset for
  Unsupervised Anomaly Detection*, CVPR 2019.
- P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger, *The MVTec Anomaly Detection Dataset*, IJCV 2021.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler, *Towards Total Recall in Industrial Anomaly
  Detection*, CVPR 2022.

## Version précédente

La première version de ce dépôt (tag
[`v1`](https://github.com/rachidbr6/D-tection-de-D-fauts-Visuels-en-Production-Industrielle/tree/v1)) décrivait
une classification supervisée par EfficientNetB0 et un déploiement sur Jetson Nano. Elle ne contenait pas de code
d'entraînement : ses figures étaient tracées par un script (`diag.py`) à partir de valeurs fixées. Cette version
repart d'une méthode mesurée de bout en bout, avec un protocole et des résultats reproductibles. Le rapport PDF
d'origine est conservé :
[Projet_de_detection_des_annomalies_par_CNN__AI_.pdf](Projet_de_detection_des_annomalies_par_CNN__AI_.pdf).

## Auteur

Rachid Bourjila, double diplôme ingénieur ENSGSI Nancy / Mines Rabat, Génie des Systèmes & de l'Innovation /
Génie Informatique.
