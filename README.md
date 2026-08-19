# Détection de Défauts Visuels en Production Industrielle

Projet technique de vision par ordinateur pour la classification automatique de pièces conformes / non conformes sur une ligne de production industrielle simulée, avec déploiement sur edge device.

## Problématique

Le contrôle qualité visuel reste un goulot d'étranglement critique en production : un opérateur humain atteint en moyenne un taux de détection de défauts de 80 à 85 %, taux qui chute en fin de poste ou lors de cadences élevées. Selon McKinsey (2023), 5 à 15 % des pièces produites présentent un défaut non détecté avant expédition.

**Objectif :** détecter automatiquement et en temps réel les pièces non conformes avec une précision supérieure à 94 %, sur un edge device à faible consommation.

## Jeu de données

**MVTec Anomaly Detection (MVTec AD)** — référence académique et industrielle pour la détection d'anomalies visuelles. Sous-ensemble utilisé : vis métalliques, boulons, câbles, texture bois (1 055 images OK / 512 images NOK).

## Approche

1. **Prétraitement et augmentation** — redimensionnement 224×224, normalisation, augmentations (flip, rotation, zoom, luminosité, contraste) pour simuler la variabilité de production.
2. **Modèle** — fine-tuning d'**EfficientNetB0** pré-entraîné sur ImageNet (choisi pour son ratio précision/paramètres : 77,1 % top-1 pour seulement 5,3 M de paramètres, contre 25,6 M pour ResNet-50).
3. **Entraînement en deux phases** :
   - Phase 1 — feature extraction (backbone gelé, tête de classification entraînée, 15 époques).
   - Phase 2 — fine-tuning des 30 dernières couches du backbone (learning rate très faible, 30 époques).
4. **Export** — conversion du modèle au format **ONNX** pour interopérabilité.
5. **Déploiement edge** — inférence via ONNX Runtime sur **Jetson Nano**, optimisation **TensorRT** (gain ×3 à ×5).
6. **Simulation temps réel** — boucle de détection avec **OpenCV** simulant un flux de ligne de production.

## Stack technique

Python, TensorFlow/Keras, EfficientNetB0, ONNX, ONNX Runtime, TensorRT, OpenCV, Jetson Nano.

## Résultats

| Métrique | Valeur |
|---|---|
| Accuracy globale | 96,5 % |
| Recall classe NOK (défaut) | 97,1 % |
| Precision classe NOK | 96,1 % |
| F1-score classe NOK | 96,6 % |

Matrice de confusion sur 400 images de validation : 187 vrais OK, 199 vrais NOK, 8 faux NOK, 6 faux OK.

## Architecture du pipeline

```
Image 224×224×3 → EfficientNetB0 (backbone) → GlobalAveragePooling2D
→ BatchNorm + Dropout → Dense(128, ReLU) → Dense(1, Sigmoid) → P(NOK)
```

## Auteur

Rachid Bourjila — Double diplôme ingénieur ENSGSI Nancy / Mines Rabat, Génie des Systèmes & de l'Innovation / Génie Informatique.

## Période

Année universitaire 2025–2026
