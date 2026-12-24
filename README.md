# Projet 7 — Robotique Logistique, Navigation AGV & Pick-and-Place 4.0

Master 2 Pro IABD — Vision par Ordinateur, Traitement d'Images & OpenCV 4.x
ASCENCIA — KEYCE (2026-2027) — Contrôle Continu, 1 étudiant = 1 pipeline complet M1 → M6.

Pipeline de perception complet pour cellule logistique, sur datasets réels :

| Module | Brique du cours | Implémentation Projet 7 |
|---|---|---|
| M1 | Fondamentaux, couleurs, histogrammes | ROI convoyeur, masques HSV/YCrCb des bandes de guidage (jaune/rouge/bleu), histogramme de luminance, percentiles P5/P50/P95, entropie de Shannon |
| M2 | Prétraitement, filtres, morphologie | Redressement perspectif `warpPerspective` + `INTER_CUBIC` des étiquettes, `CLAHE` (canal L), `Black-Hat`, fermeture avec noyau anisotrope `(21,7)` pour les codes-barres |
| M3 | Gradients, Hough, points clés | `Canny`, `HoughLinesP` (guidage AGV : Δx latéral, Δψ de cap), `ORB` + `BFMatcher`, `findContours`/`moments`/`minAreaRect` (pose de pince `(cx, cy, θ)`), `QRCodeDetector` |
| M4 | Segmentation avancée | QR : `adaptiveThreshold` vs `Otsu` ; Bac de tri : `THRESH_OTSU` → `distanceTransform` → `connectedComponentsWithStats` → `watershed` ; `GrabCut` sur l'objet prioritaire |
| M5 | HOG, BoVW, SVM, NMS | COIL-100 (10 classes) : HOG + `LinearSVC` **vs** BoVW (`ORB` + `MiniBatchKMeans` K=64) + histogramme HSV L2 + `LinearSVC` ; NMS vectorisée par IoU ; fenêtre glissante |
| M6 | Vidéo, MOG2, flot optique | `MOG2` (learningRate 0.001) + zone d'exclusion / Tripwire → arrêt d'urgence virtuel, `CamShift`, `calcOpticalFlowPyrLK`, `calcOpticalFlowFarneback` (odométrie visuelle) |

## 1. Arborescence

```
projet7_robotique/
├── README.md                        # ce fichier
├── requirements.txt                 # opencv-python>=4.8, numpy, scikit-learn, matplotlib, joblib
├── audit_dataset.py                 # audit officiel + dataset_audit_report.json (témoins SHA-256)
├── pipeline_m1_to_m6.py             # classes MasterVisionPipelineM1toM6 + ProfilingMetrics (M1 → M6)
├── train_eval_m5.py                 # entraînement HOG/BoVW + SVM, matrices de confusion, F1
├── warehouse_scene.py               # génère la scène logistique de démonstration + dataset QR synthétique
├── demo_main.py                     # démo HUD (vidéo MP4), planche M1-M6, profilage ms/FPS, export 3D
├── viewer/                          # visualisation 3D interactive (three.js, hors-ligne)
│   ├── index.html · style.css · main.js · data.js · vendor/
├── models/                          # m5_hog_svm.joblib, m5_bovw_svm.joblib
├── outputs/                         # vidéo HUD, planche, matrices, JSON, viewer_data.json
├── datasets/                        # datasets téléchargés (non fournis dans l'archive)
└── Rapport_Recherche_Projet7.md     # réponses aux 10 questions de recherche (M1 → M6)
```

## 2. Datasets vérifiés et reproductibles

| Dataset | Source officielle | Contenu utilisé |
|---|---|---|
| **COIL-100** (Columbia) | https://cave.cs.columbia.edu/repository/COIL-100 · archive `https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip` | 7 200 images 128×128 (100 objets × 72 poses) ; 10 classes `obj1..obj10` = **720 images** ; split angles pairs (train 360) / impairs (test 360) |
| **TUM RGB-D** `freiburg1_desk` | https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz | 613 images RGB 640×480 (+ `groundtruth.txt`) pour M1/M2/M3/M6 et l'odométrie visuelle |
| **QR / codes-barres** | Jeu QR logistiques généré avec `cv2.QRCodeEncoder` (36 images : nettes, flou+bruit, ombre) — le dataset Muenster BarcodeDB n'est pas embarqué | évaluation du taux de décodage avant/après redressement + seuillage adaptatif ; l'étiquette QR logistique des colis est produite sans dépendance externe |

Installation des datasets (déjà extraits dans `datasets/` sur ce poste) :

```bash
mkdir -p datasets && cd datasets
curl -L -o coil-100.zip https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip
unzip -q coil-100.zip -d coil-100
curl -L -o rgbd_dataset_freiburg1_desk.tgz https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
mkdir -p tum_rgbd && tar -xzf rgbd_dataset_freiburg1_desk.tgz -C tum_rgbd rgbd_dataset_freiburg1_desk/rgb rgbd_dataset_freiburg1_desk/rgb.txt rgbd_dataset_freiburg1_desk/groundtruth.txt
```

## 3. Installation et exécution

```bash
pip install -r requirements.txt

# 1) Audit des datasets -> dataset_audit_report.json
python audit_dataset.py

# 2) Scène de démonstration + dataset QR synthétique (déjà générés)
python warehouse_scene.py

# 3) Module 5 : entraînement + évaluation COIL-100 -> models/, outputs/m5_*.png
python train_eval_m5.py

# 4) Démonstration HUD complète (300 trames) + profilage + export 3D
python demo_main.py
```

### Visualisation 3D interactive

```bash
python -m http.server 8777 --bind 127.0.0.1
# puis ouvrir http://127.0.0.1:8777/viewer/index.html
```

La scène 3D (three.js chargé localement, aucun accès Internet nécessaire) lit `viewer/data.js` :

- **AGV** jaune qui suit la bande de guidage, avec la dérive latérale Δx et le cap Δψ mesurés par M3 ;
- **convoyeur** : colis et étiquettes QR décodées (`COLIS-042`, `COLIS-107`), voyant vert quand le QR est lu ;
- **bac de tri** : les 3 objets COIL-100 (obj2 pomme, obj4 tomate, obj7 canette), boîtes orientées `minAreaRect`, axe d'inertie θ, étiquettes HOG/BoVW, anneau cyan sur l'objet prioritaire et **pince Pick-and-Place** qui descend, ferme et soulève l'objet ;
- **zone d'exclusion** : opérateur animé, volume rouge clignotant et bandeau **ARRÊT D'URGENCE** dès que `MOG2 ∩ zone > seuil` ;
- panneaux : profilage ms par module, FPS moyen, métriques M5, état temps réel (Δx, Δψ, entropie, flot, QR brut/redressé), prédictions des 3 objets, matrices de confusion et planche M1 → M6 en modale ;
- commandes : lecture/pause, curseur de trame, vitesse, cases des couches, caméras (Vue globale, AGV, Convoyeur, Bac de tri, Zone), rotation auto, bouton **Panneaux** pour les écrans étroits.

> La scène logistique est volontairement **schématique** (générée par OpenCV) pour la démonstration HUD/3D. Toutes les métriques (M5, QR, audit) sont mesurées sur les datasets réels COIL-100, TUM RGB-D et le jeu QR synthétique.

## 4. Résultats mesurés (exécution sur ce poste)

| Élément | Résultat |
|---|---|
| Audit COIL-100 | 7 200 images vérifiées (128×128×3), sous-ensemble 10 classes complet (72 poses/classe) |
| Audit TUM RGB-D | 613 images RGB vérifiées (640×480×3) |
| Audit QR synthétique | 36 images vérifiées (234×234×3) |
| M5 HOG + LinearSVC | accuracy **100,0 %**, F1 macro **100,0 %** (360 test) |
| M5 BoVW (ORB+KMeans K=64) + HSV + LinearSVC | accuracy **99,2 %**, F1 macro **99,2 %** (360 test) |
| QR — scène (300 trames) | brut : 159/300 · redressé + adaptatif : 195/300 |
| QR — jeu synthétique (36 images) | Otsu global 24/36 (0/12 sous ombre) · adaptatif **36/36** (12/12 sous ombre) |
| TUM RGB-D (36 trames, pas 16) | ORB moyen 498,2 points · entropie moyenne 7,51 bits |
| Profilage moyen / trame | M1 4,0 · M2 2,6 · M3 58,6 · M4 37,6 · M5 6,5 · M6 21,9 ms → **131,2 ms** soit **7,6 FPS** (Qt/CPU, sans GPU) |
| Sécurité M6 | arrêt d'urgence virtuel sur les trames **127 à 246** (120 trames), opérateur immobile toujours détecté grâce à `learningRate = 0.001` |

Le détail complet est dans `outputs/pipeline_summary.json`, `outputs/qr_metrics.json`, `outputs/tum_odometry.json`, `outputs/m5_metrics.json`.

## 5. Livrables produits

- `outputs/demo_projet7_hud.mp4` — démonstration HUD annotée (300 trames, 640×400, 15 FPS) ;
- `outputs/planche_m1_m6.png` — planche comparative M1 → M6 (trame 180) ;
- `outputs/annotated_frame_0180.png` — image annotée de référence ;
- `outputs/m5_confusion_hog.png`, `outputs/m5_confusion_bovw.png` — matrices de confusion ;
- `outputs/pipeline_summary.json`, `outputs/qr_metrics.json`, `outputs/tum_odometry.json`, `outputs/viewer_data.json` ;
- `dataset_audit_report.json` — rapport d'audit SHA-256 ;
- `viewer/` — visualisation 3D interactive ; `Rapport_Recherche_Projet7.md` — réponses aux 10 questions.

## 6. Nommage de l'archive de livraison

Renommer le dossier en `M2_IABD_Projet7_[NOM_Prenom]` avant de zipper, puis exporter le rapport de recherche en PDF (`Rapport_Recherche_Projet7_[NOM].pdf`) conformément au barème officiel.
