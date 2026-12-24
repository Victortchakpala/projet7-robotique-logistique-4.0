"""
Projet 7 - Module 5 : HOG + BoVW (ORB + KMeans) + SVM sur COIL-100.

Protocole :
  - 10 classes COIL-100 (obj1..obj10), 72 poses / classe (pas de 5 degres) ;
  - split par ANGLE pair / impair (robustesse a la rotation 3D) :
        train = poses 0, 10, 20, ... 350   (36 images / classe)
        test  = poses 5, 15, 25, ... 355   (36 images / classe)
  - Modele A : HOGDescriptor (64x64) + LinearSVC
  - Modele B : BoVW (ORB + MiniBatchKMeans K=64) + histogramme couleur HSV L2 + LinearSVC

Sorties :
  models/m5_hog_svm.joblib, models/m5_bovw_svm.joblib
  outputs/m5_metrics.json, outputs/m5_confusion_hog.png, outputs/m5_confusion_bovw.png
"""
import json
import re
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
COIL = ROOT / "datasets" / "coil-100"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
CLASSES = list(range(1, 11))          # 10 classes d'objets manufacturés
K_BOW = 64                            # taille du codebook visuel BoVW
IMG_SIZE = 64


def parse_name(path: Path):
    m = re.match(r"obj(\d+)__(\d+)\.png", path.name)
    return int(m.group(1)), int(m.group(2))


def load_coil_split():
    by_class = {c: [] for c in CLASSES}
    for p in sorted(COIL.rglob("obj*__*.png")):
        obj, angle = parse_name(p)
        if obj in by_class:
            by_class[obj].append((angle, p))
    train, test = [], []
    for obj, items in by_class.items():
        for angle, p in sorted(items):
            (train if (angle // 5) % 2 == 0 else test).append((p, obj, angle))
    return train, test


def make_hog():
    return cv2.HOGDescriptor(_winSize=(IMG_SIZE, IMG_SIZE), _blockSize=(16, 16),
                             _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9)


def hog_features(img_bgr, hog) -> np.ndarray:
    img64 = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img64, cv2.COLOR_BGR2GRAY)
    return hog.compute(gray).ravel().astype(np.float32)


def hsv_hist(img_bgr, bins=(8, 8, 8)) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    return (hist / (hist.sum() + 1e-6)).astype(np.float32)


def orb_descriptors(img_bgr, orb):
    # ORB est calcule a 128x128 (taille native COIL) : a 64x64, le bord de 15 px ne laisse
    # plus assez de pixels pour detecter des coins FAST stables.
    img128 = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img128, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (4, 4)).apply(gray)
    _, des = orb.detectAndCompute(gray, None)
    return des


def bovw_features(imgs, orb, kmeans=None):
    """Construit (ou utilise) le codebook ORB puis encode chaque image."""
    all_desc = []
    per_img = []
    for im in imgs:
        des = orb_descriptors(im, orb)
        per_img.append(des)
        if des is not None:
            all_desc.append(des)
    if kmeans is None:
        pool = np.vstack(all_desc).astype(np.float32)
        kmeans = MiniBatchKMeans(n_clusters=K_BOW, random_state=42, batch_size=512, n_init=3)
        kmeans.fit(pool)
    feats = []
    for im, des in zip(imgs, per_img):
        hist = np.zeros(K_BOW, dtype=np.float32)
        if des is not None and len(des):
            words = kmeans.predict(des.astype(np.float32))
            np.add.at(hist, words, 1)
        hist /= (np.linalg.norm(hist) + 1e-6)                 # normalisation L2 BoVW
        color = hsv_hist(im)
        color /= (np.linalg.norm(color) + 1e-6)               # normalisation L2 couleur
        feats.append(np.concatenate([hist, color]))
    return np.asarray(feats, dtype=np.float32), kmeans


def evaluate(name, y_true, y_pred, labels, out_dir: Path) -> dict:
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), [f"obj{l}" for l in labels], rotation=45)
    ax.set_yticks(range(len(labels)), [f"obj{l}" for l in labels])
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")
    ax.set_title(f"{name} - Matrice de confusion COIL-100 ({acc*100:.1f}% acc.)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / f"m5_confusion_{name}.png", dpi=120)
    plt.close(fig)
    return {"accuracy": round(float(acc), 4), "precision_macro": round(float(p), 4),
            "recall_macro": round(float(r), 4), "f1_macro": round(float(f1), 4),
            "f1_weighted": round(float(f1_w), 4), "confusion_matrix": cm.tolist()}


def main():
    MODELS.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    train, test = load_coil_split()
    print(f"[COIL-100] train={len(train)}  test={len(test)}  classes={CLASSES}")
    x_train = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p, _, _ in train]
    x_test = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p, _, _ in test]
    y_train = np.array([c for _, c, _ in train])
    y_test = np.array([c for _, c, _ in test])

    hog = make_hog()
    t0 = time.perf_counter()
    f_hog_tr = np.vstack([hog_features(im, hog) for im in x_train])
    f_hog_te = np.vstack([hog_features(im, hog) for im in x_test])
    clf_hog = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    clf_hog.fit(f_hog_tr, y_train)
    pred_hog = clf_hog.predict(f_hog_te)
    hog_time = time.perf_counter() - t0
    res_hog = evaluate("hog", y_test, pred_hog, CLASSES, OUTPUTS)
    print(f"[HOG + LinearSVC] dim={f_hog_tr.shape[1]} acc={res_hog['accuracy']:.3f} "
          f"F1={res_hog['f1_macro']:.3f} ({hog_time:.1f}s)")

    orb = cv2.ORB_create(nfeatures=150)
    t0 = time.perf_counter()
    f_bow_tr, kmeans = bovw_features(x_train, orb, None)
    f_bow_te, _ = bovw_features(x_test, orb, kmeans)
    clf_bow = LinearSVC(C=1.0, max_iter=5000, random_state=42)
    clf_bow.fit(f_bow_tr, y_train)
    pred_bow = clf_bow.predict(f_bow_te)
    bow_time = time.perf_counter() - t0
    res_bow = evaluate("bovw", y_test, pred_bow, CLASSES, OUTPUTS)
    print(f"[BoVW ORB+HSV + LinearSVC] dim={f_bow_tr.shape[1]} acc={res_bow['accuracy']:.3f} "
          f"F1={res_bow['f1_macro']:.3f} ({bow_time:.1f}s)")

    joblib.dump({"kind": "hog_svm", "svm": clf_hog, "classes": CLASSES,
                 "hog_params": {"win": IMG_SIZE, "block": 16, "stride": 8, "cell": 8, "bins": 9}},
                MODELS / "m5_hog_svm.joblib")
    joblib.dump({"kind": "bovw_svm", "svm": clf_bow, "kmeans": kmeans, "classes": CLASSES,
                 "k_bow": K_BOW, "orb_features": 150}, MODELS / "m5_bovw_svm.joblib")

    metrics = {
        "dataset": "COIL-100 (10 classes: obj1..obj10, 72 poses/classe)",
        "split": "angles pairs (train) / impairs (test) - robustesse rotation 3D",
        "n_train": len(train), "n_test": len(test),
        "hog_svm": {**res_hog, "time_s": round(hog_time, 2)},
        "bovw_svm": {**res_bow, "time_s": round(bow_time, 2)},
        "inference_ms_per_image": {
            "hog": round(1000 * hog_time / max(1, len(x_train) + len(x_test)), 3),
            "bovw": round(1000 * bow_time / max(1, len(x_train) + len(x_test)), 3)},
    }
    (OUTPUTS / "m5_metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    print("[OK] Modeles et metriques sauvegardes dans models/ et outputs/.")


if __name__ == "__main__":
    main()
