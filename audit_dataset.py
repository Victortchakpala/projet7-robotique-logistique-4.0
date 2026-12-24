"""
Projet 7 — Robotique Logistique, Navigation AGV & Pick-and-Place 4.0
audit_dataset.py : audit d'integrite des datasets (protocole officiel, Listing 1).

Usage :
    python audit_dataset.py
Genere : dataset_audit_report.json
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"


def verify_and_audit_dataset(dataset_root: str, project_id: int, dataset_name: str) -> dict:
    """
    Audite un dataset de Vision par Ordinateur : verifie l'existence, calcule les
    statistiques de resolution (H, W, C), les types NumPy et l'empreinte SHA-256
    d'echantillons temoins.
    """
    root = Path(dataset_root)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".ppm"}
    video_exts = {".mp4", ".avi", ".mkv", ".mov"}

    image_files = [p for p in root.rglob("*") if p.suffix.lower() in valid_exts]
    video_files = [p for p in root.rglob("*") if p.suffix.lower() in video_exts]
    if len(image_files) == 0 and len(video_files) == 0:
        raise FileNotFoundError(f"[ERREUR CRITIQUE] Aucun media trouve dans {dataset_root}")

    resolutions, means, stds, sha256_samples = [], [], [], []
    # echantillonnage regulier et deterministe sur tout le dataset
    step = max(1, len(image_files) // 50)
    sample_imgs = image_files[::step][: min(50, len(image_files))]
    for idx, img_path in enumerate(sample_imgs):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is not None:
            h, w, c = img.shape
            resolutions.append((w, h, c))
            means.append(float(np.mean(img)))
            stds.append(float(np.std(img)))
            if idx < 5:
                file_hash = hashlib.sha256(img_path.read_bytes()).hexdigest()[:16]
                sha256_samples.append({"file": img_path.name, "sha256_prefix": file_hash})

    report = {
        "project_id": project_id,
        "official_dataset": dataset_name,
        "total_images_verified": len(image_files),
        "total_videos_verified": len(video_files),
        "sample_resolution_WxHxC": resolutions[0] if resolutions else "Video-Only",
        "global_luminance_mean_uint8": round(float(np.mean(means)), 2) if means else 0.0,
        "global_contrast_std_uint8": round(float(np.std(stds)), 2) if stds else 0.0,
        "cryptographic_witnesses": sha256_samples,
    }
    print("=== RAPPORT D'AUDIT OFFICIEL DU DATASET ===")
    print(json.dumps(report, indent=4, ensure_ascii=False))
    return report


def audit_coil100_classes(coil_root: Path, classes: list, angles_per_class: int = 72) -> dict:
    """Verification fine du sous-ensemble COIL-100 utilise au Module 5."""
    available = {}
    for obj in classes:
        files = sorted(coil_root.rglob(f"obj{obj}__*.png"))
        available[f"obj{obj}"] = len(files)
    ok = all(v == angles_per_class for v in available.values())
    return {"classes_expected": len(classes), "angles_per_class": angles_per_class,
            "images_per_class": available, "complete": ok}


def main() -> None:
    report = {"generated_by": "audit_dataset.py", "project": "Projet 7 - Robotique Logistique (M1-M6)"}

    coil = DATASETS / "coil-100"
    tum = DATASETS / "tum_rgbd"
    qr = DATASETS / "qr_synth"

    report["coil100"] = verify_and_audit_dataset(str(coil), 7, "COIL-100 (Columbia Object Image Library)")
    coil_imgs = sorted(coil.rglob("obj*__*.png"))
    report["coil100"]["subset_10_classes"] = audit_coil100_classes(coil, list(range(1, 11)))
    report["coil100"]["total_raw_images"] = len(coil_imgs)

    report["tum_rgbd"] = verify_and_audit_dataset(str(tum), 7, "TUM RGB-D Benchmark freiburg1_desk")

    if qr.exists():
        report["qr_synth"] = verify_and_audit_dataset(str(qr), 7, "Etiquettes QR logistiques (generees cv2.QRCodeEncoder)")
    else:
        print("[AVERTISSEMENT] datasets/qr_synth absent : lancer warehouse_scene.py d'abord.")

    out = ROOT / "dataset_audit_report.json"
    out.write_text(json.dumps(report, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Rapport sauvegarde : {out}")


if __name__ == "__main__":
    main()
