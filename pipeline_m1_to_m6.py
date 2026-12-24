"""
Projet 7 - Robotique Logistique, Navigation AGV & Pick-and-Place 4.0
pipeline_m1_to_m6.py : architecture officielle en 6 briques (M1 -> M6) + profilage ms/FPS.

Chaque trame traverse les 6 modules du cours :
  M1  Fondamentaux, ROI, HSV/YCrCb, histogramme de luminance, entropie de Shannon
  M2  Redressement perspectif des etiquettes, CLAHE, Black-Hat, fermeture (21x7)
  M3  Canny + HoughLinesP (guidage AGV), moments/boite orientee (pose de pince), ORB
  M4  Otsu -> distanceTransform -> connectedComponents -> watershed (Bin-Picking), GrabCut,
      adaptiveThreshold vs Otsu (QR codes)
  M5  HOG + BoVW (ORB + KMeans) + SVM, fenetre glissante + NMS (IoU)
  M6  MOG2 + zone d'exclusion (Tripwire) -> arret d'urgence virtuel, CamShift, PyrLK, Farneback
"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

# --- Parametres de configuration par defaut (surcharges par scene_meta.json) -------
GUIDE_COLORS_HSV = {
    "jaune": ((15, 90, 90), (40, 255, 255)),
    "rouge": ((0, 90, 80), (10, 255, 255)),
    "bleu": ((95, 90, 70), (135, 255, 255)),
}


@dataclass
class ProfilingMetrics:
    """Stocke les temps d'execution (en ms) de chacun des 6 modules du cours."""
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def log_step(self, module_name: str, start_t: float) -> None:
        self.timings_ms[module_name] = round((time.perf_counter() - start_t) * 1000.0, 3)

    @property
    def total_latency_ms(self) -> float:
        return round(sum(self.timings_ms.values()), 3)

    @property
    def effective_fps(self) -> float:
        total = self.total_latency_ms
        return round(1000.0 / total, 1) if total > 0 else 0.0


# =====================================================================================
# Outils geometriques / NMS
# =====================================================================================
def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points : haut-gauche, haut-droite, bas-droite, bas-gauche."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def polygon_mask(shape: Tuple[int, int], polygon: Optional[List]) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if polygon:
        cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
    return mask


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU vectorise entre deux ensembles de boites [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]
    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-6)


def nms_detections(detections: List[Dict[str, Any]], iou_thr: float = 0.3) -> List[Dict[str, Any]]:
    """Suppression des Non-Maxima vectorisee : garde les boites au score le plus haut."""
    if not detections:
        return []
    dets = sorted(detections, key=lambda d: d["score"], reverse=True)
    keep = []
    while dets:
        best = dets.pop(0)
        keep.append(best)
        if not dets:
            break
        best_box = np.array([best["bbox"]], dtype=np.float32)
        boxes = np.array([d["bbox"] for d in dets], dtype=np.float32)
        ious = iou_matrix(best_box, boxes)[0]
        dets = [d for d, iou in zip(dets, ious) if iou < iou_thr]
    return keep


def grasp_pose_from_contour(contour: np.ndarray) -> Dict[str, Any]:
    """Pose de prehension (cx, cy, theta) par moments + boite orientee minAreaRect."""
    m = cv2.moments(contour)
    if abs(m["m00"]) < 1e-6:
        return {}
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    theta = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)          # radians, axe d'inertie principal
    (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(contour)
    box = cv2.boxPoints(((rcx, rcy), (rw, rh), angle))
    return {"cx": float(cx), "cy": float(cy), "theta_rad": float(theta),
            "theta_deg": float(np.degrees(theta)), "box": box.astype(np.float32).tolist(),
            "rect_w": float(rw), "rect_h": float(rh), "rect_angle": float(angle)}


# =====================================================================================
# Pipeline principal
# =====================================================================================
class MasterVisionPipelineM1toM6:
    """Architecture de reference M1-M6 specialisee Projet 7 (logistique/AGV/pick-and-place)."""

    def __init__(self, project_id: int = 7, project_title: str = "Robotique Logistique & Pick-and-Place 4.0",
                 scene_cfg: Optional[dict] = None, models_dir: Path = MODELS):
        self.project_id = project_id
        self.project_title = project_title
        self.cfg = scene_cfg or {}
        # Objets persistants
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=12, detectShadows=False)
        self.bg_learning_rate = 0.001          # apprentissage lent : un operateur immobile reste detecte
        self.prev_gray: Optional[np.ndarray] = None
        self._mog_frames = 0
        self.kernel_bar = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))   # noyau anisotrope codes-barres
        self.qr_detector = cv2.QRCodeDetector()
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        # Modeles M5
        self.hog = cv2.HOGDescriptor(_winSize=(64, 64), _blockSize=(16, 16), _blockStride=(8, 8),
                                     _cellSize=(8, 8), _nbins=9)
        self.hog_model = None
        self.bovw_model = None
        try:
            self.hog_model = joblib.load(models_dir / "m5_hog_svm.joblib")
            self.bovw_model = joblib.load(models_dir / "m5_bovw_svm.joblib")
        except Exception as exc:  # modeles non entraines
            print(f"[M5] Modeles non charges ({exc}). Lancer train_eval_m5.py.")
        # Etat interne M6
        self.track_pts: Optional[np.ndarray] = None
        self.camshift_window: Optional[Tuple[int, int, int, int]] = None
        self.frame_idx = 0

    # ---------------------------------------------------------------------------------
    # MODULE 1 : Fondamentaux, ROI, couleurs, histogramme & entropie
    # ---------------------------------------------------------------------------------
    def step_m1_color_and_histograms(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        hist_lum = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        p = hist_lum / max(1.0, hist_lum.sum())
        nz = p[p > 0]
        entropy = float(-(nz * np.log2(nz)).sum())                              # entropie de Shannon (bits)
        p5, p50, p95 = np.percentile(gray, [5, 50, 95])

        # Segmentation des bandes de guidage colorees (AGV) en HSV + YCrCb
        masks = {}
        for name, (lo, hi) in GUIDE_COLORS_HSV.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            if name == "rouge":                                                  # double borne teinte
                m2 = cv2.inRange(hsv, np.array((170, 90, 80), np.uint8), np.array((180, 255, 255), np.uint8))
                m = cv2.bitwise_or(m, m2)
            masks[name] = m
        guide_mask = cv2.bitwise_or(masks["jaune"], cv2.bitwise_or(masks["rouge"], masks["bleu"]))
        guide_roi = self.cfg.get("guide_roi")
        if guide_roi:
            guide_mask = cv2.bitwise_and(guide_mask, polygon_mask(gray.shape, guide_roi))
        # Carte de saturation YCrCb (Cr eleve = rouge/jaune, utile sous neon)
        cr = ycrcb[:, :, 1]
        return {"gray": gray, "hsv": hsv, "ycrcb": ycrcb, "hist_lum": hist_lum,
                "luminance_percentiles": (float(p5), float(p50), float(p95)),
                "entropy_bits": round(entropy, 3), "guide_masks": masks, "guide_mask": guide_mask,
                "exposure_quality": "bonne" if 2.0 < entropy < 7.5 else "a corriger (auto-exposition)"}

    # ---------------------------------------------------------------------------------
    # MODULE 2 : Pretraitement, CLAHE, Black-Hat, fermeture anisotrope, redressement
    # ---------------------------------------------------------------------------------
    def step_m2_preprocessing_and_morphology(self, frame_bgr: np.ndarray, m1_data: Dict[str, Any]) -> Dict[str, Any]:
        l_chan = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        l_clahe = self.clahe.apply(l_chan)
        gray = m1_data["gray"]
        # Black-Hat : fait ressortir les structures sombres fines (barres de codes-barres) sur fond clair
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self.kernel_bar)
        closed = cv2.morphologyEx(blackhat, cv2.MORPH_CLOSE, self.kernel_bar)
        _, barcode_blob = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        barcode_blob = cv2.morphologyEx(barcode_blob, cv2.MORPH_OPEN,
                                        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
        return {"enhanced_gray": l_clahe, "blackhat": blackhat, "closed": closed, "barcode_blob": barcode_blob}

    def rectify_label(self, frame_bgr: np.ndarray, quad: np.ndarray, out_size: int = 240) -> np.ndarray:
        """Redressement perspectif d'une etiquette/QR vu en oblique (INTER_CUBIC)."""
        src = order_quad_points(quad)
        dst = np.array([[0, 0], [out_size - 1, 0], [out_size - 1, out_size - 1], [0, out_size - 1]], np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame_bgr, H, (out_size, out_size), flags=cv2.INTER_CUBIC)

    # ---------------------------------------------------------------------------------
    # MODULE 3 : Canny, Hough, contours/moments, ORB, QR
    # ---------------------------------------------------------------------------------
    def step_m3_features_and_geometry(self, frame_bgr: np.ndarray, m1_data: Dict[str, Any],
                                      m2_data: Dict[str, Any]) -> Dict[str, Any]:
        enhanced = m2_data["enhanced_gray"]
        edges = cv2.Canny(cv2.GaussianBlur(enhanced, (5, 5), 0), 50, 150)

        # --- Guidage AGV : lignes de guidage par HoughLinesP sur le masque colore ---
        guide_mask = m1_data["guide_mask"]
        g_edges = cv2.Canny(guide_mask, 50, 150)
        lines = cv2.HoughLinesP(g_edges, 1, np.pi / 180, threshold=25, minLineLength=25, maxLineGap=15)
        segments = []
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0]:
                if abs(y2 - y1) < 8 and abs(x2 - x1) < 12:
                    continue
                ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                segments.append({"p1": (int(x1), int(y1)), "p2": (int(x2), int(y2)), "angle_deg": round(ang, 1)})
        segments = sorted(segments, key=lambda s: -(abs(s["p2"][1] - s["p1"][1])))[:12]

        # Etreinte laterale et cap : ajustement polynomial x(y) sur la bande de guidage
        ys, xs = np.nonzero(guide_mask)
        delta_x, delta_psi, centerline = 0.0, 0.0, []
        if len(xs) > 50:
            h, w = guide_mask.shape
            y_ref = float(self.cfg.get("agv_ref_y", int(h * 0.82)))
            coef = np.polyfit(ys, xs, 1)                     # x = a*y + b
            a, b = coef
            hough_ref_x = a * y_ref + b
            delta_x = float(hough_ref_x - self.cfg.get("lane_center_x", w / 2.0))
            delta_psi = float(np.degrees(np.arctan(a)))        # derive de cap
            for y in range(int(h * 0.35), h, max(1, h // 60)):
                band = xs[(ys >= y - 2) & (ys <= y + 2)]
                if len(band) > 3:
                    centerline.append((float(np.median(band)), float(y)))

        # --- Points cles ORB (odometrie visuelle / recalage) ---
        kp, desc = self.orb.detectAndCompute(enhanced, None)

        # --- Contours des bandes de guidage ---
        contours, _ = cv2.findContours(guide_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

        # --- Detection & decodage des QR codes (ROI convoyeur pour limiter le fouillis) ---
        qr = {"payload": None, "quad": None, "rectified": None, "raw_decoded": False}
        qr_roi = self.cfg.get("qr_roi")
        ox, oy = 0, 0
        search = frame_bgr
        if qr_roi:
            rx, ry, rw, rh = qr_roi
            search = frame_bgr[ry:ry + rh, rx:rx + rw]
            ox, oy = rx, ry
        try:
            if self.cfg.get("disable_qr"):
                raise cv2.error("QR desactive pour cette sequence")
            ok, decoded, points, _ = self.qr_detector.detectAndDecodeMulti(search)
            if ok and points is not None:
                for txt, quad in zip(decoded, points):
                    if txt:
                        q = np.asarray(quad, np.float32).reshape(4, 2) + np.array([ox, oy], np.float32)
                        qr.update({"payload": txt, "quad": q, "raw_decoded": True})
                        break
            if qr["quad"] is None:
                txt, points, _ = self.qr_detector.detectAndDecode(search)
                if points is not None:
                    q = np.asarray(points, np.float32).reshape(4, 2) + np.array([ox, oy], np.float32)
                    qr["quad"] = q
                    if txt:
                        qr.update({"payload": txt, "raw_decoded": True})
        except cv2.error:
            pass
        if qr["quad"] is not None:
            qr["rectified"] = self.rectify_label(frame_bgr, qr["quad"])
        return {"edges": edges, "segments": segments, "delta_x": round(delta_x, 2),
                "delta_psi_deg": round(delta_psi, 2), "centerline": centerline,
                "kp": kp, "desc": desc, "guide_contours": contours, "qr": qr}

    # ---------------------------------------------------------------------------------
    # MODULE 4 : Segmentation avancee
    # ---------------------------------------------------------------------------------
    @staticmethod
    def _pad_quiet(im: np.ndarray, n: int = 40) -> np.ndarray:
        """Ajoute une marge blanche (zone silencieuse) autour du QR redresse avant decodage."""
        val = (255, 255, 255) if im.ndim == 3 else 255
        return cv2.copyMakeBorder(im, n, n, n, n, cv2.BORDER_CONSTANT, value=val)

    def binarize_qr(self, qr_bgr: np.ndarray) -> Dict[str, Any]:
        """Compare seuillage global d'Otsu et seuillage adaptatif sur un QR redresse."""
        gray = cv2.cvtColor(qr_bgr, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 101, 9)
        res = {"otsu": otsu, "adaptive": adapt, "gray": gray,
               "decode_rectified": None, "decode_otsu": None, "decode_adaptive": None}
        for name, im in (("decode_rectified", qr_bgr), ("decode_otsu", cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)),
                         ("decode_adaptive", cv2.cvtColor(adapt, cv2.COLOR_GRAY2BGR))):
            try:
                txt, _, _ = self.qr_detector.detectAndDecode(self._pad_quiet(im))
            except cv2.error:
                txt = ""
            res[name] = txt or None
        return res

    def step_m4_advanced_segmentation(self, frame_bgr: np.ndarray, m1_data: Dict[str, Any],
                                      m3_data: Dict[str, Any]) -> Dict[str, Any]:
        gray = m1_data["gray"]
        bin_poly = self.cfg.get("bin_polygon")
        res: Dict[str, Any] = {"instances": [], "instances_masks": [], "ccl": None, "grabcut_mask": None}

        # ---------- QR : adaptiveThreshold vs Otsu ----------
        qr = m3_data["qr"]
        if qr.get("rectified") is not None:
            res["qr_binarization"] = self.binarize_qr(qr["rectified"])

        if not bin_poly:
            return res
        h, w = gray.shape
        # masque du bac erode : elimine le rebord clair du bac (bruit de seuillage)
        bin_mask = cv2.erode(polygon_mask(gray.shape, bin_poly), np.ones((11, 11), np.uint8))
        x, y, bw, bh = cv2.boundingRect(np.array(bin_poly, np.int32))
        crop_gray = gray[y:y + bh, x:x + bw].copy()
        crop_mask = bin_mask[y:y + bh, x:x + bw]
        crop_gray[crop_mask == 0] = 0
        # 1) Otsu
        _, otsu = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu = cv2.bitwise_and(otsu, crop_mask)
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        # 2) Distance transform + composantes connexes
        dist = cv2.distanceTransform(otsu, cv2.DIST_L2, 5)
        dist_s = cv2.GaussianBlur(dist, (9, 9), 0)
        n_cc, labels_cc, stats_cc, cent_cc = cv2.connectedComponentsWithStats(otsu)
        # 3) Marqueurs = coeurs des objets (distance > 45 % du maximum) -> un marqueur par instance
        sure_fg = np.uint8(dist_s > max(4.0, 0.45 * dist_s.max())) * 255
        n_seeds, seed_labels = cv2.connectedComponents(sure_fg)
        markers = seed_labels.astype(np.int32)             # 0 = inconnu, 1..N-1 = marqueurs (graines)
        crop_color = frame_bgr[y:y + bh, x:x + bw].copy()
        ws = cv2.watershed(crop_color, markers)
        instances = []
        for lab in range(1, n_seeds):
            mask = np.uint8((ws == lab) & (otsu > 0)) * 255
            area = int(cv2.countNonZero(mask))
            if area < 120:
                continue
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(cnt) < 100:
                continue
            pose = grasp_pose_from_contour(cnt)
            pose["cx"] += x                              # passage des coordonnees du crop aux coordonnees image
            pose["cy"] += y
            pose["box"] = (np.array(pose["box"], np.float32) + np.array([x, y], np.float32)).tolist()
            full_mask = np.zeros((h, w), np.uint8)
            full_mask[y:y + bh, x:x + bw] = mask
            pose["area"] = area
            pose["mask"] = full_mask
            pose["contour"] = cnt + np.array([[[x, y]]], np.int32)
            instances.append(pose)
        # 4) Objet prioritaire : plus grande surface -> GrabCut (sur crops locaux) pour detourage fin
        if instances:
            prio = max(instances, key=lambda d: d["area"])
            gx, gy, gw, gh = cv2.boundingRect(prio["contour"])
            pad = 10
            rx, ry = max(0, gx - pad), max(0, gy - pad)
            rx2, ry2 = min(w, gx + gw + pad), min(h, gy + gh + pad)
            gc_mask = np.full((h, w), cv2.GC_BGD, np.uint8)
            gc_mask[y:y + bh, x:x + bw] = np.where(otsu > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
            gc_mask[y:y + bh, x:x + bw][cv2.erode(otsu, np.ones((5, 5), np.uint8)) > 0] = cv2.GC_FGD
            roi_img = np.ascontiguousarray(frame_bgr[ry:ry2, rx:rx2])
            roi_mask = np.ascontiguousarray(gc_mask[ry:ry2, rx:rx2])
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(roi_img, roi_mask, None, bgd, fgd, 2, cv2.GC_INIT_WITH_MASK)
                gc = np.zeros((h, w), np.uint8)
                gc[ry:ry2, rx:rx2] = np.where((roi_mask == cv2.GC_FGD) | (roi_mask == cv2.GC_PR_FGD), 255, 0)
                res["grabcut_mask"] = gc
                res["grabcut_bbox"] = (int(rx), int(ry), int(rx2 - rx), int(ry2 - ry))
            except cv2.error:
                pass
        res.update({
            "instances": instances, "n_instances": len(instances),
            "bin_crop_bbox": (x, y, bw, bh),
            "bin_otsu": otsu, "bin_dist": dist, "bin_watershed": ws, "bin_ccl": (n_cc, labels_cc, stats_cc),
            "qr_binarization": res.get("qr_binarization"),
        })
        return res

    # ---------------------------------------------------------------------------------
    # MODULE 5 : HOG, BoVW, SVM, fenetre glissante + NMS
    # ---------------------------------------------------------------------------------
    def _hog_feat(self, img_bgr: np.ndarray) -> np.ndarray:
        img64 = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img64, cv2.COLOR_BGR2GRAY)
        return self.hog.compute(gray).ravel().astype(np.float32)

    def _bovw_feat(self, img_bgr: np.ndarray, model: dict) -> np.ndarray:
        img128 = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        gray = cv2.createCLAHE(2.0, (4, 4)).apply(cv2.cvtColor(img128, cv2.COLOR_BGR2GRAY))
        orb = cv2.ORB_create(nfeatures=int(model.get("orb_features", 150)))
        _, des = orb.detectAndCompute(gray, None)
        img64 = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        k = int(model.get("k_bow", 64))
        hist = np.zeros(k, np.float32)
        if des is not None and len(des):
            words = model["kmeans"].predict(des.astype(np.float32))
            np.add.at(hist, words, 1)
        hist /= (np.linalg.norm(hist) + 1e-6)
        hsv = cv2.cvtColor(img64, cv2.COLOR_BGR2HSV)
        ch = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
        ch = (ch / (ch.sum() + 1e-6)).astype(np.float32)
        ch /= (np.linalg.norm(ch) + 1e-6)
        return np.concatenate([hist, ch]).astype(np.float32)

    @staticmethod
    def _scores_to_conf(scores: np.ndarray) -> np.ndarray:
        z = scores - scores.max()
        e = np.exp(z)
        return e / e.sum()

    def sliding_window_detect(self, frame_bgr: np.ndarray, polygon: List, stride: int = 24,
                              min_score: float = 0.15) -> List[Dict[str, Any]]:
        """Detection par fenetre glissante HOG+SVM dans une ROI, puis NMS (IoU)."""
        if self.hog_model is None:
            return []
        classes = list(self.hog_model["classes"])
        x, y, bw, bh = cv2.boundingRect(np.array(polygon, np.int32))
        win, dets = 64, []
        for wy in range(y, y + bh - win + 1, stride):
            for wx in range(x, x + bw - win + 1, stride):
                patch = frame_bgr[wy:wy + win, wx:wx + win]
                if patch.std() < 12:
                    continue
                scores = self.hog_model["svm"].decision_function(self._hog_feat(patch)[None, :])[0]
                score = float(np.max(scores))
                if score > min_score:
                    dets.append({"bbox": [wx, wy, wx + win, wy + win], "score": score,
                                 "class": int(classes[int(np.argmax(scores))]), "source": "sliding_window"})
        return nms_detections(dets, iou_thr=0.3)

    def step_m5_recognition_and_ml(self, frame_bgr: np.ndarray, m4_data: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"detections": [], "nms": [], "priority": None}
        instances = m4_data.get("instances", [])
        if self.hog_model is not None:
            svm = self.hog_model["svm"]
            classes = list(self.hog_model["classes"])
        else:
            svm, classes = None, []
        crops = []
        for i, inst in enumerate(instances):
            x, y, w, h = cv2.boundingRect(inst["contour"])
            pad = 4
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(frame_bgr.shape[1], x + w + pad), min(frame_bgr.shape[0], y + h + pad)
            patch = frame_bgr[y0:y1, x0:x1].copy()
            # masque plein (enveloppe convexe du contour) : bouche les trous de seuillage
            m = np.zeros(patch.shape[:2], np.uint8)
            hull = cv2.convexHull(inst["contour"] - np.array([[[x0, y0]]], np.int32))
            cv2.drawContours(m, [hull], -1, 255, -1)
            patch_masked = cv2.bitwise_and(patch, patch, mask=m)
            rec = {"instance": i, "crop_bbox": [int(x0), int(y0), int(x1), int(y1)],
                   "class_hog": None, "conf_hog": None, "class_bovw": None, "conf_bovw": None,
                   "area": inst["area"]}
            if svm is not None:
                scores = svm.decision_function(self._hog_feat(patch_masked)[None, :])[0]
                conf = self._scores_to_conf(np.asarray(scores, dtype=np.float64))
                rec["class_hog"] = int(classes[int(np.argmax(scores))])
                rec["conf_hog"] = round(float(conf.max()), 4)
                rec["scores_hog"] = [round(float(c), 4) for c in conf]
            if self.bovw_model is not None:
                bm = self.bovw_model
                bclasses = list(bm["classes"])
                bscores = bm["svm"].decision_function(self._bovw_feat(patch_masked, bm)[None, :])[0]
                bconf = self._scores_to_conf(np.asarray(bscores, dtype=np.float64))
                rec["class_bovw"] = int(bclasses[int(np.argmax(bscores))])
                rec["conf_bovw"] = round(float(bconf.max()), 4)
            if rec["conf_hog"] is not None:
                rec["score"] = rec["conf_hog"] * rec["area"] ** 0.5
                rec["bbox"] = rec["crop_bbox"]
            crops.append({"patch": patch, "mask": m, "rec": rec})
            inst["recognition"] = rec
            out["detections"].append(rec)
        # NMS sur les detections (IoU) + priorisation de la saisie
        nms_input = [d for d in out["detections"] if "bbox" in d]
        out["nms"] = nms_detections(nms_input, iou_thr=0.3)
        if out["nms"]:
            out["priority"] = max(out["nms"], key=lambda d: d["score"])["instance"]
        # Fenetre glissante + NMS dans le bac
        bin_poly = self.cfg.get("bin_polygon")
        if bin_poly and self.cfg.get("enable_sliding_window", True):
            out["sliding_window"] = self.sliding_window_detect(frame_bgr, bin_poly, stride=24)
        else:
            out["sliding_window"] = []
        out["crops"] = crops
        return out

    # ---------------------------------------------------------------------------------
    # MODULE 6 : MOG2, Tripwire, CamShift, PyrLK, Farneback
    # ---------------------------------------------------------------------------------
    def step_m6_video_tracking_and_flow(self, frame_bgr: np.ndarray, m1_data: Dict[str, Any]) -> Dict[str, Any]:
        gray = m1_data["gray"]
        lr = -1 if self._mog_frames == 0 else self.bg_learning_rate
        self._mog_frames += 1
        fg_raw = self.bg_subtractor.apply(frame_bgr, learningRate=lr)
        _, fg = cv2.threshold(fg_raw, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        if self.frame_idx <= 12:                   # periode d'initialisation du modele de fond
            fg[:] = 0

        # --- Barriere de securite virtuelle (zone d'exclusion / Tripwire) ---
        zone_poly = self.cfg.get("safety_zone")
        intruder_px, emergency = 0, False
        if zone_poly:
            zone = polygon_mask(gray.shape, zone_poly)
            intruder_px = int(cv2.countNonZero(cv2.bitwise_and(fg, zone)))
            emergency = intruder_px > int(self.cfg.get("safety_min_px", 400))

        # --- Suivi de coins par flot optique pyramidal de Lucas-Kanade ---
        lk = {"prev": [], "next": []}
        if self.prev_gray is not None:
            if self.track_pts is None or len(self.track_pts) < 10:
                self.track_pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=60, qualityLevel=0.01,
                                                         minDistance=14, blockSize=5)
            if self.track_pts is not None:
                nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.track_pts, None,
                                                          winSize=(15, 15), maxLevel=2)
                good = status.ravel() == 1
                if good.sum() > 0:
                    lk = {"prev": self.track_pts[good].reshape(-1, 2), "next": nxt[good].reshape(-1, 2)}
                    self.track_pts = nxt[good].reshape(-1, 1, 2)
                else:
                    self.track_pts = None
        # --- CamShift sur la zone des colis (histogramme de teinte) ---
        cs = None
        init = self.cfg.get("camshift_init")
        if init:
            if self.camshift_window is None:
                self.camshift_window = tuple(init)
            hsv = m1_data["hsv"]
            if not hasattr(self, "_cs_roi_hist"):
                x, y, w, h = self.camshift_window
                roi = hsv[y:y + h, x:x + w]
                self._cs_roi_hist = cv2.calcHist([roi], [0], None, [32], [0, 180])
                cv2.normalize(self._cs_roi_hist, self._cs_roi_hist, 0, 255, cv2.NORM_MINMAX)
                self._cs_term = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
            bp = cv2.calcBackProject([hsv], [0], self._cs_roi_hist, [0, 180], 1)
            self.camshift_window, _ = cv2.CamShift(bp, self.camshift_window, self._cs_term)
            (csx, csy), (csw, csh), csa = self.camshift_window
            cs = {"window": [int(csx), int(csy), int(csw), int(csh)], "angle_deg": round(float(csa), 1)}
            self.camshift_window = (int(csx), int(csy), max(8, int(csw)), max(8, int(csh)))
        # --- Flot dense de Farneback (odometrie visuelle) ---
        flow_stats = {"mean_dx": 0.0, "mean_dy": 0.0, "mean_magnitude": 0.0}
        flow_arrows = []
        flow_vis = None
        if self.prev_gray is not None:
            small_prev = cv2.resize(self.prev_gray, (gray.shape[1] // 2, gray.shape[0] // 2))
            small_cur = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2))
            flow = cv2.calcOpticalFlowFarneback(small_prev, small_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_stats = {"mean_dx": round(float(flow[..., 0].mean()), 3),
                          "mean_dy": round(float(flow[..., 1].mean()), 3),
                          "mean_magnitude": round(float(mag.mean()), 3)}
            flow_vis = np.zeros((*flow.shape[:2], 3), np.uint8)
            flow_vis[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
            flow_vis[..., 1] = 255
            flow_vis[..., 2] = np.clip(mag * 25, 0, 255).astype(np.uint8)
            flow_vis = cv2.cvtColor(flow_vis, cv2.COLOR_HSV2BGR)
            # quelques fleches echantillonnees pour la visualisation 3D
            hh, ww = flow.shape[:2]
            for sy in range(4, hh, max(1, hh // 6)):
                for sx in range(4, ww, max(1, ww // 8)):
                    flow_arrows.append({"x": int(sx * 2), "y": int(sy * 2),
                                        "dx": round(float(flow[sy, sx, 0] * 2), 2),
                                        "dy": round(float(flow[sy, sx, 1] * 2), 2)})
        self.prev_gray = gray.copy()
        self.prev_frame_color = frame_bgr.copy()
        return {"fg_mask": fg, "intruder_px": intruder_px, "emergency_stop": bool(emergency),
                "optical_flow": lk, "camshift": cs, "flow_stats": flow_stats,
                "flow_vis": flow_vis, "flow_arrows": flow_arrows}

    # ---------------------------------------------------------------------------------
    # EXECUTION GLOBALE AVEC PROFILAGE TEMPOREL PAR MODULE
    # ---------------------------------------------------------------------------------
    def process_frame(self, frame_bgr: np.ndarray, frame_idx: Optional[int] = None) -> Tuple[Dict[str, Any], ProfilingMetrics]:
        metrics = ProfilingMetrics()
        self.frame_idx = frame_idx if frame_idx is not None else self.frame_idx + 1
        t0 = time.perf_counter()
        res_m1 = self.step_m1_color_and_histograms(frame_bgr)
        metrics.log_step("M1", t0)
        t0 = time.perf_counter()
        res_m2 = self.step_m2_preprocessing_and_morphology(frame_bgr, res_m1)
        metrics.log_step("M2", t0)
        t0 = time.perf_counter()
        res_m3 = self.step_m3_features_and_geometry(frame_bgr, res_m1, res_m2)
        metrics.log_step("M3", t0)
        t0 = time.perf_counter()
        res_m4 = self.step_m4_advanced_segmentation(frame_bgr, res_m1, res_m3)
        metrics.log_step("M4", t0)
        t0 = time.perf_counter()
        res_m5 = self.step_m5_recognition_and_ml(frame_bgr, res_m4)
        metrics.log_step("M5", t0)
        t0 = time.perf_counter()
        res_m6 = self.step_m6_video_tracking_and_flow(frame_bgr, res_m1)
        metrics.log_step("M6", t0)
        outputs = {"M1": res_m1, "M2": res_m2, "M3": res_m3, "M4": res_m4, "M5": res_m5, "M6": res_m6}
        return outputs, metrics

    def reset_video_state(self) -> None:
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=12, detectShadows=False)
        self._mog_frames = 0
        self.prev_gray = None
        self.track_pts = None
        self.camshift_window = None
        if hasattr(self, "_cs_roi_hist"):
            del self._cs_roi_hist
