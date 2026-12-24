"""
Projet 7 - Generateur de la scene logistique synthetique (demonstrateur HUD + visualisation 3D).

La scene simule la camera frontale d'un AGV dans une cellule logistique :
  - bande de guidage jaune au sol (M1/M3 : suivi de voie, erreur laterale/cap) ;
  - convoyeur avec 2 colis portant une etiquette QR logistique en perspective (M2/M3/M4) ;
  - bac de tri (Bin-Picking) avec 3 objets COIL-100 en contact (M4/M5) ;
  - zone d'exclusion avec intrusion d'un operateur (M6 : MOG2 + Tripwire).

Sorties :
  datasets/warehouse_demo/frames/frame_XXXX.png   (300 trames, 640x400, 15 FPS)
  datasets/warehouse_demo/scene_meta.json         (geometrie, verite terrain, poses)
  datasets/qr_synth/qr_XX.png + ground_truth.json (jeu d'etiquettes QR pour l'evaluation M4)

Usage :
  python warehouse_scene.py
"""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
COIL = DATASETS / "coil-100"
SCENE_DIR = DATASETS / "warehouse_demo"
FRAMES_DIR = SCENE_DIR / "frames"
QR_DIR = DATASETS / "qr_synth"

W, H, N_FRAMES, FPS = 640, 400, 300, 15

# Objets COIL-100 utilises dans le bac de tri (identiques aux classes du Module 5)
BIN_OBJECTS = [
    {"class": 2, "center": [84, 342], "size": 62, "angle": 12.0},     # pomme verte
    {"class": 4, "center": [150, 346], "size": 62, "angle": -20.0},   # tomate
    {"class": 7, "center": [214, 342], "size": 62, "angle": 28.0},    # canette Arizona
]
QR_PAYLOADS = ["COLIS-042", "COLIS-107"]

BIN_POLYGON = [[24, 292], [256, 292], [244, 394], [36, 394]]
GUIDE_ROI = [[220, 150], [430, 150], [470, 400], [170, 400]]
SAFETY_ZONE = [[408, 300], [628, 300], [640, 398], [378, 398]]
CONVEYOR_Y0, CONVEYOR_Y1 = 210, 292
OPERATOR_FRAMES = (118, 258)


def qr_image(payload: str, module_px: int = 5, quiet: int = 2) -> np.ndarray:
    """Encode un QR logistique avec cv2.QRCodeEncoder (sans dependance externe)."""
    enc = cv2.QRCodeEncoder_create()
    qr = enc.encode(payload).astype(np.uint8)
    if qr.max() <= 1:
        qr = qr * 255
    qr = cv2.resize(qr, (qr.shape[1] * module_px, qr.shape[0] * module_px), interpolation=cv2.INTER_NEAREST)
    q = quiet * module_px
    return cv2.copyMakeBorder(qr, q, q, q, q, cv2.BORDER_CONSTANT, value=255)


def load_coil_rgba(obj: int, angle_deg: float = 0.0, size: int = 64, pose: int = 0):
    """Charge une image COIL-100, extrait son masque (fond noir) et applique rotation + echelle."""
    path = next(COIL.rglob(f"obj{obj}__{pose}.png"), None)
    if path is None:
        path = next(COIL.rglob(f"obj{obj}__*.png"))
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.uint8(gray > 45) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask[:] = 0
    cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    # recadre sur la boite englobante puis met a l'echelle
    x, y, w, h = cv2.boundingRect(mask)
    img, mask = img[y:y + h, x:x + w], mask[y:y + h, x:x + w]
    scale = size / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    # rotation autour du centre sur un canevas carre
    S = size + 12
    img_c = np.zeros((S, S, 3), np.uint8)
    mask_c = np.zeros((S, S), np.uint8)
    ox, oy = (S - nw) // 2, (S - nh) // 2
    img_c[oy:oy + nh, ox:ox + nw] = img
    mask_c[oy:oy + nh, ox:ox + nw] = mask
    R = cv2.getRotationMatrix2D((S / 2, S / 2), angle_deg, 1.0)
    img_r = cv2.warpAffine(img_c, R, (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask_r = cv2.warpAffine(mask_c, R, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
    return img_r, mask_r


def paste_rgba(canvas: np.ndarray, img: np.ndarray, mask: np.ndarray, center):
    S = img.shape[0]
    x0, y0 = int(center[0] - S / 2), int(center[1] - S / 2)
    x1, y1 = x0 + S, y0 + S
    roi = canvas[y0:y1, x0:x1]
    m = (mask > 0)[..., None]
    canvas[y0:y1, x0:x1] = np.where(m, img, roi)


def build_static_background() -> np.ndarray:
    bg = np.zeros((H, W, 3), np.uint8)
    # --- Mur d'entrepot ---
    for y in range(150):
        t = y / 150.0
        bg[y, :] = (int(30 + 20 * t), int(34 + 22 * t), int(46 + 26 * t))
    # etageres (structures statiques)
    for sx in (30, 540):
        cv2.rectangle(bg, (sx, 18), (sx + 70, 150), (38, 42, 54), -1)
        cv2.rectangle(bg, (sx, 18), (sx + 70, 150), (70, 76, 92), 2)
        for r in range(3):
            y0 = 26 + r * 40
            for c in range(4):
                col = [(60, 120, 170), (70, 150, 120), (150, 120, 70), (80, 90, 160)][(r + c) % 4]
                cv2.rectangle(bg, (sx + 5 + c * 16, y0), (sx + 17 + c * 16, y0 + 28), col, -1)
    cv2.putText(bg, "ENTREPOT LOGISTIQUE 4.0 - CELLULE AGV 7", (150, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 165, 180), 1, cv2.LINE_AA)
    # --- Sol ---
    for y in range(150, H):
        t = (y - 150) / (H - 150)
        v = int(78 + 46 * t)
        bg[y, :] = (v, v, v + 6)
    for k in range(1, 7):
        y = int(150 + (H - 150) * (k / 7.0) ** 1.6)
        cv2.line(bg, (0, y), (W, y), (62, 62, 68), 1)
    # --- Convoyeur (bande + rouleaux) ---
    cv2.rectangle(bg, (0, CONVEYOR_Y0), (W, CONVEYOR_Y1), (48, 48, 56), -1)
    for x in range(0, W, 26):
        cv2.line(bg, (x, CONVEYOR_Y0), (x, CONVEYOR_Y1), (66, 66, 76), 1)
    cv2.rectangle(bg, (0, CONVEYOR_Y0 - 5), (W, CONVEYOR_Y0), (120, 125, 140), -1)
    cv2.rectangle(bg, (0, CONVEYOR_Y1), (W, CONVEYOR_Y1 + 5), (90, 95, 110), -1)
    cv2.putText(bg, "CONVOYEUR", (12, CONVEYOR_Y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 180, 195), 1, cv2.LINE_AA)
    # --- Bac de tri (Bin-Picking) ---
    cv2.fillPoly(bg, [np.array(BIN_POLYGON, np.int32)], (24, 24, 28))
    cv2.polylines(bg, [np.array(BIN_POLYGON, np.int32)], True, (95, 95, 108), 3)
    cv2.putText(bg, "BAC DE TRI (BIN-PICKING)", (38, 288), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 185, 198), 1, cv2.LINE_AA)
    # --- Zone d'exclusion (peinte au sol) ---
    zone = np.array(SAFETY_ZONE, np.int32)
    overlay = bg.copy()
    cv2.fillPoly(overlay, [zone], (40, 40, 190))
    bg = cv2.addWeighted(overlay, 0.30, bg, 0.70, 0)
    hatch = bg.copy()
    for i in range(-12, 16):
        p1 = (395 + i * 22, 300)
        p2 = (360 + i * 22, 398)
        cv2.line(hatch, p1, p2, (70, 70, 215), 2)
    zmask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(zmask, [zone], 255)
    bg = np.where(zmask[..., None] > 0, hatch, bg)      # hachures limitees strictement a la zone
    cv2.polylines(bg, [zone], True, (60, 60, 240), 3)
    cv2.putText(bg, "ZONE D'EXCLUSION - ARRET D'URGENCE", (392, 296), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (90, 110, 255), 1, cv2.LINE_AA)
    cv2.putText(bg, "SORTIE", (598, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 220, 160), 1, cv2.LINE_AA)
    return bg


def guide_band_x(y: float, lateral_px: float) -> float:
    """Centre de la bande de guidage a l'ordonnee y (perspective + derive laterale)."""
    t = np.clip((y - 150.0) / (H - 150.0), 0.0, 1.0)
    base = 316.0 + t * 6.0                         # bande legerement inclinee
    return base + lateral_px * (t ** 1.25)


def draw_guide_band(frame: np.ndarray, lateral_px: float) -> np.ndarray:
    left, right = [], []
    for y in range(152, H):
        t = (y - 150.0) / (H - 150.0)
        half = 2.5 + 52.0 * t
        xc = guide_band_x(y, lateral_px)
        left.append((int(xc - half), y))
        right.append((int(xc + half), y))
    poly = np.array(left + right[::-1], np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly], (0, 205, 250))
    frame[:] = cv2.addWeighted(overlay, 0.92, frame, 0.08, 0)
    cv2.polylines(frame, [poly], True, (0, 160, 200), 1, cv2.LINE_AA)
    return frame


def draw_operator(frame: np.ndarray, cx: int, feet_y: int = 352) -> None:
    """Silhouette d'operateur (gilet orange + casque) pour le test MOG2 / Tripwire."""
    col = (58, 44, 34)
    cv2.rectangle(frame, (cx - 9, feet_y - 34), (cx - 2, feet_y), col, -1)      # jambe gauche
    cv2.rectangle(frame, (cx + 2, feet_y - 34), (cx + 9, feet_y), col, -1)      # jambe droite
    cv2.rectangle(frame, (cx - 13, feet_y - 72), (cx + 13, feet_y - 32), col, -1)  # torse
    cv2.rectangle(frame, (cx - 11, feet_y - 66), (cx + 11, feet_y - 42), (0, 140, 255), -1)  # gilet
    cv2.rectangle(frame, (cx - 21, feet_y - 70), (cx - 13, feet_y - 40), col, -1)  # bras gauche
    cv2.rectangle(frame, (cx + 13, feet_y - 70), (cx + 21, feet_y - 40), col, -1)  # bras droit
    cv2.circle(frame, (cx, feet_y - 82), 10, (150, 120, 95), -1)               # tete
    cv2.ellipse(frame, (cx, feet_y - 88), (13, 8), 0, 180, 360, (0, 215, 240), -1)  # casque
    cv2.rectangle(frame, (cx, feet_y - 92), (cx, feet_y - 82), (0, 200, 220), 2)


def operator_x(frame_idx: int):
    """Position horizontale de l'operateur (None si absent)."""
    f0, f1 = OPERATOR_FRAMES
    if frame_idx < f0 or frame_idx > f1:
        return None
    if frame_idx < f0 + 32:
        return int(680 + (520 - 680) * ((frame_idx - f0) / 32.0))
    if frame_idx <= f1 - 32:
        return 520
    return int(520 + (700 - 520) * ((frame_idx - (f1 - 32)) / 32.0))


def carton_layout(frame_idx: int):
    """Positions et quads des colis sur le convoyeur a la trame donnee."""
    items = []
    for i, payload in enumerate(QR_PAYLOADS):
        x = ((frame_idx * 2.2 + i * 360 + 40) % 900) - 150
        left, right = x, x + 118
        top_tl, top_tr = (x + 8, 216), (x + 110, 216)
        bl, br = (left, 288), (right, 288)
        qr_size = 66
        qx0, qy0 = x + 26, 226

        def bilin(u, v):
            tl, tr, brp, blp = np.array(top_tl, float), np.array(top_tr, float), np.array(br, float), np.array(bl, float)
            return (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * brp + (1 - u) * v * blp

        qr_quad = np.array([bilin(0.22, 0.14), bilin(0.78, 0.14), bilin(0.78, 0.88), bilin(0.22, 0.88)], np.float32)
        items.append({"payload": payload, "x": x, "box_quad": np.array([top_tl, top_tr, br, bl], np.float32),
                      "qr_quad": qr_quad, "qr_px": qr_size})
    return items


def render_frame(frame_idx: int, bg: np.ndarray, sprites: list, qr_imgs: dict) -> tuple:
    frame = bg.copy()
    # 1) bande de guidage (derive laterale sinusoidale de l'AGV)
    lateral = 16.0 * np.sin(2 * np.pi * frame_idx / 150.0)
    draw_guide_band(frame, lateral)
    # 2) colis + etiquettes QR en perspective sur le convoyeur
    cartons = carton_layout(frame_idx)
    qr_gt = []
    for c in cartons:
        if c["x"] < -140 or c["x"] > W + 10:
            continue
        x = int(c["x"])
        # flanc du carton
        cv2.fillPoly(frame, [np.array([[x + 8, 216], [x + 110, 216], [x + 118, 288], [x, 288]], np.int32)],
                     (58, 102, 158))
        cv2.fillPoly(frame, [np.array([[x + 8, 216], [x + 110, 216], [x + 122, 203], [x + 22, 203]], np.int32)],
                     (86, 132, 186))
        cv2.polylines(frame, [np.array([[x + 8, 216], [x + 110, 216], [x + 118, 288], [x, 288]], np.int32)],
                      True, (40, 72, 112), 2)
        # etiquette blanche + QR warpPerspective
        label_quad = np.array([[x + 20, 224], [x + 100, 224], [x + 104, 286], [x + 16, 286]], np.float32)
        cv2.fillPoly(frame, [label_quad.astype(np.int32)], (240, 240, 240))
        qr_src = qr_imgs[c["payload"]]
        h, w = qr_src.shape[:2]
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        M = cv2.getPerspectiveTransform(src, c["qr_quad"])
        warped = cv2.warpPerspective(qr_src, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        frame = np.where(mask[..., None] > 128, warped[..., None], frame)
        cv2.putText(frame, c["payload"], (x + 22, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 205, 220), 1, cv2.LINE_AA)
        qr_gt.append({"payload": c["payload"], "quad": c["qr_quad"].tolist()})
    # 3) objets COIL-100 dans le bac (statiques)
    for sp, item in zip(sprites, BIN_OBJECTS):
        paste_rgba(frame, sp[0], sp[1], item["center"])
    # 4) operateur entrant dans la zone d'exclusion
    ox = operator_x(frame_idx)
    if ox is not None and ox < W + 30:
        draw_operator(frame, ox)
    # 5) marquage AGV (LED de bord) + bandeau utile
    cv2.putText(frame, f"AGV-CAM  t={frame_idx:03d}", (12, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (30, 30, 36), 1, cv2.LINE_AA)
    return frame, qr_gt


def generate_qr_dataset() -> None:
    """Jeu QR logistiques : etiquettes propres + versions en perspective + ombre (evaluation M4)."""
    QR_DIR.mkdir(parents=True, exist_ok=True)
    gt = []
    rng = np.random.default_rng(7)
    payloads = [f"COLIS-{100 + i:03d}" for i in range(12)]
    for i, payload in enumerate(payloads):
        qr = qr_image(payload, module_px=6, quiet=2)
        for variant in range(3):
            img = cv2.copyMakeBorder(qr, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
            h, w = img.shape[:2]
            src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            jitter = rng.uniform(-0.10, 0.10, size=(4, 2)).astype(np.float32) * np.array([w, h], np.float32)
            dst = src + jitter
            M = cv2.getPerspectiveTransform(src, dst)
            out = cv2.warpPerspective(img, M, (w, h), borderValue=243)
            if variant == 1:                      # degrade : flou + bruit capteur
                out = cv2.GaussianBlur(out, (3, 3), 0.8)
                out = np.clip(out.astype(np.float32) + rng.normal(0, 6, out.shape), 0, 255).astype(np.uint8)
            if variant == 2:                      # ombre traversant le code (eclairage industriel)
                xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
                yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
                shade = 0.35 + 0.65 * np.clip((xx + 0.3 * yy - 0.25) / 0.5, 0, 1)
                out = np.clip(out.astype(np.float32) * shade, 0, 255).astype(np.uint8)
            col = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
            name = f"qr_{i:02d}_v{variant}.png"
            cv2.imwrite(str(QR_DIR / name), col)
            gt.append({"file": name, "payload": payload, "variant": ["nette", "floue_bruitee", "ombre"][variant]})
    (QR_DIR / "ground_truth.json").write_text(json.dumps({"qr_codes": gt}, indent=2), encoding="utf-8")


def generate_scene(force: bool = False) -> dict:
    meta_path = SCENE_DIR / "scene_meta.json"
    if meta_path.exists() and not force and len(list(FRAMES_DIR.glob("frame_*.png"))) >= N_FRAMES:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    for old in FRAMES_DIR.glob("frame_*.png"):
        old.unlink()
    bg = build_static_background()
    sprites = [load_coil_rgba(o["class"], o["angle"], o["size"], pose=0) for o in BIN_OBJECTS]
    qr_imgs = {p: qr_image(p, module_px=5, quiet=1) for p in QR_PAYLOADS}
    qr_gt_frames = []
    for f in range(N_FRAMES):
        frame, qr_gt = render_frame(f, bg, sprites, qr_imgs)
        cv2.imwrite(str(FRAMES_DIR / f"frame_{f:04d}.png"), frame)
        qr_gt_frames.append(qr_gt)
    # positions du parcours de guidage (pour la visualisation 3D)
    guide_path = [[round(float(guide_band_x(y, 0.0)), 1), y] for y in range(152, H, 12)]
    meta = {
        "scene": "warehouse_demo", "frame_size": [W, H], "n_frames": N_FRAMES, "fps": FPS,
        "guide_roi": GUIDE_ROI, "bin_polygon": BIN_POLYGON, "safety_zone": SAFETY_ZONE,
        "safety_min_px": 450, "lane_center_x": 320.0, "agv_ref_y": 378,
        "qr_roi": [0, 140, W, 155], "enable_sliding_window": False,
        "camshift_init": [60, 216, 70, 70],
        "bin_objects": BIN_OBJECTS, "qr_payloads": QR_PAYLOADS,
        "qr_gt_frames": qr_gt_frames, "guide_path": guide_path,
        "operator_frames": list(OPERATOR_FRAMES),
        "synthetic_disclaimer": "Scene 3D schematique generee par CV (demonstrateur). Evaluation reelle : COIL-100, TUM RGB-D, QR synth."
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Scene generee : {N_FRAMES} trames dans {FRAMES_DIR}")
    return meta


def main():
    generate_qr_dataset()
    print(f"[OK] Dataset QR synthetique genere dans {QR_DIR}")
    generate_scene(force=False)


if __name__ == "__main__":
    main()
