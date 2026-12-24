"""
Projet 7 - Demonstrateur temps reel (HUD video + profilage ms/FPS) et export pour la visualisation 3D.

Usage :
    python demo_main.py                 # traitement complet (300 trames) + export viewer/data.js
    python demo_main.py --skip-tum      # sans l'analyse TUM RGB-D

Sorties :
    outputs/demo_projet7_hud.mp4
    outputs/planche_m1_m6.png
    outputs/annotated_frame_0180.png
    outputs/pipeline_summary.json
    outputs/tum_odometry.json
    outputs/qr_metrics.json
    outputs/viewer_data.json  +  viewer/data.js
"""
import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline_m1_to_m6 import MasterVisionPipelineM1toM6, polygon_mask
from warehouse_scene import generate_scene, qr_image, FRAMES_DIR, SCENE_DIR, QR_DIR, DATASETS, COIL

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
VIEWER = ROOT / "viewer"
TUM_DIR = DATASETS / "tum_rgbd" / "rgbd_dataset_freiburg1_desk"

CV_COLORS = {"yellow": (0, 215, 255), "green": (80, 255, 120), "cyan": (255, 230, 60),
             "magenta": (255, 80, 255), "red": (60, 60, 255), "white": (245, 245, 245),
             "orange": (0, 160, 255)}


def b64_img(img: np.ndarray, jpg: bool = True, quality: int = 86) -> str:
    if jpg:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", img)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------------------
# HUD de demonstration
# ---------------------------------------------------------------------------------------
def panel(frame, p1, p2, alpha=0.55, color=(18, 18, 22)):
    overlay = frame.copy()
    cv2.rectangle(overlay, p1, p2, color, -1)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def draw_hud(frame_bgr, res, metrics, fidx, n_frames, meta):
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    m3, m4, m5, m6 = res["M3"], res["M4"], res["M5"], res["M6"]

    # --- M3 : guidage AGV (segments Hough + ligne moyenne + erreur laterale/cap) ---
    for seg in m3["segments"]:
        cv2.line(vis, seg["p1"], seg["p2"], CV_COLORS["cyan"], 2, cv2.LINE_AA)
    for i in range(1, len(m3["centerline"])):
        p1 = tuple(map(int, m3["centerline"][i - 1]))
        p2 = tuple(map(int, m3["centerline"][i]))
        cv2.line(vis, p1, p2, CV_COLORS["magenta"], 2, cv2.LINE_AA)
    cv2.line(vis, (int(meta["lane_center_x"]), int(meta["agv_ref_y"]) - 20),
             (int(meta["lane_center_x"]), int(meta["agv_ref_y"]) + 20), CV_COLORS["white"], 1)

    # --- M3 : QR code detecte ---
    qr = m3["qr"]
    if qr["quad"] is not None:
        cv2.polylines(vis, [qr["quad"].astype(np.int32)], True, CV_COLORS["green"], 2, cv2.LINE_AA)
        if qr["payload"]:
            cv2.putText(vis, f"QR: {qr['payload']}", (int(qr["quad"][:, 0].min()), int(qr["quad"][:, 1].min()) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, CV_COLORS["green"], 2, cv2.LINE_AA)

    # --- M4/M5 : instances du bac, boites orientees, pose de pince, classe SVM ---
    prio_idx = m5.get("priority")
    for i, inst in enumerate(m4.get("instances", [])):
        cnt = inst["contour"]
        is_prio = (i == prio_idx)
        col = CV_COLORS["cyan"] if is_prio else CV_COLORS["green"]
        cv2.drawContours(vis, [cnt], -1, col, 3 if is_prio else 2)
        box = np.array(inst["box"], np.int32)
        cv2.polylines(vis, [box], True, CV_COLORS["yellow"], 1, cv2.LINE_AA)
        cx, cy = int(inst["cx"]), int(inst["cy"])
        th = inst["theta_rad"]
        cv2.arrowedLine(vis, (cx, cy), (int(cx + 26 * np.cos(th)), int(cy + 26 * np.sin(th))),
                        CV_COLORS["magenta"], 2, tipLength=0.3)
        cv2.circle(vis, (cx, cy), 3, CV_COLORS["red"], -1)
        rec = inst.get("recognition", {})
        if rec.get("class_hog") is not None:
            txt = f"obj{rec['class_hog']} {rec['conf_hog']*100:.0f}%"
            cv2.putText(vis, txt, (cx - 28, cy - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if is_prio:
            cv2.putText(vis, "PRIO", (cx - 16, cy - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        CV_COLORS["cyan"], 1, cv2.LINE_AA)

    # --- M6 : zone d'exclusion + arret d'urgence + flot optique ---
    zone = np.array(meta["safety_zone"], np.int32)
    emerg = m6["emergency_stop"]
    cv2.polylines(vis, [zone], True, CV_COLORS["red"] if not emerg else (0, 0, 255), 3 if emerg else 2)
    for p, q in zip(m6["optical_flow"].get("prev", []), m6["optical_flow"].get("next", [])):
        cv2.arrowedLine(vis, tuple(map(int, p)), tuple(map(int, q)), (255, 200, 80), 1, tipLength=0.35)
    if emerg:
        vis = panel(vis, (150, 44), (490, 86), alpha=0.85, color=(0, 0, 170))
        cv2.putText(vis, "EMERGENCY STOP - INTRUSION ZONE", (162, 73), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (255, 255, 255), 2, cv2.LINE_AA)

    # --- Bandeau profilage M1-M6 ---
    vis = panel(vis, (0, 0), (w, 26), alpha=0.72)
    t = metrics.timings_ms
    txt = (f"M1 {t.get('M1',0):.1f} | M2 {t.get('M2',0):.1f} | M3 {t.get('M3',0):.1f} | "
           f"M4 {t.get('M4',0):.1f} | M5 {t.get('M5',0):.1f} | M6 {t.get('M6',0):.1f} ms  "
           f"=> {metrics.effective_fps:.1f} FPS")
    cv2.putText(vis, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
    vis = panel(vis, (0, h - 24), (w, h), alpha=0.65)
    info = (f"T{fidx+1:03d}/{n_frames}  dx={m3['delta_x']:+.1f}px  dpsi={m3['delta_psi_deg']:+.1f}deg  "
            f"H={res['M1']['entropy_bits']:.2f}b  inst={len(m4.get('instances', []))}  "
            f"zone={m6['intruder_px']}px")
    cv2.putText(vis, info, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------------------
# Planche comparative M1 -> M6
# ---------------------------------------------------------------------------------------
def tile(img, title, size=(320, 200), color=(255, 220, 100)):
    canvas = np.zeros((size[1], size[0], 3), np.uint8)
    h, w = img.shape[:2] if img.ndim == 3 else img.shape[:2]
    scale = min(size[0] / w, (size[1] - 22) / h)
    rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rs = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    y0 = 22 + (size[1] - 22 - rs.shape[0]) // 2
    x0 = (size[0] - rs.shape[1]) // 2
    canvas[y0:y0 + rs.shape[0], x0:x0 + rs.shape[1]] = rs
    cv2.putText(canvas, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
    return canvas


def make_planche(frame_bgr, res, fidx):
    m1, m2, m3, m4, m5, m6 = (res[k] for k in ("M1", "M2", "M3", "M4", "M5", "M6"))
    # M1 : masque de guidage + histogramme de luminance
    guide_vis = frame_bgr.copy()
    guide = m1["guide_mask"]
    guide_vis[guide > 0] = (0, 220, 255)
    hist = m1["hist_lum"].astype(np.float32)
    hist_img = np.zeros((200, 256, 3), np.uint8)
    pts = np.array([[i, int(190 - min(1.0, hist[i] / (hist.max() + 1e-6)) * 170)] for i in range(256)], np.int32)
    cv2.polylines(hist_img, [pts], False, (120, 255, 255), 2)
    p5, p50, p95 = m1["luminance_percentiles"]
    cv2.putText(hist_img, f"P5={p5:.0f} P50={p50:.0f} P95={p95:.0f} H={m1['entropy_bits']:.2f}b",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    # M3 : Canny + Hough + ORB + QR
    m3_vis = cv2.cvtColor(m3["edges"], cv2.COLOR_GRAY2BGR) // 2
    for seg in m3["segments"]:
        cv2.line(m3_vis, seg["p1"], seg["p2"], (0, 255, 255), 2)
    for kp in m3["kp"][:200]:
        cv2.circle(m3_vis, tuple(map(int, kp.pt)), 2, (80, 255, 120), -1)
    if m3["qr"]["quad"] is not None:
        cv2.polylines(m3_vis, [m3["qr"]["quad"].astype(np.int32)], True, (60, 255, 60), 2)
    # M4 : Otsu / distance / watershed / GrabCut
    otsu = cv2.cvtColor(m4["bin_otsu"], cv2.COLOR_GRAY2BGR) if m4.get("bin_otsu") is not None else np.zeros((10, 10, 3), np.uint8)
    dist = m4.get("bin_dist")
    dist_vis = cv2.applyColorMap(cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO) if dist is not None else np.zeros((10, 10, 3), np.uint8)
    ws = m4.get("bin_watershed")
    if ws is not None:
        ws_vis = np.zeros((*ws.shape, 3), np.uint8)
        palette = [(30, 30, 220), (60, 200, 90), (230, 160, 40), (220, 60, 200), (200, 220, 60)]
        fg_bin = m4.get("bin_otsu")
        for i, lab in enumerate([l for l in np.unique(ws) if l > 0]):
            sel = (ws == lab) & (fg_bin > 0)
            ws_vis[sel] = palette[i % len(palette)]
        ws_vis[ws == -1] = (255, 255, 255)
    else:
        ws_vis = np.zeros((10, 10, 3), np.uint8)
    gc = m4.get("grabcut_mask")
    if gc is not None:
        gx0, gy0, gw0, gh0 = m4.get("grabcut_bbox", (0, 0, gc.shape[1], gc.shape[0]))
        pad = 14
        gc_vis = cv2.cvtColor(gc[max(0, gy0 - pad):gy0 + gh0 + pad, max(0, gx0 - pad):gx0 + gw0 + pad], cv2.COLOR_GRAY2BGR)
    else:
        gc_vis = np.zeros((10, 10, 3), np.uint8)
    # QR : adaptatif vs Otsu
    qr_b = m4.get("qr_binarization")
    if qr_b is not None:
        qr_vis = np.hstack([cv2.cvtColor(qr_b["otsu"], cv2.COLOR_GRAY2BGR), cv2.cvtColor(qr_b["adaptive"], cv2.COLOR_GRAY2BGR)])
    else:
        qr_vis = np.zeros((120, 240, 3), np.uint8)
    # M5 : crop + prediction
    crops = []
    for i, c in enumerate(m5.get("crops", [])):
        rec = c["rec"]
        patch = cv2.resize(c["patch"], (128, 128), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((150, 140, 3), np.uint8)
        canvas[:128, 6:134] = patch
        cv2.putText(canvas, f"HOG obj{rec['class_hog']} {rec['conf_hog']*100:.0f}%", (6, 144),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 255, 160), 1)
        crops.append(canvas)
    m5_vis = np.hstack(crops) if crops else np.zeros((150, 200, 3), np.uint8)
    # M6 : masque MOG2 + flot
    m6_vis = frame_bgr.copy()
    fg = m6["fg_mask"]
    m6_vis[fg > 0] = (0, 80, 255)
    if m6.get("flow_vis") is not None:
        fv = cv2.resize(m6["flow_vis"], (frame_bgr.shape[1], frame_bgr.shape[0]))
        m6_vis = cv2.addWeighted(m6_vis, 0.6, fv, 0.5, 0)

    rows = [
        [tile(frame_bgr, f"Trame brute #{fidx}"), tile(guide_vis, "M1 - masque bande de guidage HSV"),
         tile(hist_img, "M1 - histogramme luminance / Shannon")],
        [tile(m2["enhanced_gray"], "M2 - CLAHE (canal L)"), tile(m2["blackhat"], "M2 - Black-Hat (21x7)"),
         tile(m2["barcode_blob"], "M2 - fermeture + Otsu (bloc code-barres)")],
        [tile(m3_vis, "M3 - Canny + Hough + ORB + QR"), tile(qr_vis, "M4 - QR: Otsu | adaptatif"),
         tile(otsu, "M4 - Otsu bac de tri")],
        [tile(dist_vis, "M4 - distanceTransform"), tile(ws_vis, "M4 - watershed (instances)"),
         tile(gc_vis, "M4 - GrabCut objet prioritaire")],
        [tile(m5_vis, "M5 - HOG+SVM sur instances"), tile(m6_vis, f"M6 - MOG2 + flot ({'STOP' if m6['emergency_stop'] else 'OK'})"),
         tile(res["M6"].get("flow_vis") if res["M6"].get("flow_vis") is not None else np.zeros((10, 10, 3), np.uint8),
              "M6 - flot dense Farneback HSV")],
    ]
    planche = np.vstack([np.hstack(r) for r in rows])
    cv2.putText(planche, "PROJET 7 - ROBOTIQUE LOGISTIQUE | PLANCHE COMPARATIVE M1 -> M6 (COIL-100 / TUM RGB-D / QR)",
                (10, planche.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    return planche


# ---------------------------------------------------------------------------------------
# Evaluations complementaires (QR synthetique, TUM RGB-D)
# ---------------------------------------------------------------------------------------
def eval_qr_synth(pipe):
    gt = json.loads((QR_DIR / "ground_truth.json").read_text(encoding="utf-8"))["qr_codes"]
    rows = []
    for g in gt:
        img = cv2.imread(str(QR_DIR / g["file"]))
        raw = pipe.qr_detector.detectAndDecode(img)[0] or None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 101, 9)
        dec_o = pipe.qr_detector.detectAndDecode(pipe._pad_quiet(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)))[0] or None
        dec_a = pipe.qr_detector.detectAndDecode(pipe._pad_quiet(cv2.cvtColor(adapt, cv2.COLOR_GRAY2BGR)))[0] or None
        rows.append({"variant": g["variant"], "raw_ok": raw == g["payload"], "otsu_ok": dec_o == g["payload"],
                     "adaptive_ok": dec_a == g["payload"]})
    out = {"n_images": len(rows)}
    for variant in ("nette", "floue_bruitee", "ombre"):
        sub = [r for r in rows if r["variant"] == variant]
        out[variant] = {"n": len(sub), "brut": int(sum(r["raw_ok"] for r in sub)),
                        "otsu_global": int(sum(r["otsu_ok"] for r in sub)),
                        "adaptatif": int(sum(r["adaptive_ok"] for r in sub))}
    out["total"] = {"n": len(rows), "brut": int(sum(r["raw_ok"] for r in rows)),
                    "otsu_global": int(sum(r["otsu_ok"] for r in rows)),
                    "adaptatif": int(sum(r["adaptive_ok"] for r in rows))}
    return out


def run_tum_analysis(stride: int = 16, max_frames: int = 36):
    """Sequence TUM RGB-D freiburg1_desk : odometrie visuelle (ORB + PyrLK + Farneback) vs ground truth."""
    tum = MasterVisionPipelineM1toM6(scene_cfg={"disable_qr": True})
    rgb_files = sorted((TUM_DIR / "rgb").glob("*.png"))
    gt = {}
    for line in (TUM_DIR / "groundtruth.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        v = line.split()
        gt[round(float(v[0]), 4)] = [float(x) for x in v[1:]]
    gt_times = np.array(sorted(gt.keys()))
    samples = []
    prev_gray = None
    idx = 0
    for f in rgb_files[::stride][:max_frames]:
        img = cv2.imread(str(f))
        if img is None:
            continue
        img_s = cv2.resize(img, (480, 360))
        t = float(f.stem)
        nearest = gt_times[np.argmin(np.abs(gt_times - t))]
        pose = gt[float(nearest)]
        m1 = tum.step_m1_color_and_histograms(img_s)
        m2 = tum.step_m2_preprocessing_and_morphology(img_s, m1)
        m3 = tum.step_m3_features_and_geometry(img_s, m1, m2)
        m6 = tum.step_m6_video_tracking_and_flow(img_s, m1)
        samples.append({"i": idx, "t": t, "gt_tx": pose[0], "gt_ty": pose[1], "gt_tz": pose[2],
                        "orb_kp": len(m3["kp"]), "entropy": m1["entropy_bits"],
                        "flow_mean_dx": m6["flow_stats"]["mean_dx"], "flow_mean_dy": m6["flow_stats"]["mean_dy"],
                        "flow_mag": m6["flow_stats"]["mean_magnitude"]})
        idx += 1
    res = {"sequence": "TUM RGB-D freiburg1_desk (RGB)", "frames_processed": len(samples),
           "stride": stride, "resolution": "480x360 (redim. depuis 640x480)",
           "mean_orb_keypoints": round(float(np.mean([s["orb_kp"] for s in samples])), 1) if samples else 0,
           "mean_entropy_bits": round(float(np.mean([s["entropy"] for s in samples])), 3) if samples else 0,
           "groundtruth_path": [[round(s["gt_tx"], 4), round(s["gt_tz"], 4)] for s in samples],
           "samples": samples}
    return res


# ---------------------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tum", action="store_true")
    args = parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    VIEWER.mkdir(exist_ok=True)

    meta = generate_scene(force=False)
    n_frames = int(meta["n_frames"])
    frames = sorted(FRAMES_DIR.glob("frame_*.png"))[:n_frames]
    print(f"[DEMO] {len(frames)} trames a traiter...")

    pipe = MasterVisionPipelineM1toM6(scene_cfg=meta)
    pipe.reset_video_state()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUTS / "demo_projet7_hud.mp4"), fourcc, float(meta["fps"]),
                             (meta["frame_size"][0], meta["frame_size"][1]))
    timeline = []
    emergency_frames = []
    timings_sum = {}
    t_start = time.perf_counter()
    key_frame, key_res, key_metrics = None, None, None
    qr_stats = {"gt_frames": 0, "raw_ok": 0, "quad_found": 0, "rect_ok": 0, "otsu_ok": 0, "adaptive_ok": 0}
    rep_frame = 0
    rep_res, rep_metrics = None, None
    frame_instances = None

    for f in range(n_frames):
        frame = cv2.imread(str(frames[f]))
        res, metrics = pipe.process_frame(frame, f)
        vis = draw_hud(frame, res, metrics, f, n_frames, meta)
        writer.write(vis)
        for k, v in metrics.timings_ms.items():
            timings_sum.setdefault(k, []).append(v)
        m3, m6 = res["M3"], res["M6"]
        gt = meta["qr_gt_frames"][f]
        if gt:
            qr_stats["gt_frames"] += 1
            gt_payloads = {g["payload"] for g in gt}
            if m3["qr"]["payload"] in gt_payloads:
                qr_stats["raw_ok"] += 1
            if m3["qr"]["quad"] is not None:
                qr_stats["quad_found"] += 1
                b = res["M4"].get("qr_binarization") or {}
                if b.get("decode_rectified") in gt_payloads:
                    qr_stats["rect_ok"] += 1
                if b.get("decode_otsu") in gt_payloads:
                    qr_stats["otsu_ok"] += 1
                if b.get("decode_adaptive") in gt_payloads:
                    qr_stats["adaptive_ok"] += 1
        if m6["emergency_stop"]:
            emergency_frames.append(f)
        b_ = res["M4"].get("qr_binarization") or {}
        gt_set = {g["payload"] for g in gt}
        timeline.append({
            "f": f, "delta_x": res["M3"]["delta_x"], "delta_psi": res["M3"]["delta_psi_deg"],
            "emergency": bool(res["M6"]["emergency_stop"]), "intruder_px": res["M6"]["intruder_px"],
            "qr_payload": res["M3"]["qr"]["payload"], "qr_raw_ok": bool(res["M3"]["qr"]["raw_decoded"]),
            "qr_rect_ok": bool(gt_set and b_.get("decode_rectified") in gt_set),
            "qr_adapt_ok": bool(gt_set and b_.get("decode_adaptive") in gt_set),
            "entropy": res["M1"]["entropy_bits"], "flow_mag": res["M6"]["flow_stats"]["mean_magnitude"],
            "n_instances": len(res["M4"].get("instances", [])),
        })
        if f == 180:
            key_frame, key_res, key_metrics = frame.copy(), res, metrics
        if f == 0:
            rep_res, rep_metrics = res, metrics
        if frame_instances is None and len(res["M4"].get("instances", [])) >= 3 and res["M5"].get("detections"):
            frame_instances = res
            rep_frame = f
        if (f + 1) % 50 == 0:
            print(f"  ... {f+1}/{n_frames}  ({metrics.effective_fps:.1f} FPS)")
    writer.release()
    wall = time.perf_counter() - t_start
    print(f"[DEMO] Termine en {wall:.1f}s - video : {OUTPUTS / 'demo_projet7_hud.mp4'}")

    # --- Planche M1-M6 + image annotees ---
    planche = make_planche(key_frame, key_res, 180)
    cv2.imwrite(str(OUTPUTS / "planche_m1_m6.png"), planche)
    cv2.imwrite(str(OUTPUTS / "annotated_frame_0180.png"), draw_hud(key_frame, key_res, key_metrics, 180, n_frames, meta))

    # --- Metriques QR (scene + jeu synthetique) ---
    qr_metrics = {"scene_logistique": {
        "frames_avec_qr": qr_stats["gt_frames"],
        "decodage_brut_sur_trame": qr_stats["raw_ok"],
        "quad_detecte": qr_stats["quad_found"],
        "decodage_apres_redressement": qr_stats["rect_ok"],
        "decodage_redresse_otsu": qr_stats["otsu_ok"],
        "decodage_redresse_adaptatif": qr_stats["adaptive_ok"],
    }, "qr_synthetique": eval_qr_synth(pipe)}
    (OUTPUTS / "qr_metrics.json").write_text(json.dumps(qr_metrics, indent=2), encoding="utf-8")

    # --- TUM RGB-D ---
    tum_res = None
    if not args.skip_tum:
        print("[TUM] Odometrie visuelle sur TUM RGB-D freiburg1_desk...")
        tum_res = run_tum_analysis()
        (OUTPUTS / "tum_odometry.json").write_text(json.dumps(tum_res, indent=2), encoding="utf-8")

    # --- Profilage moyen ---
    avg_ms = {k: round(float(np.mean(v)), 2) for k, v in timings_sum.items()}
    total_avg = round(sum(avg_ms.values()), 2)
    fps_avg = round(1000.0 / total_avg, 1) if total_avg > 0 else 0.0
    m5_metrics = json.loads((OUTPUTS / "m5_metrics.json").read_text(encoding="utf-8"))
    summary = {
        "project": "Projet 7 - Robotique Logistique, Navigation AGV & Pick-and-Place 4.0",
        "frames": n_frames, "video_fps": meta["fps"], "avg_module_ms": avg_ms,
        "avg_total_ms": total_avg, "avg_fps": fps_avg, "wall_time_s": round(wall, 1),
        "emergency_frames": [min(emergency_frames), max(emergency_frames)] if emergency_frames else None,
        "n_emergency_frames": len(emergency_frames),
        "qr_metrics": qr_metrics,
        "m5": {"hog_accuracy": m5_metrics["hog_svm"]["accuracy"], "hog_f1": m5_metrics["hog_svm"]["f1_macro"],
               "bovw_accuracy": m5_metrics["bovw_svm"]["accuracy"], "bovw_f1": m5_metrics["bovw_svm"]["f1_macro"]},
        "bin_objects": [],
    }
    # objets du bac : instances + predictions + sprites
    bin_payload = []
    inst_res = frame_instances or key_res
    gt_objs = meta["bin_objects"]
    gt_positions = [o["center"] for o in gt_objs]
    used = set()
    for i, inst in enumerate(inst_res["M4"].get("instances", [])):
        rec = inst.get("recognition", {})
        cx, cy = float(inst["cx"]), float(inst["cy"])
        gt_i = int(np.argmin([np.hypot(cx - g[0], cy - g[1]) for g in gt_positions]))
        used.add(gt_i)
        crop_vis = cv2.resize(inst_res["M5"]["crops"][i]["patch"] if i < len(inst_res["M5"].get("crops", [])) else np.zeros((80, 80, 3), np.uint8), (128, 128), interpolation=cv2.INTER_AREA)
        sprite = cv2.imread(str(next(COIL.rglob(f"obj{gt_objs[gt_i]['class']}__0.png"))))
        bin_payload.append({
            "instance": i, "gt_class": gt_objs[gt_i]["class"], "cx": round(cx, 1), "cy": round(cy, 1),
            "theta_deg": round(inst["theta_deg"], 1), "theta_rad": round(inst["theta_rad"], 4),
            "rect_w": round(inst["rect_w"], 1), "rect_h": round(inst["rect_h"], 1),
            "rect_angle": round(inst["rect_angle"], 1), "area": inst["area"],
            "class_hog": rec.get("class_hog"), "conf_hog": rec.get("conf_hog"),
            "class_bovw": rec.get("class_bovw"), "conf_bovw": rec.get("conf_bovw"),
            "score": round(float(rec.get("score", 0)), 3), "priority": i == inst_res["M5"].get("priority"),
            "crop": b64_img(crop_vis), "sprite": b64_img(sprite),
        })
        summary["bin_objects"].append({k: v for k, v in bin_payload[-1].items() if k not in ("crop", "sprite")})
    qr_images = {p: b64_img(qr_image(p, module_px=5, quiet=2)) for p in meta["qr_payloads"]}

    # --- Export visualisation 3D ---
    viewer_data = {
        "title": "Projet 7 - Robotique Logistique 4.0",
        "subtitle": "Cellule AGV : guidage Hough, etiquettes QR, Bin-Picking Watershed + HOG/BoVW/SVM, zone MOG2",
        "n_frames": n_frames, "fps": meta["fps"], "frame_size": meta["frame_size"],
        "avg_module_ms": avg_ms, "avg_total_ms": total_avg, "avg_fps": fps_avg,
        "timings_ms_first_frame": rep_metrics.timings_ms if rep_metrics else {},
        "guide_path": meta["guide_path"], "lane_center_x": meta["lane_center_x"], "agv_ref_y": meta["agv_ref_y"],
        "hough_segments": rep_res["M3"]["segments"] if rep_res else [],
        "centerline": rep_res["M3"]["centerline"] if rep_res else [],
        "bin_polygon": meta["bin_polygon"], "safety_zone": meta["safety_zone"],
        "operator_frames": meta["operator_frames"], "operator_x": [{"f": f, "x": None} for f in range(0)],
        "timeline": timeline,
        "qr": {
            "payloads": meta["qr_payloads"], "images": qr_images,
            "metrics": qr_metrics,
            "sample_rectified": b64_img(key_res["M4"]["qr_binarization"]["gray"], jpg=False) if key_res and key_res["M4"].get("qr_binarization") else None,
            "sample_adaptive": b64_img(key_res["M4"]["qr_binarization"]["adaptive"], jpg=False) if key_res and key_res["M4"].get("qr_binarization") else None,
            "sample_otsu": b64_img(key_res["M4"]["qr_binarization"]["otsu"], jpg=False) if key_res and key_res["M4"].get("qr_binarization") else None,
        },
        "bin": {"objects": bin_payload, "priority": inst_res["M5"].get("priority") if inst_res else None,
                "rep_frame": rep_frame},
        "m5": {
            "hog": {"accuracy": m5_metrics["hog_svm"]["accuracy"], "f1": m5_metrics["hog_svm"]["f1_macro"],
                    "confusion": b64_img(cv2.imread(str(OUTPUTS / "m5_confusion_hog.png")), jpg=True)},
            "bovw": {"accuracy": m5_metrics["bovw_svm"]["accuracy"], "f1": m5_metrics["bovw_svm"]["f1_macro"],
                     "confusion": b64_img(cv2.imread(str(OUTPUTS / "m5_confusion_bovw.png")), jpg=True)},
            "n_train": m5_metrics["n_train"], "n_test": m5_metrics["n_test"],
        },
        "images": {
            "planche": b64_img(planche), "annotated": b64_img(cv2.imread(str(OUTPUTS / "annotated_frame_0180.png"))),
            "fg_mask": b64_img(key_res["M6"]["fg_mask"], jpg=False) if key_res else None,
        },
        "emergency": {"start": min(emergency_frames) if emergency_frames else None,
                      "end": max(emergency_frames) if emergency_frames else None,
                      "count": len(emergency_frames)},
        "tum": {"sequence": tum_res["sequence"], "frames_processed": tum_res["frames_processed"],
                "mean_orb_keypoints": tum_res["mean_orb_keypoints"], "mean_entropy_bits": tum_res["mean_entropy_bits"],
                "groundtruth_path": tum_res["groundtruth_path"]} if tum_res else None,
        "synthetic_disclaimer": meta.get("synthetic_disclaimer", ""),
    }
    (OUTPUTS / "viewer_data.json").write_text(json.dumps(viewer_data, ensure_ascii=False), encoding="utf-8")
    (VIEWER / "data.js").write_text("window.VIEWER_DATA = " + json.dumps(viewer_data, ensure_ascii=False) + ";\n", encoding="utf-8")
    (OUTPUTS / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Profilage moyen : {avg_ms}  total={total_avg} ms  => {fps_avg} FPS")
    print(f"[OK] Metriques QR : {json.dumps(qr_metrics['scene_logistique'])}")
    print(f"[OK] Export 3D : {OUTPUTS / 'viewer_data.json'} et {VIEWER / 'data.js'}")


if __name__ == "__main__":
    main()
