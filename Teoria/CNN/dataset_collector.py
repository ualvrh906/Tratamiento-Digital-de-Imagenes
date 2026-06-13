import argparse
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from main import VIDEO_FILE, ROI_FILE
from Utils.helpers import load_or_create_roi
from TDI.tdi import (
    VehicleTracker,
    detect_blobs,
    step_apply_roi,
    step_bg_fill,
    step_process_contours,
    step_motion_gradient,
    step_morphology,
)


# ──────────────────────────────────────────────────────────
#  CONFIGURACIÓN
# ──────────────────────────────────────────────────────────

CLASSES = {
    ord("1"): "coche",
    ord("2"): "moto",
    ord("3"): "camion",
    ord("4"): "trailer",
    ord("5"): "bus",
    ord("6"): "furgoneta",
    ord("7"): "vehiculo_incompleto",
    ord("8"): "varios_vehiculos",
    ord("9"): "pickup",
    ord("0"): "negativo",
}

CROP_SIZE      = (128, 128)
WIN_NAME       = "DATASET COLLECTOR"
STABILIZED_HITS = 40   # Número de hits para considerar el track estabilizado y capturar la muestra


# ──────────────────────────────────────────────────────────
#  UTILIDADES
# ──────────────────────────────────────────────────────────

def ensure_dirs(base: str) -> None:
    for cls in CLASSES.values():
        os.makedirs(os.path.join(base, cls), exist_ok=True)


def next_index(base: str) -> int:
    max_idx = 0
    for cls in CLASSES.values():
        folder = os.path.join(base, cls)
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            if fname.endswith(".jpg"):
                try:
                    idx = int(fname.split(".")[0])
                    max_idx = max(max_idx, idx)
                except ValueError:
                    pass
    return max_idx + 1


# ──────────────────────────────────────────────────────────
#  GUARDADO DE MUESTRAS
# ──────────────────────────────────────────────────────────

def save_sample(base: str, cls_name: str, idx: int,
                crop_bgr: np.ndarray) -> None:
    folder = os.path.join(base, cls_name)
    cv2.imwrite(os.path.join(folder, f"{idx:05d}.jpg"), crop_bgr)


# ──────────────────────────────────────────────────────────
#  UI DE ETIQUETADO
# ──────────────────────────────────────────────────────────

def build_label_ui(crop_bgr: np.ndarray,
                   crop_diff: np.ndarray,
                   crop_mask: np.ndarray,
                   sample_idx: int,
                   saved_total: int) -> np.ndarray:
    H = 280
    panel_bgr = cv2.resize(crop_bgr, (H, H))

    diff_norm = cv2.normalize(crop_diff, None, 0, 255,
                              cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    panel_diff = cv2.resize(cv2.cvtColor(diff_norm, cv2.COLOR_GRAY2BGR), (H, H))

    panel_mask = cv2.resize(cv2.cvtColor(crop_mask, cv2.COLOR_GRAY2BGR), (H, H))

    info = np.zeros((H, 340, 3), dtype=np.uint8)
    lines = [
        f"Muestra #{sample_idx}  |  guardadas: {saved_total}",
        "",
        "1 → Coche",
        "2 → Moto",
        "3 → Camion",
        "4 → Trailer",
        "5 → Bus",
        "6 → Furgoneta",
        "7 → Vehiculo incompleto",
        "8 → Varios vehiculos",
        "9 → Pickup",
        "0 → Negativo (ruido/FP)",
        "",
        "S → Skip",
        "Q → Salir",
    ]
    for i, line in enumerate(lines):
        if line.startswith(("0","1","2","3","4","5","6","7","8","9")):
            color = (80, 220, 80)
        elif line.startswith("S") or line.startswith("Q"):
            color = (80, 180, 220)
        else:
            color = (180, 180, 180)
        cv2.putText(info, line, (10, 28 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    return np.hstack([panel_bgr, panel_diff, panel_mask, info])


# ──────────────────────────────────────────────────────────
#  BUCLE PRINCIPAL
# ──────────────────────────────────────────────────────────

def collect(video_path: str, output_dir: str) -> None:
    ensure_dirs(output_dir)
    sample_idx = next_index(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir: {video_path}")

    fps_original = cap.get(cv2.CAP_PROP_FPS)
    width_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    horizon_y = int(height_orig * 0.33)

    ret, first = cap.read()
    if not ret:
        raise RuntimeError("Video vacio.")

    roi_mask = load_or_create_roi(first, ROI_FILE)
    roi_contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Calcular límites verticales de la ROI
    roi_ys = np.where(roi_mask > 0)[0]
    if len(roi_ys) > 0:
        roi_y_min = int(np.min(roi_ys))
        roi_y_max = int(np.max(roi_ys))
    else:
        roi_y_min = 0
        roi_y_max = height_orig

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Sustractores calentados
    mog2 = cv2.createBackgroundSubtractorMOG2(history=5000, varThreshold=50, detectShadows=True)
    knn = cv2.createBackgroundSubtractorKNN(history=5000, dist2Threshold=2000, detectShadows=True)
    mog2.apply(step_apply_roi(first, roi_mask))
    knn.apply(step_apply_roi(first, roi_mask))

    tracker = VehicleTracker(
        max_age=100,
        min_hits=2,
        score_threshold=0.15,
        classify_after=8,
    )

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 1060, 340)

    prev_frame  = None
    prev_frame_gray = None
    saved_total = 0
    classified_ids = set()

    print(f"[INFO] Iniciando recoleccion desde '{video_path}'")
    print(f"[INFO] Muestras previas detectadas: {sample_idx - 1}")
    print(f"[INFO] Dataset en: {output_dir}")
    print(f"[INFO] Clases: { {v: k for k, v in CLASSES.items()} }")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if prev_frame is None:
            prev_frame = step_apply_roi(frame, roi_mask)
            prev_frame_gray = cv2.medianBlur(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY), 3)
            continue

        raw_frame = frame.copy()
        
        # Correr pipeline completo de detección
        detections = detect_blobs(
            raw_frame,
            roi_mask,
            height_orig,
            horizon_y,
            prev_frame=prev_frame,
            mog2=mog2,
            knn=knn,
        )

        tracks = tracker.update(detections, height_orig, horizon_y, roi_y_min, roi_y_max)
        
        # Guardar frame actual para la siguiente iteración
        prev_frame = step_apply_roi(raw_frame, roi_mask)
        prev_frame_gray = cv2.medianBlur(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY), 3)

        # Obtener los tracks internos de VehicleTracker que coincidan con STABILIZED_HITS
        for t in tracker.tracks:
            track_id = t["id"]
            if track_id in classified_ids:
                continue

            # Buscar si el track está estabilizado (hits == STABILIZED_HITS)
            if t["hits"] == STABILIZED_HITS and t["age"] == 0:
                # Extraer cajas
                x1, y1, x2, y2 = t["box"]
                w_box, h_box = x2 - x1, y2 - y1

                # Obtener la máscara de movimiento y fusión del frame actual
                frame_roi = step_apply_roi(raw_frame, roi_mask)
                gray_curr_f = cv2.medianBlur(cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY), 3)
                
                # Diferencia absoluta real
                motion_diff = step_motion_gradient(gray_curr_f, prev_frame_gray)
                
                # Re-ejecutar fusion completa en este frame para obtener mask_fused real
                mask_mog = step_morphology(cv2.threshold(mog2.apply(frame_roi), 200, 255, cv2.THRESH_BINARY)[1])
                mask_knn = step_morphology(cv2.threshold(knn.apply(frame_roi), 200, 255, cv2.THRESH_BINARY)[1])
                
                motion_diff_raw = step_motion_gradient(gray_curr_f, prev_frame_gray)
                _, mask_diff_raw = cv2.threshold(motion_diff_raw, 20, 255, cv2.THRESH_BINARY)
                mask_diff_morph = step_morphology(mask_diff_raw)

                bg_fill = step_bg_fill(mask_mog, mask_knn)
                fused_p1 = step_process_contours(mask_diff_morph, bg_fill)
                fused_p2 = step_process_contours(bg_fill, mask_diff_morph)
                mask_fused = cv2.bitwise_or(fused_p1, fused_p2)

                crop_bgr  = frame_roi[y1:y2, x1:x2]
                crop_diff = mask_diff_morph[y1:y2, x1:x2]
                crop_mask = mask_fused[y1:y2, x1:x2]

                if crop_bgr.size == 0 or crop_diff.size == 0 or crop_mask.size == 0:
                    continue

                crop_bgr  = cv2.resize(crop_bgr,  CROP_SIZE)
                crop_diff = cv2.resize(crop_diff,  CROP_SIZE)
                crop_mask = cv2.resize(crop_mask,  CROP_SIZE)

                ui = build_label_ui(crop_bgr, crop_diff, crop_mask,
                                    sample_idx, saved_total)
                cv2.imshow(WIN_NAME, ui)

                # Detener reproducción e interactuar con el usuario
                key = cv2.waitKey(0) & 0xFF

                if key == ord("q"):
                    print(f"\n[INFO] Sesion terminada. Guardadas en esta sesion: {saved_total}")
                    cap.release()
                    cv2.destroyAllWindows()
                    return

                # Al responder (sea SKIP o CLASE), marcamos el ID como clasificado para no volverlo a mostrar
                classified_ids.add(track_id)

                if key == ord("s"):
                    print(f"  [SKIP] Track {track_id}")
                    continue

                if key in CLASSES:
                    cls_name = CLASSES[key]
                    save_sample(output_dir, cls_name, sample_idx, crop_bgr)
                    print(f"  [SAVE] {cls_name:10s} → {sample_idx:05d} (Track {track_id})")
                    sample_idx  += 1
                    saved_total += 1

        # Opcional: Mostrar progreso del video
        # Dibuja los tracks no perdidos
        vis_frame = raw_frame.copy()
        for t in tracks:
            if len(t) > 7 and not t[7]:
                cv2.rectangle(vis_frame, (t[0], t[1]), (t[2], t[3]), t[6], 2)
        cv2.imshow("Progreso Video", cv2.resize(vis_frame, (640, 360)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Recoleccion finalizada. Total guardadas: {saved_total}")


# ──────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recolector de muestras para el clasificador de vehiculos"
    )
    parser.add_argument("--video", default=VIDEO_FILE,
                        help="Ruta al video (default: %(default)s)")
    parser.add_argument("--out",   default="./dataset",
                        help="Carpeta de salida del dataset (default: %(default)s)")
    args = parser.parse_args()

    collect(args.video, args.out)
