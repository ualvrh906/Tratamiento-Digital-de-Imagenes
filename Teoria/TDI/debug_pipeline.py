"""
debug_pipeline.py - Depuracion visual paso a paso de detect_blobs().

Controles:
    -> / D   : siguiente paso
    <- / A   : paso anterior
    N        : siguiente frame
    P        : frame anterior
    R        : reiniciar al frame 0
    Q / ESC  : salir
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from TDI.tdi import (
    step_apply_roi,
    step_bg_fill,
    step_extract_detections,
    step_knn,
    step_mog2,
    step_motion_gradient,
    step_morphology,
    step_process_contours,
    step_watershed,
)
from Utils.helpers import load_or_create_roi
from main import DIST_THRESHOLD, HISTORY, ROI_FILE, VIDEO_FILE

WIN_NAME = "DEBUG PIPELINE"
WIN_W, WIN_H = 1280, 720

STEP_INFO = [
    (0, "frame", "Frame original en color."),
    (1, "frame_roi", "ROI aplicada igual que en detect_blobs()."),
    (2, "gray_curr", "Frame actual con ROI convertido a gris."),
    (3, "gray_curr_filtered", "Mediana 3x3 aplicada al gris actual."),
    (4, "motion_diff", "Diferencia absoluta entre grises filtrados."),
    (5, "mask_diff_raw", "Absdiff umbralizado a 20, antes de morfologia."),
    (6, "mask_diff", "Absdiff despues de step_morphology()."),
    (7, "mask_mog_raw", "MOG2 umbralizado sin sombras, antes de morfologia."),
    (8, "mask_mog", "MOG2 despues de step_morphology()."),
    (9, "mask_knn_raw", "KNN umbralizado sin sombras, antes de morfologia."),
    (10, "mask_knn", "KNN despues de step_morphology()."),
    (11, "mask_bg_fill", "Voto combinado de fondo: MOG2 OR KNN."),
    (12, "mask_fused_p1", "Fusion pasada 1: absdiff ancla, bg_fill confirma."),
    (13, "mask_fused_p2", "Fusion pasada 2: bg_fill ancla, absdiff confirma."),
    (14, "mask_fused", "Fusion final equivalente a step_fusion()."),
    (15, "detections", "Bounding boxes extraidas de la mascara final."),
]


def render_step(img):
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def draw_overlay(img, step_idx: int, frame_idx: int):
    canvas = img.copy()
    _, name, desc = STEP_INFO[step_idx]
    total = len(STEP_INFO)
    ov = canvas.copy()
    cv2.rectangle(ov, (0, 0), (canvas.shape[1], 90), (20, 20, 20), -1)
    cv2.addWeighted(ov, 0.65, canvas, 0.35, 0, canvas)
    cv2.putText(
        canvas,
        f"[{step_idx + 1}/{total}] {name}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 255),
        2,
    )
    cv2.putText(
        canvas,
        desc,
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 200, 200),
        1,
    )
    cv2.putText(
        canvas,
        f"Frame: {frame_idx}   <-/-> paso   N/P frame   R reset   Q salir",
        (12, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (130, 130, 130),
        1,
    )
    return canvas


def create_background_subtractors():
    mog2 = cv2.createBackgroundSubtractorMOG2(
        history=HISTORY, varThreshold=50, detectShadows=True
    )
    knn = cv2.createBackgroundSubtractorKNN(
        history=HISTORY, dist2Threshold=DIST_THRESHOLD, detectShadows=True
    )
    return mog2, knn


def read_frame_at(cap, frame_idx: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    return frame if ret else None


def build_detector_state(cap, frame_idx: int, roi_mask):
    """
    Reconstruye el estado con el que BlobWorker llamaria a detect_blobs().

    main.py primero ejecuta prime(first_frame), luego procesa desde el frame 0.
    Para depurar el frame N se simulan las llamadas previas 0..N-1, de modo que
    MOG2, KNN y prev_frame_roi llegan al mismo estado que en la ejecucion real.
    """
    first_frame = read_frame_at(cap, 0)
    if first_frame is None:
        raise RuntimeError("No se pudo leer el primer frame del video.")

    mog2, knn = create_background_subtractors()
    first_roi = step_apply_roi(first_frame, roi_mask)
    mog2.apply(first_roi)
    knn.apply(first_roi)

    prev_frame_roi = first_roi
    for warm_idx in range(frame_idx):
        warm_frame = read_frame_at(cap, warm_idx)
        if warm_frame is None:
            break
        warm_roi = step_apply_roi(warm_frame, roi_mask)
        step_mog2(warm_roi, mog2)
        step_knn(warm_roi, knn)
        prev_frame_roi = warm_roi

    frame = read_frame_at(cap, frame_idx)
    if frame is None:
        raise RuntimeError(f"No se pudo leer el frame {frame_idx}.")

    return frame, prev_frame_roi, mog2, knn


def compute_all_steps(frame, prev_frame_roi, roi_mask, mog2, knn):
    results = []
    results.append(frame.copy())

    frame_roi = step_apply_roi(frame, roi_mask)
    results.append(frame_roi.copy())

    gray_curr = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(prev_frame_roi, cv2.COLOR_BGR2GRAY)
    gray_curr_filtered = cv2.medianBlur(gray_curr, 3)
    gray_prev_filtered = cv2.medianBlur(gray_prev, 3)
    results.append(gray_curr.copy())
    results.append(gray_curr_filtered.copy())

    motion_diff = step_motion_gradient(gray_curr_filtered, gray_prev_filtered)
    results.append(motion_diff.copy())
    _, mask_diff_raw = cv2.threshold(motion_diff, 20, 255, cv2.THRESH_BINARY)
    results.append(mask_diff_raw.copy())
    mask_diff_morph = step_morphology(mask_diff_raw)
    results.append(mask_diff_morph.copy())

    mask_mog_raw = step_mog2(frame_roi, mog2)
    results.append(mask_mog_raw.copy())
    mask_mog = step_morphology(mask_mog_raw)
    results.append(mask_mog.copy())

    mask_knn_raw = step_knn(frame_roi, knn)
    results.append(mask_knn_raw.copy())
    mask_knn = step_morphology(mask_knn_raw)
    results.append(mask_knn.copy())

    bg_fill = step_bg_fill(mask_mog, mask_knn)
    results.append(bg_fill.copy())

    fused_p1 = step_process_contours(
        mask_diff_morph, bg_fill, min_area=80, min_overlap_px=8
    )
    results.append(fused_p1.copy())

    fused_p2 = step_process_contours(
        bg_fill, mask_diff_morph, min_area=80, min_overlap_px=8
    )
    results.append(fused_p2.copy())

    mask_fused = cv2.bitwise_or(fused_p1, fused_p2)
    results.append(mask_fused.copy())

    detections = step_extract_detections(mask_fused)
    out = frame.copy()
    for x1, y1, x2, y2 in detections:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    results.append(out)

    return results


def run_debug(video_path: str, start_frame: int) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Error: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first_frame = read_frame_at(cap, 0)
    if first_frame is None:
        sys.exit(f"No se pudo leer el video: {video_path}")

    roi_mask = load_or_create_roi(first_frame, ROI_FILE)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, WIN_W, WIN_H)

    frame_idx = min(max(0, start_frame), max(0, total_frames - 1))
    step_idx = 0
    need_recompute = True
    steps_cache = None

    while True:
        if need_recompute:
            frame, prev_frame_roi, mog2, knn = build_detector_state(cap, frame_idx, roi_mask)
            steps_cache = compute_all_steps(frame, prev_frame_roi, roi_mask, mog2, knn)
            need_recompute = False

        img = cv2.resize(render_step(steps_cache[step_idx]), (WIN_W, WIN_H))
        canvas = draw_overlay(img, step_idx, frame_idx)
        cv2.putText(
            canvas,
            f"ALGORITMO: detect_blobs real | HISTORY={HISTORY} DIST={DIST_THRESHOLD}",
            (WIN_W - 620, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 100),
            2,
        )
        cv2.imshow(WIN_NAME, canvas)

        key = cv2.waitKey(0)
        key_masked = key & 0xFF

        if key_masked in (ord("q"), ord("Q"), 27):
            break

        if key in (2555904, 65363) or key_masked in (83, ord("d"), ord("D")):
            step_idx = min(step_idx + 1, len(STEP_INFO) - 1)
        elif key in (2424832, 65361) or key_masked in (81, ord("a"), ord("A")):
            step_idx = max(step_idx - 1, 0)
        elif key_masked in (ord("n"), ord("N")):
            frame_idx = min(frame_idx + 1, total_frames - 1)
            need_recompute = True
        elif key_masked in (ord("p"), ord("P")):
            frame_idx = max(frame_idx - 1, 0)
            need_recompute = True
        elif key_masked in (ord("r"), ord("R")):
            frame_idx, step_idx, need_recompute = 0, 0, True

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=VIDEO_FILE)
    parser.add_argument("--frame", type=int, default=50)
    args = parser.parse_args()
    run_debug(args.video, args.frame)
