"""
main.py - Bucle principal del detector de vehiculos.
"""

import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import Lock, Thread

import cv2
import numpy as np

from TDI.tdi import VehicleTracker, detect_blobs, step_apply_roi
from CNN.classifier import VehicleClassifier
from Utils.helpers import draw_tracks, load_or_create_roi, make_letterbox
from Utils.stats import draw_osd, get_technical_data

VIDEO_FILE = "Video/video_trafico.mp4"
ROI_FILE = "roi_mask.png"

HISTORY = 5000
DIST_THRESHOLD = 2000
TRACK_MAX_AGE = 100
TRACK_MIN_HITS = 2
TRACK_SCORE_THRESH = 0.15
TRACK_CLASSIFY_FPS = 8

MIN_WIN_W = 400
MIN_WIN_H = 300
WIN_NAME = "CCTV_ROOM_01"


class BlobWorker:
    """
    Procesa deteccion + tracking de forma sincrona para que la visualizacion
    vaya a la misma velocidad que el procesamiento de frames.
    """

    def __init__(
        self,
        roi_mask,
        process_h,
        horizon_y,
        height_orig,
        roi_y_min,
        roi_y_max,
        classifier,
    ):
        self.latest_tracks = []
        self.latest_count = 0
        self.blob_timestamps = deque()
        self.blob_fps = 0.0

        self.roi_mask = roi_mask
        self.process_h = process_h
        self.horizon_y = horizon_y
        self.height_orig = height_orig
        self.roi_y_min = roi_y_min
        self.roi_y_max = roi_y_max
        self.classifier = classifier

        self.prev_frame = None
        self.executor = ThreadPoolExecutor(max_workers=3)
        self.tracker = VehicleTracker(
            max_age=TRACK_MAX_AGE,
            min_hits=TRACK_MIN_HITS,
            score_threshold=TRACK_SCORE_THRESH,
            classify_after=TRACK_CLASSIFY_FPS,
            classifier=classifier,
        )
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=HISTORY, varThreshold=50, detectShadows=True
        )
        self.knn = cv2.createBackgroundSubtractorKNN(
            history=HISTORY, dist2Threshold=DIST_THRESHOLD, detectShadows=True
        )

    def prime(self, frame):
        frame_roi = step_apply_roi(frame, self.roi_mask)
        self.mog2.apply(frame_roi)
        self.knn.apply(frame_roi)
        self.prev_frame = frame_roi

    def process(self, raw_frame):
        detections = detect_blobs(
            raw_frame,
            self.roi_mask,
            self.process_h,
            self.horizon_y,
            prev_frame=self.prev_frame,
            mog2=self.mog2,
            knn=self.knn,
            executor=self.executor,
        )
        self._mark_blob_completed()

        for track_id, (v_name, color) in self.classifier.collect_results():
            for track in self.tracker.tracks:
                if track["id"] == track_id:
                    track["v_name"] = v_name
                    track["color"] = color
                    track["classified"] = True
                    track["classifying"] = False
                    break

        tracks = self.tracker.update(
            detections,
            self.height_orig,
            self.horizon_y,
            self.roi_y_min,
            self.roi_y_max,
            frame=raw_frame,
        )

        for track in self.tracker.tracks:
            should_classify = (
                not track.get("classified", False)
                and track["frames"] >= TRACK_CLASSIFY_FPS
            ) or track.get("needs_reclassify", False)
            if should_classify and not track.get("classifying", False):
                if self.classifier.submit_crop(track["id"], raw_frame, track["box"]):
                    track["classifying"] = True
                    track["needs_reclassify"] = False

        visible_tracks = [track for track in tracks if len(track) > 7 and not track[7]]
        self.latest_tracks = visible_tracks
        self.latest_count = len(tracks)

        self.prev_frame = step_apply_roi(raw_frame, self.roi_mask)
        return self.latest_tracks, self.latest_count, self.blob_fps

    def _mark_blob_completed(self):
        now = time.perf_counter()
        self.blob_timestamps.append(now)
        while self.blob_timestamps and now - self.blob_timestamps[0] > 1.0:
            self.blob_timestamps.popleft()
        if len(self.blob_timestamps) >= 2:
            elapsed = self.blob_timestamps[-1] - self.blob_timestamps[0]
            self.blob_fps = (len(self.blob_timestamps) - 1) / elapsed if elapsed > 0 else 0.0
        else:
            self.blob_fps = float(len(self.blob_timestamps))

    def stop(self):
        self.executor.shutdown(wait=False)


def main(video_path: str, horizon_ratio: float) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    fps_original = cap.get(cv2.CAP_PROP_FPS)
    fps_original = fps_original if fps_original and fps_original > 0 else 30.0
    frame_interval = 1.0 / fps_original
    width_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    horizon_y = int(height_orig * horizon_ratio)

    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("No se pudo leer el video.")

    roi_mask = load_or_create_roi(first_frame, ROI_FILE)
    roi_contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cap.release()

    # Calcular límites verticales de la ROI
    roi_ys = np.where(roi_mask > 0)[0]
    if len(roi_ys) > 0:
        roi_y_min = int(np.min(roi_ys))
        roi_y_max = int(np.max(roi_ys))
    else:
        roi_y_min = 0
        roi_y_max = height_orig

    process_h = height_orig
    roi_mask_proc = roi_mask
    horizon_proc = horizon_y

    classifier = VehicleClassifier("clasificador_vehiculos_tradicional.keras")
    blob_worker = BlobWorker(
        roi_mask_proc,
        process_h,
        horizon_proc,
        height_orig,
        roi_y_min,
        roi_y_max,
        classifier,
    )
    blob_worker.prime(first_frame)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 900, 540)

    prev_frame_time = 0.0
    paused = False

    while True:
        if paused:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = False
            continue

        start_time = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        raw_frame = frame.copy()
        visible_tracks, track_count, blob_fps = blob_worker.process(raw_frame)

        frame = draw_tracks(frame, visible_tracks)
        cv2.drawContours(frame, roi_contours, -1, (0, 255, 255), 1)

        try:
            rect = cv2.getWindowImageRect(WIN_NAME)
            win_w, win_h = rect[2], rect[3]
        except cv2.error:
            win_w, win_h = width_orig, height_orig
        if 0 < win_w < MIN_WIN_W or 0 < win_h < MIN_WIN_H:
            win_w = max(win_w, MIN_WIN_W)
            win_h = max(win_h, MIN_WIN_H)
            cv2.resizeWindow(WIN_NAME, win_w, win_h)
        if win_w <= 0 or win_h <= 0:
            win_w, win_h = width_orig, height_orig

        canvas, _, _, _ = make_letterbox(frame, win_w, win_h)
        tech_data, prev_frame_time = get_technical_data(
            prev_frame_time, fps_original, width_orig, height_orig, track_count, blob_fps
        )
        draw_osd(canvas, tech_data, win_w, win_h)
        cv2.imshow(WIN_NAME, canvas)

        processing_time = time.perf_counter() - start_time
        wait_time = max(1, int((frame_interval - processing_time) * 1000))
        key = cv2.waitKey(wait_time) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            paused = True

    cap.release()
    blob_worker.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detector de vehiculos")
    parser.add_argument("--video", default=VIDEO_FILE)
    parser.add_argument("--horizon", type=float, default=0.33)
    args = parser.parse_args()

    main(args.video, args.horizon)
