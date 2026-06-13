"""
classifier.py — Clasificador CNN de vehículos
===============================================
Carga el modelo entrenado (.keras) una sola vez y expone una función
rápida para clasificar recortes de bounding-box en tiempo real.

Clases (orden alfabético de las carpetas del dataset):
  0: bus
  1: camion
  2: coche
  3: furgoneta
  4: moto
"""

import os
import cv2
import numpy as np
from threading import Thread, Lock
from queue import Queue, Empty

# ── Intentar cargar TensorFlow; si no está disponible, modo fallback ──
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Silenciar logs de TF
    import tensorflow as tf
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False

# ── Configuración ──
IMG_SIZE = (128, 128)

# Mapa de clases: índice → (nombre corto para OSD, color BGR)
CLASS_MAP = {
    0: ("BUS",        (255, 0, 255)),   # Magenta
    1: ("CAMION",     (0, 140, 255)),   # Naranja
    2: ("COCHE",      (0, 255,   0)),   # Verde
    3: ("FURGONETA",  (255, 200, 0)),   # Cian/Azul claro
    4: ("MOTO",       (0, 255, 255)),   # Amarillo
}
# Umbral mínimo de confianza para aceptar la predicción
CONFIDENCE_THRESHOLD = 0.55


class VehicleClassifier:
    """
    Wrapper que carga el modelo Keras una sola vez y clasifica
    recortes BGR de vehículos.
    
    Soporta clasificación síncrona (classify_crop) y asíncrona
    (submit_crop / collect_results) para no bloquear el pipeline TDI.
    """

    def __init__(self, model_path: str = "clasificador_vehiculos_tradicional.keras"):
        self.model = None
        self.available = False
        
        # Cola y hilo para clasificación asíncrona
        self._queue: Queue = Queue()
        self._results: list = []
        self._results_lock = Lock()
        self._worker: Thread | None = None

        if not _TF_AVAILABLE:
            print("[CLASSIFIER] TensorFlow no disponible – clasificación desactivada.")
            return

        abs_path = os.path.abspath(model_path)
        if not os.path.exists(abs_path):
            print(f"[CLASSIFIER] Modelo no encontrado en '{abs_path}' – clasificación desactivada.")
            return

        print(f"[CLASSIFIER] Cargando modelo desde '{abs_path}' ...")
        self.model = tf.keras.models.load_model(abs_path)
        self.available = True
        print("[CLASSIFIER] Modelo cargado correctamente.")
        
        # Arrancar hilo de clasificación en segundo plano
        self._worker = Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _preprocess(self, frame: np.ndarray, bbox: list[int]) -> np.ndarray | None:
        """
        Recorta y preprocesa el crop del bounding-box.
        Devuelve el tensor listo para el modelo o None si el crop no es válido.
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return None

        crop = frame[y1:y2, x1:x2]
        crop_resized = cv2.resize(crop, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
        return np.expand_dims(crop_rgb, axis=0).astype(np.float32)

    def _infer(self, input_tensor: np.ndarray) -> tuple[str, tuple[int, int, int]]:
        """
        Ejecuta la inferencia directa con model() en vez de model.predict()
        para evitar el overhead de Keras (callbacks, batching, logging).
        """
        fallback = ("VEHICULO", (0, 255, 0))
        
        predictions = self.model(input_tensor, training=False)
        probs = predictions[0].numpy()
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])

        if confidence < CONFIDENCE_THRESHOLD:
            return fallback

        name, color = CLASS_MAP.get(class_idx, fallback)
        return name, color

    # ── Clasificación síncrona (retrocompatible) ──

    def classify_crop(self, frame: np.ndarray, bbox: list[int]) -> tuple[str, tuple[int, int, int]]:
        """
        Clasificación síncrona: recorta, preprocesa e infiere en el acto.
        """
        fallback = ("VEHICULO", (0, 255, 0))

        if not self.available or self.model is None:
            return fallback

        input_tensor = self._preprocess(frame, bbox)
        if input_tensor is None:
            return fallback

        return self._infer(input_tensor)

    # ── Clasificación asíncrona (hilo dedicado) ──

    def _worker_loop(self):
        """
        Bucle del hilo de clasificación. Consume tareas de la cola
        y deposita resultados en _results protegido por lock.
        """
        while True:
            try:
                track_id, input_tensor = self._queue.get(timeout=1.0)
            except Empty:
                continue

            try:
                result = self._infer(input_tensor)
            except Exception as exc:
                print(f"[CLASSIFIER] Error clasificando track {track_id}: {exc}")
                result = ("VEHICULO", (0, 255, 0))

            with self._results_lock:
                self._results.append((track_id, result))

    def submit_crop(self, track_id: int, frame: np.ndarray, bbox: list[int]) -> bool:
        """
        Encola un crop para clasificar en segundo plano.
        Devuelve True si se encoló correctamente, False si se descartó.
        """
        if not self.available or self.model is None:
            return False

        input_tensor = self._preprocess(frame, bbox)
        if input_tensor is None:
            return False

        self._queue.put((track_id, input_tensor))
        return True

    def collect_results(self) -> list[tuple[int, tuple[str, tuple[int, int, int]]]]:
        """
        Recoge todos los resultados pendientes de la cola de clasificación.
        Devuelve lista de (track_id, (nombre, color)).
        """
        with self._results_lock:
            results = self._results.copy()
            self._results.clear()
        return results
