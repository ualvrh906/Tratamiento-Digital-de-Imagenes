import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

MIN_AREA_HORIZON = 5
MIN_AREA_FRONT = 1000


def step_apply_roi(img: np.ndarray,
                   roi_mask: np.ndarray | None) -> np.ndarray:
    """
    Aplica la mascara ROI. Si no hay ROI definida devuelve la imagen intacta.
    """
    if roi_mask is None:
        return img
    return cv2.bitwise_and(img, img, mask=roi_mask)


def step_motion_gradient(gray_curr: np.ndarray,
                         gray_prev: np.ndarray) -> np.ndarray:
    """
    Diferencia absoluta entre frames ya filtrados.
    """
    return cv2.absdiff(gray_curr, gray_prev)


def step_mog2(frame_roi: np.ndarray,
              mog2: cv2.BackgroundSubtractorMOG2) -> np.ndarray:
    """
    Aplica el sustractor de fondo MOG2 al frame con ROI aplicada.
    Devuelve la mascara binaria (sin sombras: umbral > 200).
    """
    fgmask = mog2.apply(frame_roi)
    _, mask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    return mask


def step_knn(frame_roi: np.ndarray,
             knn: cv2.BackgroundSubtractorKNN) -> np.ndarray:
    """
    Aplica KNN al frame con ROI aplicada y elimina sombras.
    """
    fgmask = knn.apply(frame_roi)
    _, mask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    return mask


def step_bg_fill(mask_mog: np.ndarray, mask_knn: np.ndarray) -> np.ndarray:
    """
    Combina las mascaras de MOG2 y KNN mediante una operacion OR.
    """
    return cv2.bitwise_or(mask_mog, mask_knn)


def step_process_contours(anchor_mask: np.ndarray,
                           confirm_mask: np.ndarray,
                           min_area: int = 100,
                           pad: int = 10,
                           min_overlap_px: int = 4) -> np.ndarray:
    """
    Procesa los contornos de la mascara ancla y los confirma con la mascara confirmador.
    Devuelve la mascara con los blobs confirmados.
    Usa slicing local (ROI por bbox) en vez de mascaras de imagen completa.
    """
    fused = np.zeros_like(anchor_mask)
    h_img, w_img = anchor_mask.shape

    contours, _ = cv2.findContours(
        anchor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        
        # Descartar contornos muy finos (lineas de la carretera o bordes)
        if min(w, h) < 8:
            continue
            
        aspect_ratio = w / float(h) if h > 0 else 0
        # Descartar formas demasiado horizontales o demasiado verticales
        if aspect_ratio > 2.5 or aspect_ratio < 0.25:
            continue
            
        # Descartar líneas diagonales: su caja es cuadrada pero ocupan muy poca área de la misma (Extent)
        extent = cv2.contourArea(cnt) / (w * h) if w * h > 0 else 0
        if extent < 0.18:
            continue

        # Coordenadas de la sub-región con padding
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        rh, rw = y2 - y1, x2 - x1

        # Confirmación: contar píxeles del confirmador solo en la sub-región
        overlap_px = cv2.countNonZero(confirm_mask[y1:y2, x1:x2])

        if overlap_px >= min_overlap_px:
            # Dibujar el contorno del ancla completo y relleno directamente en la máscara completa
            cv2.drawContours(fused, [cnt], -1, 255, cv2.FILLED)

    return fused


def step_fusion(mask_mog: np.ndarray,
                mask_knn: np.ndarray,
                mask_diff: np.ndarray,
                min_overlap_px: int = 12,
                min_area: int = 200,
                pad: int = 0) -> np.ndarray:
    """
    Fusión por votación a nivel de blob.
    
    MOG2 y KNN se combinan como un único voto (bg_fill).
    Cada blob se extrae de cada método y se acepta si al menos
    uno de los otros dos lo confirma con solapamiento mínimo.
    
    - Blob de absdiff: se acepta si bg_fill lo confirma
    - Blob de bg_fill: se acepta si absdiff lo confirma
    Los dos votos son simétricos, ninguno es ancla fija.
    """
    # MOG2 y KNN votan como uno solo
    bg_fill = step_bg_fill(mask_mog, mask_knn)

    # Pasada 1: absdiff como ancla, bg_fill como confirmador
    fused_p1 = step_process_contours(mask_diff, bg_fill, min_area, pad, min_overlap_px)

    # Pasada 2: bg_fill como ancla, absdiff como confirmador
    fused_p2 = step_process_contours(bg_fill, mask_diff, min_area, pad, min_overlap_px)

    return cv2.bitwise_or(fused_p1, fused_p2)


# Cache de kernel para step_morphology (se calcula una vez por resolución)
_morph_cache: dict = {}

def step_morphology(mask: np.ndarray) -> np.ndarray:
    """
    Cierre fino para unir pequenos cortes y relleno de huecos internos,
    siguiendo la silueta real sin crear pegotes (sin usar convex hull).
    Cachea el kernel para evitar recalcularlo en cada llamada.
    """
    h, w = mask.shape
    
    if w not in _morph_cache:
        s = w / 1920.0
        k_size = max(3, int(5 * s))
        if k_size % 2 == 0:
            k_size += 1
        _morph_cache[w] = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size)),
            int(50 * (s ** 2)),
        )
    
    kernel, fill_thresh = _morph_cache[w]

    # 1. Cierre muy fino para conectar pequeñas grietas en el borde
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 2. Rellenar el interior de los contornos externos (no agranda la figura)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = np.zeros_like(mask)
    
    for cnt in contours:
        if cv2.contourArea(cnt) > fill_thresh:
            cv2.drawContours(result, [cnt], -1, 255, cv2.FILLED)

    return result



def step_watershed(mask: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """
    Algoritmo watershed suave para separar vehiculos juntos.
    Se usa una erosion ligera en lugar de un maximo global de distancia,
    lo que evita que desaparezcan los vehiculos mas pequenos.   
    """
    # Sustituye tu kernel de unos por este elíptico
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # Fondo seguro (dilatacion para atrapar bordes reales)
    sure_bg = cv2.dilate(mask, kernel, iterations=2)

    # Primer plano seguro (erosion suave para separar coches, sin borrarlos)
    sure_fg = cv2.erode(mask, kernel, iterations=3)

    # Region desconocida (bordes)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Etiquetado
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(frame, markers)

    mask_watershed = np.zeros_like(mask)
    mask_watershed[markers > 1] = 255

    return mask_watershed 

def step_extract_detections(mask: np.ndarray, min_area: int = 80) -> list[list[int]]:
    """
    Extrae bounding boxes de una máscara binaria, descartando contornos cuyo
    área real sea menor que min_area y suprimiendo cajas anidadas.
    """
    detections = []
    
    # 1. Encontrar contornos externos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        # Calcular el área REAL del contorno
        area = cv2.contourArea(cnt)
        
        # Descartar si está por debajo del umbral
        if area < min_area:
            continue
            
        # Obtener la caja delimitadora (Bounding Box)
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Descartar formas no vehiculares (muy anchas y bajas, o muy estrechas y altas)
        aspect_ratio = w / float(h) if h > 0 else 0
        if aspect_ratio > 2.5 or aspect_ratio < 0.25:
            continue
            
        detections.append([x, y, x + w, y + h])

    # 2. Ordenar de mayor a menor área de caja para la supresión de anidados
    final_detections = []
    detections.sort(key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), reverse=True)

    # 3. Filtrar cajas anidadas (Non-Maximum Suppression simplificado con margen de 5px)
    for box_a in detections:
        is_nested = False
        for box_b in final_detections:
            if (
                box_a[0] >= box_b[0] - 5
                and box_a[1] >= box_b[1] - 5
                and box_a[2] <= box_b[2] + 5
                and box_a[3] <= box_b[3] + 5
            ):
                is_nested = True
                break

        if not is_nested:
            final_detections.append(box_a)

    return final_detections


def detect_blobs(frame: np.ndarray,
                 roi_mask: np.ndarray | None,
                 frame_h: int,
                 horizon_y: int,
                 min_area: int = 800,
                 prev_frame: np.ndarray | None = None,
                 mog2: cv2.BackgroundSubtractorMOG2 | None = None,
                 knn: cv2.BackgroundSubtractorKNN | None = None,
                 executor: ThreadPoolExecutor | None = None) -> list[list[int]]:
    """
    Ejecuta el pipeline de segmentacion y devuelve la lista de detecciones.
    Combina MOG2 (forma del vehiculo) con absdiff (confirmacion de movimiento)
    mediante fusion a nivel de blob.
    
    Si se pasa un executor externo se reutiliza; si no, se crea uno temporal.
    """
    prev_frame_roi = frame if prev_frame is None else prev_frame
    frame_roi = step_apply_roi(frame, roi_mask)

    gray_curr = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    gray_curr_filtered = cv2.medianBlur(gray_curr, 3)

    gray_prev = cv2.cvtColor(prev_frame_roi, cv2.COLOR_BGR2GRAY)
    gray_prev_filtered = cv2.medianBlur(gray_prev, 3) if prev_frame is not None else gray_curr_filtered
  
    # mask_diff: movimiento puro por diferencia de frames
    def calc_diff():
        motion = step_motion_gradient(gray_curr_filtered, gray_prev_filtered)
        _, mask = cv2.threshold(motion, 20, 255, cv2.THRESH_BINARY)
        return step_morphology(mask)

    # mask_mog: sustraccion de fondo MOG2
    def calc_mog():
        if mog2 is not None:
            return step_morphology(step_mog2(frame_roi, mog2))
        return None

    # mask_knn: segundo sustractor de fondo para contrastar con MOG2
    def calc_knn():
        if knn is not None:
            return step_morphology(step_knn(frame_roi, knn))
        return None

    def _run_parallel(ex: ThreadPoolExecutor):
        f_diff = ex.submit(calc_diff)
        f_mog  = ex.submit(calc_mog)
        f_knn  = ex.submit(calc_knn)
        return f_diff.result(), f_mog.result(), f_knn.result()

    if executor is not None:
        mask_diff_morph, mask_mog_result, mask_knn_result = _run_parallel(executor)
    else:
        with ThreadPoolExecutor(max_workers=3) as ex:
            mask_diff_morph, mask_mog_result, mask_knn_result = _run_parallel(ex)

    mask_mog = mask_mog_result if mask_mog_result is not None else mask_diff_morph
    mask_knn = mask_knn_result if mask_knn_result is not None else mask_diff_morph

    # Fusion triple a nivel de blob: MOG2, KNN y absdiff.
    mask_fused = step_fusion(mask_mog, mask_knn, mask_diff_morph)

    # Watershed ligero para separar vehiculos solapados antes del tracker
    #mask_water = step_watershed(mask_fused, frame_roi)
    # Watershed no tiene tan buenos resultados como se esperaba

    return step_extract_detections(mask_fused)


class VehicleTracker:
    """
    Tracker ligero basado en combinacion de Intersection over Union (IoU) 
    y distancia euclidea de centroides.
    """

    def __init__(self,
                 max_age: int = 20,
                 min_hits: int = 2,
                 score_threshold: float = 0.3,
                 max_dist: float = 100.0,
                 classify_after: int = 8,
                 classifier=None):
        self.max_age = max_age
        self.min_hits = min_hits
        self.score_threshold = score_threshold
        self.max_dist = max_dist
        self.classify_after = classify_after
        self.classifier = classifier
        self.tracks: list[dict] = []
        self.next_id = 1

    @staticmethod
    def _match_score(a: list[int], b: list[int], max_dist: float) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        
        # 1. Calcular IoU
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        iou = inter / union if union > 0 else 0.0

        # 2. Calcular distancia normalizada de centroides
        cxa = (ax1 + ax2) / 2.0
        cya = (ay1 + ay2) / 2.0
        cxb = (bx1 + bx2) / 2.0
        cyb = (by1 + by2) / 2.0
        dist = np.sqrt((cxa - cxb)**2 + (cya - cyb)**2)
        
        # 0.0 (lejos) a 1.0 (mismo punto)
        dist_norm = max(0.0, 1.0 - (dist / max_dist))

        # 3. Puntuacion combinada
        return 0.5 * iou + 0.5 * dist_norm

    def update(self,
               detections: list[list[int]],
               frame_h: int,
               horizon_y: int,
               roi_y_min: int = 0,
               roi_y_max: int = 1080,
               frame: np.ndarray | None = None) -> list:
        for t in self.tracks:
            t["age"] += 1
            t["frames"] += 1

        matched_d: set[int] = set()

        if self.tracks and detections:
            score_mat = np.zeros((len(self.tracks), len(detections)))
            for ti, t in enumerate(self.tracks):
                for di, d in enumerate(detections):
                    score_mat[ti, di] = self._match_score(t["box"], d, self.max_dist)

            while score_mat.max() >= self.score_threshold:
                ti, di = np.unravel_index(score_mat.argmax(), score_mat.shape)
                t_ref = self.tracks[ti]
                d_box = detections[di]
                
                area = (d_box[2] - d_box[0]) * (d_box[3] - d_box[1])
                t_ref.update({"box": d_box, "age": 0})
                t_ref["hits"] += 1
                
                if "area_history" not in t_ref:
                    t_ref["area_history"] = []
                t_ref["area_history"].append(area)
                
                if len(t_ref["area_history"]) > 5:
                    old_area = t_ref["area_history"].pop(0)
                    if old_area > 0:
                        if abs(area - old_area) / old_area > 0.30:
                            t_ref["needs_reclassify"] = True
                            t_ref["area_history"] = [area]

                matched_d.add(di)
                score_mat[ti, :] = 0
                score_mat[:, di] = 0

        for di, d in enumerate(detections):
            if di not in matched_d:
                self.tracks.append({
                    "id": self.next_id,
                    "box": d,
                    "age": 0,
                    "hits": 1,
                    "frames": 1,
                    "v_name": "VEHICULO",
                    "color": (0, 255, 0),
                    "classified": False,
                    "classifying": False,
                    "needs_reclassify": False,
                    "area_history": [(d[2] - d[0]) * (d[3] - d[1])],
                })
                self.next_id += 1

        for t in self.tracks:
            # Si el track se ha perdido en este frame (age > 0)
            if t["age"] > 0:
                y1 = t["box"][1]
                y2 = t["box"][3]
                # Si está cerca del borde superior (50px) o inferior (20px) de la ROI
                if y1 <= roi_y_min + 50 or y2 >= roi_y_max - 20:
                    # Descartar inmediatamente marcándolo con edad superior al límite
                    t["age"] = self.max_age + 1

        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]

        return [
            t["box"] + [t["id"], t["v_name"], t["color"], t["age"] > 0]
            for t in self.tracks
            if t["hits"] >= self.min_hits
            and t["age"] <= self.max_age
        ]


