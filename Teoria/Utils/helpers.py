"""
helpers.py — Utilidades de interfaz y visualización
====================================================
Contiene:
  · Editor interactivo de ROI (pincel/goma sobre el primer frame)
  · Carga/guardado de ROI desde disco
  · Letterbox: escala el frame manteniendo el aspect ratio
  · Dibujo de bounding-boxes con etiquetas de vehículo
"""

import os
import cv2
import numpy as np


# ──────────────────────────────────────────────────────────
#  CONFIGURACIÓN DEL EDITOR ROI
# ──────────────────────────────────────────────────────────

BRUSH_RADIUS_DEFAULT = 40   # Radio inicial del pincel en píxels
ROI_FILE_DEFAULT     = "roi_mask.png"


# ──────────────────────────────────────────────────────────
#  EDITOR ROI
# ──────────────────────────────────────────────────────────

def roi_editor(first_frame: np.ndarray, initial_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Abre una ventana interactiva para dibujar la máscara ROI.

    Controles:
      · Botón izquierdo  → pintar (incluir zona)
      · Botón derecho    → goma   (excluir zona)
      · Rueda del ratón  → cambiar tamaño del pincel
      · R                → reiniciar máscara
      · C                → rellenar todo el frame
      · ENTER            → confirmar y cerrar (requiere al menos 1 px pintado)
      · Q                → salir con máscara completa (fallback rápido)

    Retorno
    -------
    Máscara binaria uint8 del mismo tamaño que first_frame.
    """
    h, w    = first_frame.shape[:2]
    mask    = initial_mask.copy() if initial_mask is not None else np.zeros((h, w), dtype=np.uint8)
    drawing = False
    erasing = False
    radius  = [BRUSH_RADIUS_DEFAULT]
    cursor  = [(-1, -1)]

    WIN = "EDITOR ROI  |  IZQ=Pincel  DER=Goma  Rueda=Tamaño  ENTER=OK  R=Reset  C=Todo"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)

    def mouse_cb(event, x, y, flags, _param):
        nonlocal drawing, erasing
        cursor[0] = (x, y)
        if   event == cv2.EVENT_LBUTTONDOWN: drawing = True
        elif event == cv2.EVENT_RBUTTONDOWN: erasing = True
        elif event == cv2.EVENT_LBUTTONUP:   drawing = False
        elif event == cv2.EVENT_RBUTTONUP:   erasing = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            radius[0] = max(5, min(150, radius[0] + (5 if flags > 0 else -5)))
        if   drawing: cv2.circle(mask, (x, y), radius[0], 255, -1)
        elif erasing: cv2.circle(mask, (x, y), radius[0], 0,   -1)

    cv2.setMouseCallback(WIN, mouse_cb)

    while True:
        # Redimensionar máscara si el vídeo cambió de resolución
        if mask.shape[:2] != first_frame.shape[:2]:
            mask = cv2.resize(
                mask,
                (first_frame.shape[1], first_frame.shape[0]),  # (width, height)
                interpolation=cv2.INTER_NEAREST  # importante: no interpolar, es una máscara binaria
            )
        
        # Overlay verde sobre zonas seleccionadas
        overlay        = first_frame.copy()
        green          = np.zeros_like(overlay)
        green[:, :, 1] = 180
        mask_bool      = mask > 0
        overlay[mask_bool] = cv2.addWeighted(overlay, 0.4, green, 0.6, 0)[mask_bool]

        # Contorno de la ROI actual
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

        # Cursor circular con color según modo
        cx, cy = cursor[0]
        if cx >= 0:
            col = (0, 0, 255) if erasing else (0, 100, 255)
            cv2.circle(overlay, (cx, cy), radius[0], col, 2)
            cv2.circle(overlay, (cx, cy), 2,          col, -1)

        # Texto de estado
        info_lines = [
            f"Pincel: {'GOMA' if erasing else 'PINTAR'}  |  Radio: {radius[0]}px",
            f"Zona ROI: {int(mask_bool.sum() / (h * w) * 100)}% del frame",
        ]
        for i, txt in enumerate(info_lines):
            cv2.putText(overlay, txt, (10, 35 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0),      3, cv2.LINE_AA)
            cv2.putText(overlay, txt, (10, 35 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WIN, overlay)
        key = cv2.waitKey(16) & 0xFF
        if   key == 13 and mask_bool.any(): break   # ENTER
        elif key == ord("r"):               mask[:] = 0
        elif key == ord("c"):               mask[:] = 255
        elif key == ord("q"):               mask[:] = 255; break

    cv2.destroyWindow(WIN)
    return mask


def load_or_create_roi(first_frame: np.ndarray,
                       roi_file: str = ROI_FILE_DEFAULT) -> np.ndarray:
    """
    Carga la ROI desde disco si existe y es compatible con el frame.
    Si no existe o el tamaño no coincide, abre el editor.

    Al confirmar una ROI nueva la guarda automáticamente en roi_file.
    """
    h, w = first_frame.shape[:2]

    if os.path.exists(roi_file):
        saved = cv2.imread(roi_file, cv2.IMREAD_GRAYSCALE)
        if saved is not None and saved.shape == (h, w):
            # Previsualización de la ROI guardada
            WIN = "ROI guardada — ENTER para usar | E para editar"
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN, 960, 540)

            overlay        = first_frame.copy()
            green          = np.zeros_like(overlay)
            green[:, :, 1] = 180
            mb             = saved > 0
            overlay[mb]    = cv2.addWeighted(overlay, 0.4, green, 0.6, 0)[mb]
            c, _ = cv2.findContours(saved, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, c, -1, (0, 255, 0), 2)
            cv2.putText(overlay, "ENTER = usar esta ROI  |  E = editar",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0),      3, cv2.LINE_AA)
            cv2.putText(overlay, "ENTER = usar esta ROI  |  E = editar",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255),  1, cv2.LINE_AA)
            cv2.imshow(WIN, overlay)
            key = cv2.waitKey(0) & 0xFF
            try:
                cv2.destroyWindow(WIN)
            except cv2.error:
                pass # La ventana ya fue cerrada manualmente
            
            if key != ord("e"):
                return saved   # usar la guardada

    # Editar la ROI existente o crear una nueva y guardarla
    mask = roi_editor(first_frame, initial_mask=saved if 'saved' in locals() else None)
    cv2.imwrite(roi_file, mask)
    return mask


# ──────────────────────────────────────────────────────────
#  LETTERBOX
# ──────────────────────────────────────────────────────────

def make_letterbox(frame: np.ndarray,
                   win_w: int,
                   win_h: int) -> tuple[np.ndarray, int, int, float]:
    """
    Escala el frame para que quepa en (win_w × win_h) preservando el
    aspect ratio.  Rellena con negro en los bordes sobrantes (letterbox).

    Retorno
    -------
    (canvas, offset_x, offset_y, escala)
      canvas   : imagen BGR de tamaño exacto win_w × win_h
      offset_x : píxels de relleno horizontal (margen izquierdo)
      offset_y : píxels de relleno vertical   (margen superior)
      escala   : factor de escala aplicado
    """
    if win_w <= 0 or win_h <= 0:
        return frame.copy(), 0, 0, 1.0

    src_h, src_w = frame.shape[:2]
    escala  = min(win_w / src_w, win_h / src_h)
    new_w   = int(src_w * escala)
    new_h   = int(src_h * escala)
    resized = cv2.resize(frame, (new_w, new_h))
    canvas  = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    ox      = (win_w - new_w) // 2
    oy      = (win_h - new_h) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = resized
    return canvas, ox, oy, escala


# ──────────────────────────────────────────────────────────
#  DIBUJO DE TRACKS
# ──────────────────────────────────────────────────────────

def draw_tracks(frame: np.ndarray, tracks: list) -> np.ndarray:
    """
    Dibuja los bounding-boxes y etiquetas de los vehículos detectados.

    Cada track se pinta con el color de su clase.
    La etiqueta muestra 'TIPO ID' con fondo del mismo color para legibilidad.

    Parámetros
    ----------
    frame  : imagen BGR sobre la que se dibuja (modificada in-place)
    tracks : lista de [x1, y1, x2, y2, id, nombre, color_BGR, lost_flag]

    Retorno
    -------
    El mismo frame con los tracks dibujados.
    """
    for track in tracks:
        x1, y1, x2, y2, track_id, v_name, color = track[:7]
        is_lost = track[7] if len(track) > 7 else False

        # Si está perdido (siendo seguido por la CNN / modo predicción), podemos cambiar el color o etiqueta
        if is_lost:
            label = f"{v_name} {track_id} (CNN)"
            # Color naranja/alerta para CNN
            color_to_draw = (0, 165, 255)
        else:
            label = f"{v_name} {track_id}"
            color_to_draw = color

        # Bounding-box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_to_draw, 2)

        # Etiqueta con fondo de color
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - lh - 6), (x1 + lw + 4, y1), color_to_draw, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return frame
