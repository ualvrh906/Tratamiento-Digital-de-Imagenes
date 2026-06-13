"""
stats.py — Estadísticas del sistema y OSD (On-Screen Display)
=============================================================
Responsabilidades:
  · Calcular FPS de procesamiento
  · Construir el diccionario de datos técnicos
  · Renderizar el panel de información sobre el canvas

No importa ni cv2 directamente para lógica de negocio;
solo lo usa para dibujar texto sobre el canvas.
"""

import time
import datetime
import cv2
import numpy as np


# ──────────────────────────────────────────────────────────
#  CONSTANTES DE LAYOUT
# ──────────────────────────────────────────────────────────

# Anchura de referencia para escalar el tamaño de fuente del OSD.
# A 640 px el texto es legible; en ventanas más anchas escala proporcionalmente.
OSD_REF_WIDTH = 640


# ──────────────────────────────────────────────────────────
#  CÁLCULO DE MÉTRICAS
# ──────────────────────────────────────────────────────────

def get_technical_data(prev_frame_time: float,
                       fps_original: float,
                       width_orig: int,
                       height_orig: int,
                       n_tracks: int,
                       fps_proc_override: float | None = None) -> tuple[dict, float]:
    """
    Calcula las métricas del frame actual.

    Parámetros
    ----------
    prev_frame_time : timestamp del frame anterior (time.time())
    fps_original    : FPS nominal del vídeo fuente
    width_orig      : anchura original del vídeo en píxels
    height_orig     : altura original del vídeo en píxels
    n_tracks        : número de vehículos detectados en este frame

    Retorno
    -------
    (tech_data, now)
      tech_data : diccionario con los campos del OSD
      now       : timestamp actual para usar como prev_frame_time en el siguiente frame
    """
    now = time.time()

    # FPS de procesamiento real (cuántos frames por segundo procesa el código)
    elapsed = now - prev_frame_time
    fps_proc = (
        fps_proc_override
        if fps_proc_override is not None
        else 1.0 / elapsed if prev_frame_time > 0 and elapsed > 1e-6 else 0.0
    )

    tech_data = {
        "timestamp" : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "resolution": f"{width_orig}x{height_orig}",
        "fps_src"   : fps_original,
        "fps_proc"  : int(fps_proc),
        "vehicles"  : n_tracks,
    }
    return tech_data, now


# ──────────────────────────────────────────────────────────
#  RENDERIZADO DEL OSD
# ──────────────────────────────────────────────────────────

def draw_osd(canvas: np.ndarray, tech_data: dict,
             win_w: int, win_h: int) -> None:
    """
    Dibuja el panel de información en la esquina superior derecha del canvas.

    El tamaño de fuente se escala con el ancho de la ventana para que
    el OSD sea legible a cualquier resolución.
    El punto rojo parpadeante indica grabación activa (parpadea cada segundo).

    Parámetros
    ----------
    canvas    : imagen BGR sobre la que se dibuja (modificada in-place)
    tech_data : diccionario devuelto por get_technical_data()
    win_w     : anchura actual de la ventana en píxels
    win_h     : altura actual de la ventana en píxels
    """
    if win_w <= 0 or win_h <= 0:
        return

    # Escala de fuente proporcional al ancho de ventana
    font_scale    = max(0.25, min(0.7, 0.6 * (win_w / OSD_REF_WIDTH)))
    th_shadow     = max(2, int(font_scale * 3))    # grosor sombra
    th_text       = max(1, int(font_scale * 1.5))  # grosor texto principal
    line_h        = max(14, int(win_h * 0.035))    # separación entre líneas
    margin_top    = max(14, int(win_h * 0.04))     # margen desde el borde superior
    padding_right = max(8,  int(win_w * 0.015))    # margen desde el borde derecho

    lines = [
        f"REC  {tech_data['timestamp']}",
        f"RES: {tech_data['resolution']}",
        f"SRC FPS:  {tech_data['fps_src']:.1f}",
        f"BLOBS FPS: {tech_data['fps_proc']}",
        f"VEHICLES: {tech_data['vehicles']}",
    ]

    # Truncar líneas según el ancho disponible
    max_chars   = max(8, int(win_w / (font_scale * 11)))
    first_label = lines[0][:max_chars]

    (tw, _), _ = cv2.getTextSize(first_label,
                                  cv2.FONT_HERSHEY_SIMPLEX, font_scale, th_shadow)
    x_first = win_w - tw - padding_right

    # Punto REC parpadeante
    radio = max(7, int(win_w * 0.007))
    cx    = x_first - radio - max(4, int(radio * 1.2))
    cy    = margin_top - int(radio * 0.15)
    if int(time.time()) % 2 == 0 and cx > 0 and cy > 0:
        cv2.circle(canvas, (cx, cy), radio, (0, 0, 255), -1)

    # Dibujar cada línea con sombra para legibilidad
    for i, line in enumerate(lines):
        td = line[:max_chars]
        (tw, _), _ = cv2.getTextSize(td, cv2.FONT_HERSHEY_SIMPLEX, font_scale, th_shadow)
        xp = win_w - tw - padding_right
        yp = margin_top + (i * line_h)
        if yp > win_h - 5:
            break
        # Sombra (oscura, desplazada 1 px)
        cv2.putText(canvas, td, (xp + 1, yp + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), th_shadow, cv2.LINE_AA)
        # Texto principal (blanco)
        cv2.putText(canvas, td, (xp, yp),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), th_text, cv2.LINE_AA)
