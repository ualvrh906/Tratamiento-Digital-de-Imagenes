import cv2
import numpy as np

def step_watershed_gpu(mask_cpu: np.ndarray, frame_cpu: np.ndarray) -> np.ndarray:
    # 1. Crear el kernel en la CPU (sigue siendo un array de numpy)
    kernel = np.ones((3, 3), np.uint8)
    
    # 2. SUBIR las imágenes de la CPU (RAM) a la GPU (VRAM)
    gpu_mask = cv2.cuda_GpuMat()
    gpu_frame = cv2.cuda_GpuMat()
    gpu_mask.upload(mask_cpu)
    gpu_frame.upload(frame_cpu)
    
    # 3. Crear los filtros de morfología en GPU (se crean una vez, idealmente fuera de la función)
    filter_dilate = cv2.cuda.createMorphologyFilter(cv2.MORPH_DILATE, gpu_mask.type(), kernel, iterations=2)
    filter_erode = cv2.cuda.createMorphologyFilter(cv2.MORPH_ERODE, gpu_mask.type(), kernel, iterations=4)
    
    # 4. EJECUTAR en la GPU
    gpu_sure_bg = filter_dilate.apply(gpu_mask)
    gpu_sure_fg = filter_erode.apply(gpu_mask)
    
    # Restar en GPU
    gpu_unknown = cv2.cuda.subtract(gpu_sure_bg, gpu_sure_fg)
    
    # 5. BAJAR los resultados a la CPU 
    # (Nota: cv2.connectedComponents y cv2.watershed NO están en CUDA, deben correr en CPU)
    sure_fg = gpu_sure_fg.download()
    unknown = gpu_unknown.download()
    
    # 6. Procesamiento que requiere CPU
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    markers = cv2.watershed(frame_cpu, markers)
    
    mask_watershed = np.zeros_like(mask_cpu)
    mask_watershed[markers > 1] = 255
    
    return mask_watershed

if __name__ == "__main__":
    
    video_file = "Video/Autovia_lateral.mp4"
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_file}")
    ret, frame = cap.read()
    mask = np.zeros_like(frame)
    mask = cv2.resize(mask, (640, 480))
    frame = cv2.resize(frame, (640, 480))
    #Cargar imagen
    step_watershed_gpu(mask, frame)