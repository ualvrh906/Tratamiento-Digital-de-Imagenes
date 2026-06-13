import cv2

# Intenta abrir el archivo que tienes en la carpeta
cap = cv2.VideoCapture('video_trafico.mp4')

if not cap.isOpened():
    print("Error: OpenCV no puede leer el archivo. Probablemente esté corrupto o falte el backend de FFMPEG.")
else:
    print("¡Éxito! OpenCV lee el vídeo correctamente.")
    ret, frame = cap.read()
    if ret:
        cv2.imshow("Prueba de lectura", frame)
        cv2.waitKey(0)
cap.release()
cv2.destroyAllWindows()