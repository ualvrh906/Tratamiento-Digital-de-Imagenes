# Proyecto - Tratamiento de Digital de Imágenes (TDI)

Este repositorio contiene los dos proyectos principales desarrollados para la asignatura de **Tratamiento Digital de Imágenes (TDI)**. El repositorio está dividido en dos grandes bloques: una aplicación de Inteligencia Artificial para la detección y clasificación de vehículos (Teoría) y un software de procesamiento clásico para el reescalado de imágenes mediante diferentes algoritmos de interpolación (Práctica).

---

## 📂 Estructura del Repositorio

* `./Teoria/` - Proyecto de Detección y Clasificación de Vehículos (TDI + IA).
* `./Practica/` - Proyecto de Reescalado e Interpolación de Imágenes (C++).

---

## 🚗 1. Detección y Clasificación de Vehículos (TDI + IA)
**Ubicación:** `📂 ./Teoria/`

Este proyecto combina técnicas de visión artificial clásica y aprendizaje profundo (Deep Learning) para localizar y clasificar vehículos en flujo de vídeo en tiempo real. 

### ⚙️ Funcionamiento del Pipeline
1.  **Detección y Extracción (OpenCV):** Se utilizan algoritmos de procesamiento de imagen clásico para detectar movimiento, establecer regiones de interés (ROI) y recortar los vehículos de la imagen general.
2.  **Generación del Dataset:** Los recortes optimizados mediante OpenCV se utilizaron para construir y etiquetar un **dataset propio y personalizado**.
3.  **Clasificación (TensorFlow/CNN):** Una Red Neuronal Convolucional (CNN) diseñada desde cero y entrenada con el dataset propio se encarga de clasificar el tipo de vehículo detectado.

### 🛠️ Tecnologías Utilizadas
* **Python 3.12**
* **OpenCV 4.9** 
* **TensorFlow / Keras 2.16** Para el diseño, entrenamiento y ejecución de la CNN.
* **NumPy 1.26** 

### 🚀 Ejecución
Para iniciar el sistema de detección y clasificación:
```bash
cd Teoria
pip install -r requirements.txt
python main.py
```

## 🖼️ 2. Reescalado e Interpolación de Imágenes
**Ubicación:** `📂 ./Practica/`

Este bloque se centra en el procesamiento digital de imágenes clásico, implementando desde cero en **C++** varios algoritmos de interpolación espacial para el cambio de resolución (reescalado) de imágenes, analizando el impacto de cada método en la calidad final.

### 🔄 Algoritmos Implementados
El software permite reescalar imágenes utilizando los siguientes métodos:

* **Vecino más cercano (Nearest Neighbor):** Asigna el valor del píxel más próximo. Es el método más rápido, pero genera un pixelado muy evidente (efecto *"aliasing"* o dientes de sierra) al aumentar la resolución.
* **Bilineal:** Realiza una interpolación lineal en dos direcciones (horizontal y vertical) basada en los **4 píxeles** más cercanos. El resultado es más suave, aunque puede perder algo de nitidez.
* **Bicúbica:** Utiliza una interpolación de tercer grado considerando un entorno de **16 píxeles** colindantes. Ofrece un equilibrio óptimo con bordes notablemente más nítidos que la interpolación bilineal.
* **Lanczos:** Muestreo de alta calidad basado en la función *sinc* ponderada, evaluando un entorno de **36 píxeles** (o más, según el parámetro de escala). Es el método ideal para mantener el máximo detalle posible y reducir artefactos visuales o borrosidad.
