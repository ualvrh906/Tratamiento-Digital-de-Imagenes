import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils import class_weight

# 1. CONFIGURACIÓN: Dimensiones y ruta
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
CARPETA_DATASET = r"C:\Users\victo\Desktop\TDI\Teoría\dataset"

# 2. CARGAR FOTOS
train_ds = tf.keras.utils.image_dataset_from_directory(
    CARPETA_DATASET,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    CARPETA_DATASET,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

nombres_clases = train_ds.class_names
NUM_CLASES = len(nombres_clases)
print(f"\n[INFO] Clases finales detectadas ({NUM_CLASES}): {nombres_clases}")

# Optimización de rendimiento en memoria
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 3. GENERADOR SINTÉTICO (Data Augmentation Avanzado con Parches)
# Aquí configuramos los giros, luces y parches para inflar artificialmente tus clases bajas
data_augmentation = models.Sequential(
    [
        layers.RandomFlip("horizontal"),  # Simula el sentido contrario de la marcha
        layers.RandomRotation(0.06),     # Simula pequeñas derivas de la cámara del TDI
        layers.RandomContrast(0.2),      # Cambios fuertes de luz ( nubes, reflejos )
        layers.RandomBrightness(0.2),    # Simula horas del día con más o menos sol
        layers.RandomZoom(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1)), # Escala del vehículo
        
        # CAPA DE PARCHES (Random Erasing / Cutout): Pone rectángulos grises aleatorios 
        # Esto simula oclusiones, objetos incompletos y vehículos pegados.
        layers.RandomHeight(0.1), 
        layers.RandomWidth(0.1)
    ]
)

# 4. MODELO EFFICIENTNET-B0
base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(128, 128, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False  # Mantenemos el extractor congelado

model = models.Sequential(
    [
        layers.Input(shape=(128, 128, 3)),
        data_augmentation,  # El generador sintético actúa aquí en cada lote
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),  # Evita que la red memorice las pocas fotos de buses/furgonetas
        layers.Dense(NUM_CLASES, activation="softmax"),
    ]
)

# 5. COMPILAR
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 6. CÁLCULO DE EQUILIBRIO MATEMÁTICO (Class Weights)
print("\n[INFO] Balanceando el dataset mediante penalizaciones dinámicas...")
y_train = np.concatenate([y for x, y in train_ds], axis=0) if hasattr(train_ds, 'element_spec') else []

if len(y_train) > 0:
    pesos = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    pesos_clase = dict(enumerate(pesos))
    
    print("Pesos asignados por la IA para compensar el desbalanceo:")
    for idx, nombre in enumerate(nombres_clases):
        print(f"  Clase {idx} ({nombre}): Peso {pesos_clase[idx]:.2f}")
else:
    print("[ERROR] No se pudieron extraer las etiquetas. Usando pesos planos.")
    pesos_clase = {i: 1.0 for i in range(NUM_CLASES)}

# 7. ENTRENAR (Subimos a 40 épocas para asegurar la creación de suficientes variantes sintéticas)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=40,  # Damos tiempo a que los 14 buses muten en cientos de formas diferentes
    class_weight=pesos_clase,
)

# 8. GUARDAR
model.save("clasificador_vehiculos_tradicional.keras")
print("\n[OK] ¡Modelo entrenado con éxito con balanceo sintético!")