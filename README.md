## Práctica 5. Biometría: Detección y caracterización de caras

Autores: José Miguel Ojeda Hernández (GitHub: https://github.com/JoseOjeda14) y Yenedey Morán Delgado (GitHub: https://github.com/Yenedey36)

# Prototipo 1: Filtro Facial Interactivo en Tiempo Real mediante Biometría y Machine Learning

Este proyecto implementa un sistema de realidad aumentada facial en tiempo real utilizando visión por computador y modelos de aprendizaje automático propios entrenados desde cero. A partir de la detección facial y de puntos clave (*landmarks*) con **MTCNN**, el sistema clasifica el estado de la boca y los ojos del usuario para superponer múltiples capas gráficas dinámicas con transparencia.

---

## Adquisición de Datos y Entrenamiento de los Modelos

Para evitar depender de heurísticas rígidas o cascadas Haar sensibles a cambios de postura e iluminación, se construyeron dos conjuntos de datos propios, `datos_boca.csv` y `datos_ojos.npz`, capturados directamente desde la cámara web con MTCNN y se entrenaron dos clasificadores especializados.

### 1. Entrenamiento del Modelo de Boca (`modelo_boca.pkl`)
Se calcularon dos métricas geométricas normalizadas respecto al ancho y alto del *bounding box* facial para garantizar invariancia frente a la distancia del usuario respecto a la cámara:
* `ancho_boca = (mouth_right_x - mouth_left_x) / width`
* `apertura_boca = (barbilla_y - centro_boca_y) / height`

Con los ejemplos etiquetados, `0`: boca cerrada, `1`: boca abierta, almacenados en `datos_boca.csv`, se entrenó un clasificador **Support Vector Machine** con salida probabilística:

```python
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

df = pd.read_csv("datos_boca.csv")
X = df[["ancho_boca", "apertura_boca"]].values
y = df["etiqueta"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo_boca = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
modelo_boca.fit(X_train, y_train)

joblib.dump(modelo_boca, "modelo_boca.pkl")
```

---

### 2. Recolección y Entrenamiento del Modelo de Ojos (`modelo_ojos.pkl`)
Se recorta una franja rectangular centrada en el punto medio de ambos ojos (`left_eye`, `right_eye`), se redimensiona a `48x16` píxeles y se aplica **ecualización de histograma** antes de aplanarlo a un vector de 768 características. Esto neutraliza cambios bruscos de iluminación ambiental o contraluces.

```python
roi_ojos_norm = cv2.equalizeHist(cv2.resize(roi_ojos, (48, 16)))
vector_ojos = roi_ojos_norm.flatten()
```

Dado que cada muestra contiene 768 píxeles, se construyó un *pipeline* con estandarización, reducción de dimensionalidad mediante **Análisis de Componentes Principales** y un clasificador **SVM calibrado**:

```python
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline

datos = np.load("datos_ojos.npz")
X, y = datos["X"], datos["y"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo_ojos = make_pipeline(
    StandardScaler(),
    PCA(n_components=0.95, random_state=42),
    CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, random_state=42))
)
modelo_ojos.fit(X_train, y_train)

joblib.dump(modelo_ojos, "modelo_ojos.pkl")
```

---

## Lógica de Inferencia y Colocación de Filtros Interactivos

Durante la ejecución en tiempo real se extrae una copia limpia en escala de grises (`gray_limpio`) antes de dibujar ningún gráfico, evitando que los filtros superpuestos contaminen la lectura de los ojos en los fotogramas siguientes.

### 1. Pipa con Lógica de Interruptor
Para evitar que la pipa parpadee mientras se mantiene la boca abierta, se utiliza una variable de memoria, `boca_abierta_anterior` que invierte el estado únicamente en el instante en que se abre la boca, anclando la boquilla a la comisura izquierda:

```python
ancho_boca = (derechobocax - izquierdobocax) / width
apertura_boca = (barbilla_y - centro_boca_y) / height
boca_abierta = (modelo_boca.predict_proba([[ancho_boca, apertura_boca]])[0][1] > 0.50)

if boca_abierta and not boca_abierta_anterior:
    pipa_colocada = not pipa_colocada
boca_abierta_anterior = boca_abierta

if pipa_colocada:
    h_pipa, w_pipa = pipa_img.shape[:2]
    ancho_pipa = int(width * 0.75)
    alto_pipa = int(ancho_pipa * (h_pipa / w_pipa))

    px1 = max(0, int(izquierdobocax - ancho_pipa * 0.75))
    py1 = max(0, int(centro_boca_y - alto_pipa * 0.05))

    if px1 + ancho_pipa < frame.shape[1] and py1 + alto_pipa < frame.shape[0]:
        pipa_redim = cv2.resize(pipa_img, (ancho_pipa, alto_pipa))
        frame = cvzone.overlayPNG(frame, pipa_redim, [px1, py1])
```

### 2. Antifaz y Modo Sueño al Cerrar los Ojos
Cuando el clasificador ocular detecta que los ojos están cerrados, se calcula el punto medio entre ambos ojos, `cx_o`, `cy_o`, para centrar el antifaz dinámicamente y superponer el gorro de dormir si la pipa está activa:

```python
roi_ojos = gray_limpio[oy1:oy2, ox1:ox2]
if roi_ojos.size > 0:
    vec_ojos = cv2.equalizeHist(cv2.resize(roi_ojos, (48, 16))).flatten()
    ojos_cerrados = (modelo_ojos.predict([vec_ojos])[0] == 1)

if ojos_cerrados:
    cx_o = (lx + rx) // 2
    cy_o = (ly + ry) // 2

    h_ant, w_ant = antifaz_img.shape[:2]
    ancho_antifaz = int(width * 1.25)
    alto_antifaz = int(ancho_antifaz * (h_ant / w_ant))

    ax1 = int(cx_o - ancho_antifaz // 2)
    ay1 = int(cy_o - alto_antifaz // 2)

    if ax1 >= 0 and ay1 >= 0:
        antifaz_redim = cv2.resize(antifaz_img, (ancho_antifaz, alto_antifaz))
        frame = cvzone.overlayPNG(frame, antifaz_redim, [ax1, ay1])
```

### 3. Control de Desbordamiento en Elementos Superiores
Para el gorro de dormir y el cabello Super Saiyan, se implementó un recorte dinámico superior cuando la coordenada vertical supera el borde de la ventana (`vy1 < 0`), manteniendo el filtro anclado a la frente sin errores de índice:

```python
if vy1 < 0:
    recorte_arriba = abs(vy1)
    if recorte_arriba < alto_vegeta:
        vegeta_redim = vegeta_redim[recorte_arriba:, :]
        vy1 = 0

if vy1 >= 0 and vy1 + vegeta_redim.shape[0] < frame.shape[0]:
    frame = cvzone.overlayPNG(frame, vegeta_redim, [vx1, vy1])
```

---

### Controles en Ejecución
* **`e`**: Activa / desactiva la superposición de los filtros y la inferencia de los modelos.


### Vídeo de ejemplo:



https://github.com/user-attachments/assets/e40d7ebe-807b-4b17-8a30-b1ed88159c3c



# Prototipo 2: Juego Facial Interactivo (MediaPipe)

### ¿En qué consiste?
Es un minijuego en tiempo real controlado únicamente con los gestos y el movimiento de la boca frente a la webcam:
* Desde la parte superior de la pantalla caen **manzanas verdes** (+10 puntos) y **bombas negras** (-1 vida).
* Un aro indicador sigue en todo momento la posición de la boca del jugador.
* **Mecánica de reacción:** Al **abrir la boca**, el aro se agranda y cambia a color verde. Si una manzana toca el aro con la boca abierta, el jugador se la come y suma puntos. Si una bomba toca la boca abierta, pierde una vida; si mantiene la boca cerrada, las bombas no hacen daño.

### Detalles Técnicos y Uso de Landmarks
El prototipo utiliza el modelo **`FaceLandmarker`** de MediaPipe (`face_landmarker.task`) en modo `LIVE_STREAM` sobre el flujo de vídeo de OpenCV:
* **Seguimiento de la boca:** Se calcula el punto medio entre el **landmark 13** (labio superior) y el **landmark 14** (labio inferior) de la malla facial de 468 puntos.
* **Detección de apertura:** Se habilita `output_face_blendshapes=True` para leer el coeficiente `jawOpen`. Cuando supera el umbral `0.25`, se activa el estado de boca abierta.
* **Mejoras de robustez:**
  * Los objetos se generan en la zona central de la pantalla (entre el 25% y el 75% del ancho) para evitar giros bruscos de perfil que dificulten el seguimiento.
  * Se ajustan `min_face_detection_confidence=0.3` y `min_tracking_confidence=0.3` para mantener la detección estable al moverse.
  * Se conserva la última posición válida de la boca (`boca_x, boca_y`) para evitar parpadeos si se pierde el rostro durante un fotograma.
  * El script incluye descarga automática del archivo `face_landmarker.task` si no se encuentra en el directorio local.

### Controles

| Acción | Control |
| :--- | :--- |
| **Mover el aro** | Mover la cabeza / boca frente a la webcam |
| **Comer fruta** | Abrir la boca (`jawOpen > 0.25`) |
| **Esquivar bomba** | Mantener la boca cerrada o apartar la cara |
| **Reiniciar partida** | Tecla `r` |
| **Salir** | Tecla `Esc` |


### Vídeo de ejemplo:



https://github.com/user-attachments/assets/effd0a76-8998-4b9b-85bb-874cd1bd58a7

