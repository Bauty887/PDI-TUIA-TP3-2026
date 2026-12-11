# Trabajo Práctico N° 3 - Procesamiento de Imágenes I (2026, 2° semestre)

Tecnicatura Universitaria en Inteligencia Artificial - Facultad de Ciencias Exactas, Ingeniería y Agrimensura - Universidad Nacional de Rosario.

Integrantes: Valentín Cura, Bautista Cortinas y Franco Maragliano.

Resolución en Python del problema de **detección de carril** en los videos `ruta_1.mp4` y `ruta_2.mp4`:

| Problema | Script | Descripción |
|---|---|---|
| Detección de carril | `Problema.py` | Detecta las dos líneas que delimitan el carril (A) y genera un video por cada entrada con esas líneas resaltadas en azul (B) |

El informe con el problema, el fundamento teórico, las decisiones tomadas, las capturas de las etapas y los resultados está en `informe_TP3.pdf`.

## Contenido del repositorio

```
.
├── Problema.py                 script de la solución
├── README.md
├── informe_TP3.pdf             informe
├── TUIA_PDI_TP3_2026_C2.pdf    enunciado
├── ruta_1.mp4                  video de entrada
├── ruta_2.mp4                  video de entrada
└── salidas/                    lo genera el script (ver "Salidas")
    ├── ruta_1_carril.mp4
    ├── ruta_2_carril.mp4
    └── figuras/                figuras que muestra el script (las mismas del informe)
        ├── pasos_ruta_<n>_1.png ... pasos_ruta_<n>_5.png
        ├── detalle_suavizado_ruta_<n>.png
        ├── frames_ruta_<n>_1.png, frames_ruta_<n>_2.png
        └── posicion_ruta_<n>.png
```

El repositorio contiene solo archivos `.mp4`, `.png`, `.py`, `.pdf` y `.md`. Los videos de entrada están en la raíz, junto al script, y los resultados se guardan en `salidas/` (la carpeta se crea si no existe).

## Requisitos y versiones verificadas

El proyecto se ejecutó y verificó con:

| Elemento | Versión |
|---|---|
| Python | 3.13.14 |
| numpy | 2.5.2 |
| opencv-python | 5.0.0.93 (`cv2.__version__` = 5.0.0) |
| matplotlib | 3.11.1 |

El módulo `os` forma parte de la biblioteca estándar de Python.

Instalación sugerida en un entorno virtual:

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows
# source .venv/bin/activate        # Linux/macOS
pip install numpy==2.5.2 opencv-python==5.0.0.93 matplotlib==3.11.1
```

## Ejecución

Desde la carpeta del repositorio:

```bash
python Problema.py
```

Las rutas se arman respecto de la carpeta del script, así que se puede ejecutar desde cualquier directorio. Para cada video el script:

1. Informa por terminal las dimensiones, los fps y la cantidad de frames.
2. Procesa todos los frames, graba el video de salida y lo muestra en una ventana mientras se procesa. La tecla `q` cierra la ventana pero **no** corta el procesamiento: el video se graba completo igual.
3. Informa por terminal cuántos frames se procesaron, en cuántos se detectó cada línea, en cuántos se mantuvo la del frame anterior, el salto máximo de cada recta entre frames consecutivos y la verificación del video guardado (se vuelve a abrir y se cuentan sus frames).
4. Informa los valores intermedios sobre un frame de ejemplo (frame 60): pixels de borde, segmentos de Hough, segmentos asignados a cada línea y las rectas finales.
5. Muestra y guarda en `salidas/figuras/` las 10 etapas del procesamiento sobre el frame 60, de a dos por figura, grandes y una debajo de la otra; un detalle ampliado del efecto del filtro gaussiano sobre Canny; cuatro frames del video de salida y la posición de cada recta a lo largo del video.

Al terminar quedan abiertas las figuras; el script termina al cerrarlas. En un entorno sin pantalla se puede definir la variable `MPLBACKEND=Agg` y poner `MOSTRAR_VIDEO = False` al inicio del script: los videos y las figuras se guardan igual en `salidas/`. La ejecución completa de los dos videos tarda menos de un minuto.

## Algoritmo

Todas las técnicas son las vistas en la materia (Unidades 1 a 3) y las ayudas del enunciado. Para cada frame:

1. **Escala de grises** (`cv2.cvtColor`).
2. **Filtro gaussiano** de 5x5 (`cv2.GaussianBlur`) para atenuar el ruido y la textura del asfalto antes de detectar bordes.
3. **Bordes con Canny** (`cv2.Canny`), umbrales 50 y 150.
4. **ROI poligonal** (`cv2.fillPoly`, AYUDA #2): un trapecio con la zona de la ruta delante del auto. Como la cámara está fija, el carril aparece siempre en la misma región. Se conservan solo los bordes de adentro (`cv2.bitwise_and`).
5. **Transformada de Hough probabilística** (`cv2.HoughLinesP`, AYUDA #1): umbral 20 votos, `minLineLength = 20`, `maxLineGap = 100` (une los tramos de la línea discontinua).
6. **Clasificación de segmentos.** El eje y de la imagen crece hacia abajo, así que la línea izquierda tiene pendiente negativa y la derecha positiva. Además, el punto medio del segmento tiene que estar en la mitad de la imagen que le corresponde. Se descartan los segmentos verticales y los casi horizontales (`|m| < 0.4`).
7. **Una recta por lado.** Cada segmento se escribe como x en función de y y se evalúa en la fila inferior de la imagen y en la fila 330. Esas x se promedian pesando cada segmento por su longitud.
8. **Dibujo y grabación** (`cv2.line` en azul, `(255, 0, 0)` en BGR, y `cv2.VideoWriter` con los mismos fps y tamaño que la entrada). Si en un frame no se detecta un lado, se mantiene la recta anterior durante a lo sumo 12 frames (~0,5 s); después se deja de dibujar. En los dos videos de entrada ambas líneas se detectan en todos los frames.

## Salidas (carpeta `salidas/`)

- `ruta_1_carril.mp4` y `ruta_2_carril.mp4`: videos con las líneas del carril en azul (mismo tamaño, fps y cantidad de frames que la entrada).
- `figuras/pasos_ruta_<n>_1.png` a `_5.png`: las 10 etapas del procesamiento sobre el frame 60, de a dos por figura (1-2, 3-4, 5-6, 7-8 y 9-10).
- `figuras/detalle_suavizado_ruta_<n>.png`: recorte ampliado de Canny sin suavizar y después del filtro gaussiano.
- `figuras/frames_ruta_<n>_1.png` y `_2.png`: cuatro frames del video de salida (el primero, el último y dos intermedios).
- `figuras/posicion_ruta_<n>.png`: posición de cada recta en la fila inferior, frame a frame (un gráfico por línea).

Las figuras son las que se usan en el informe; los videos son el resultado pedido en el punto (B).

## Parámetros configurables (al inicio de `Problema.py`)

| Constante | Descripción |
|---|---|
| `K_GAUSS` | Tamaño del filtro gaussiano |
| `CANNY_TH1`, `CANNY_TH2` | Umbrales de Canny |
| `Y_HORIZONTE`, `Y_FIN_LINEA` | Límite superior de la ROI y hasta qué fila se dibujan las líneas |
| `HOUGH_UMBRAL`, `HOUGH_LONG_MIN`, `HOUGH_GAP_MAX` | Parámetros de `cv2.HoughLinesP` |
| `PENDIENTE_MIN` | Pendiente mínima para considerar un segmento como parte del carril |
| `MAX_FRAMES_SIN_DETECCION` | Frames que se mantiene la última recta de un lado que no se detecta |
| `FRAME_EJEMPLO` | Frame sobre el que se muestran las etapas |
| `ZONA_DETALLE`, `AUMENTO_DETALLE` | Recorte y aumento del detalle del filtro gaussiano |
| `MOSTRAR_VIDEO` | Muestra el video mientras se procesa |

## Limitaciones conocidas

- La ROI es fija y está pensada para la posición de la cámara de estos videos (960x540). Con otra cámara, otra resolución o un cambio de carril habría que ajustarla.
- Las líneas se modelan como rectas: en curvas cerradas la recta no seguiría la pintura. En la parte inferior de la imagen la recta puede separarse algunos pixels del centro de la pintura cuando la ruta curva levemente o cuando el tramo discontinuo más cercano está lejos del borde inferior.
