# Trabajo Práctico N° 3 - Procesamiento de Imágenes I (2026, 2° semestre)

Tecnicatura Universitaria en Inteligencia Artificial - Facultad de Ciencias Exactas, Ingeniería y Agrimensura - Universidad Nacional de Rosario.

Resolución en Python del problema de **detección de carril** en los videos `ruta_1.mp4` y `ruta_2.mp4`:

| Problema | Script | Descripción |
|---|---|---|
| Detección de carril | `Problema.py` | Detecta las dos líneas que delimitan el carril (A) y genera un video por cada entrada con esas líneas resaltadas en azul (B) |

El informe con la descripción del problema, las dificultades, las técnicas utilizadas, capturas de los pasos intermedios y las conclusiones está en `informe_TP3.pdf`.

## Contenido del repositorio

```
.
├── Problema.py
├── README.md
├── informe_TP3.pdf
├── TUIA_PDI_TP3_2026_C2.pdf   (enunciado)
├── ruta_1.mp4                 (entrada)
└── ruta_2.mp4                 (entrada)
```

Como pide la cátedra, el repositorio contiene solo archivos `.mp4`, `.jpg`, `.png`, `.py`, `.pdf` y `.md`. Los videos de entrada ya están incluidos. La carpeta `salidas/` la crea el script al ejecutarse.

## Requisitos y versiones utilizadas

| Elemento | Versión |
|---|---|
| Python | 3.14.10 |
| numpy | 2.5.5 |
| opencv-python | 5.1.0 |
| matplotlib | 3.11.2 |

El módulo `os` forma parte de la biblioteca estándar de Python.

Instalación sugerida en un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS (en fish: source .venv/bin/activate.fish)
# .venv\Scripts\activate           # Windows
pip install numpy==2.5.5 opencv-python==5.1.0.95 matplotlib==3.11.2
```

## Ejecución

Desde la carpeta del repositorio:

```bash
python Problema.py
```

Las rutas se arman respecto de la carpeta del script, así que se puede ejecutar desde cualquier directorio. Para cada video:

1. Muestra una figura con las etapas del procesamiento sobre un frame de ejemplo (frame 60) e informa por terminal la cantidad de pixels de borde, de segmentos detectados y cuántos se asignaron a cada línea.
2. Reproduce el video procesado mientras lo graba (tecla `q` para cortar la reproducción).
3. Informa por terminal los frames procesados, en cuántos no se detectó alguna de las líneas y dónde se guardó el video.

Al terminar quedan abiertas las figuras de los pasos intermedios; el script termina al cerrarlas. Si se ejecuta en un entorno sin pantalla, se puede definir `MPLBACKEND=Agg` y poner `MOSTRAR_VIDEO = False` (los videos y las imágenes se guardan igual en `salidas/`).

## Algoritmo

Todas las técnicas son las vistas en las unidades de la materia y en las ayudas del enunciado:

1. **Escala de grises** (`cv2.cvtColor`, Unidad 1).
2. **Filtro gaussiano** de 5x5 (`cv2.GaussianBlur`, Unidades 2 y 3) para atenuar el ruido y la textura del asfalto antes de detectar bordes.
3. **Detección de bordes con Canny** (`cv2.Canny`, Unidad 3), umbrales 50 y 150.
4. **ROI poligonal** (`cv2.fillPoly`, AYUDA #2): un trapecio con la zona de la ruta delante del auto. Como la cámara está fija, el carril siempre aparece en la misma región. Se queda solo con los bordes dentro de la ROI (`cv2.bitwise_and`).
5. **Transformada de Hough probabilística** (`cv2.HoughLinesP`, Unidad 3 y AYUDA #1). `maxLineGap = 100` une los tramos de la línea discontinua.
6. **Separación por pendiente.** Como el eje y de la imagen crece hacia abajo, los segmentos de la línea izquierda tienen pendiente negativa y los de la derecha, positiva. Se descartan los casi horizontales (`|m| < 0.4`).
7. **Una recta por lado.** Se promedian la pendiente y la ordenada de los segmentos de cada lado y la recta se extiende desde el borde inferior de la imagen hasta la fila 330.
8. **Dibujo y grabación** (`cv2.line` en azul, `cv2.VideoWriter`, basado en `ejemplo_grabar_video.py`). Si en algún frame no se detecta un lado, se mantiene la línea del frame anterior (en los dos videos de entrada esto no ocurre).

## Salidas (carpeta `salidas/`)

- `ruta_1_carril.mp4` y `ruta_2_carril.mp4`: videos con las líneas del carril en azul.
- `pasos_ruta_<n>_<k>.png`: las 8 etapas del procesamiento sobre el frame 60 de cada video (son las figuras del informe).

## Parámetros configurables (al inicio de `Problema.py`)

| Constante | Descripción |
|---|---|
| `K_GAUSS` | Tamaño del filtro gaussiano |
| `CANNY_TH1`, `CANNY_TH2` | Umbrales de Canny |
| `Y_HORIZONTE`, `Y_FIN_LINEA` | Límite superior de la ROI y hasta dónde se dibujan las líneas |
| `HOUGH_UMBRAL`, `HOUGH_LONG_MIN`, `HOUGH_GAP_MAX` | Parámetros de `cv2.HoughLinesP` |
| `PENDIENTE_MIN` | Pendiente mínima para considerar un segmento como parte del carril |
| `FRAME_EJEMPLO` | Frame sobre el que se muestran los pasos intermedios |
| `MOSTRAR_VIDEO` | Reproduce el video mientras se procesa |

## Limitaciones conocidas

- La ROI es fija y está pensada para la posición de la cámara de estos videos (960x540). Con otra cámara o un cambio de carril habría que ajustarla.
- Se modelan las líneas como rectas: en curvas cerradas la recta no seguiría la línea.
