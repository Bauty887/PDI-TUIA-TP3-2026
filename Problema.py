import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Definimos función para mostrar imágenes (la misma vista en clase, Unidad 3)
def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=True, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


#  Parámetros

# Rutas relativas a la carpeta del script (funciona sin importar desde dónde se ejecute)
CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
VIDEOS = ["ruta_1.mp4", "ruta_2.mp4"]
CARPETA_SALIDAS = os.path.join(CARPETA_SCRIPT, "salidas")

K_GAUSS = 5                            # Suavizado previo a Canny (elimina ruido y la textura del asfalto)
CANNY_TH1, CANNY_TH2 = 50, 150         # Umbrales de histéresis de Canny
Y_HORIZONTE = 325                      # Fila donde termina la ROI (por encima está el horizonte y el resto de la ruta)
Y_FIN_LINEA = 330                      # Hasta qué fila se dibujan las líneas del carril
HOUGH_RHO, HOUGH_THETA = 1, np.pi/180  # Resolución del espacio de Hough: 1 pixel y 1 grado
HOUGH_UMBRAL = 20                      # Votos mínimos para aceptar un segmento
HOUGH_LONG_MIN = 20                    # minLineLength: descarta segmentos cortos (ruido)
HOUGH_GAP_MAX = 100                    # maxLineGap: une los tramos de la línea discontinua
PENDIENTE_MIN = 0.4                    # |pendiente| mínima: descarta segmentos casi horizontales
COLOR_LINEA = (255, 0, 0)              # Azul en BGR (formato de cv2 para videos)
GROSOR_LINEA = 8
FRAME_EJEMPLO = 60                     # Frame que se usa para mostrar los pasos intermedios
MOSTRAR_VIDEO = True                   # Muestra el video procesado mientras se graba (tecla 'q' para cortar)


def roi_carril(alto, ancho):
    # Máscara poligonal (trapecio) con la zona de la ruta delante del auto (AYUDA #2 del enunciado).
    # La cámara está fija, así que el carril siempre aparece en la misma región de la imagen.
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    vertices = np.array([[(int(0.115*ancho), alto-1), (int(0.458*ancho), Y_HORIZONTE),
                          (int(0.552*ancho), Y_HORIZONTE), (int(0.938*ancho), alto-1)]], dtype=np.int32)
    cv2.fillPoly(mascara, vertices, 255)
    return mascara


def detectar_bordes(frame, mascara):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    suave = cv2.GaussianBlur(gris, (K_GAUSS, K_GAUSS), 0)
    bordes = cv2.Canny(suave, CANNY_TH1, CANNY_TH2)
    bordes_roi = cv2.bitwise_and(bordes, mascara)
    return gris, suave, bordes, bordes_roi


def detectar_segmentos(bordes_roi):
    # AYUDA #1 del enunciado: cada segmento es (x1, y1, x2, y2)
    lineas = cv2.HoughLinesP(bordes_roi, HOUGH_RHO, HOUGH_THETA, HOUGH_UMBRAL, np.array([]),
                             minLineLength=HOUGH_LONG_MIN, maxLineGap=HOUGH_GAP_MAX)
    if lineas is None:
        return np.zeros((0, 4), dtype=np.int32)
    return lineas.reshape(-1, 4)


def separar_segmentos(segmentos):
    # En la imagen el eje y crece hacia abajo: la línea izquierda del carril tiene pendiente
    # negativa y la derecha positiva. Cada segmento se guarda como recta y = m*x + b.
    izquierda, derecha = [], []
    for x1, y1, x2, y2 in segmentos:
        if x1 == x2:
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) < PENDIENTE_MIN:
            continue
        b = y1 - m * x1
        (izquierda if m < 0 else derecha).append((m, b))
    return izquierda, derecha


def linea_promedio(rectas, alto):
    # Promedia pendiente y ordenada de los segmentos de un lado y extiende la recta
    # desde el borde inferior de la imagen hasta Y_FIN_LINEA.
    if not rectas:
        return None
    m, b = np.mean(rectas, axis=0)
    y_abajo, y_arriba = alto - 1, Y_FIN_LINEA
    return (int((y_abajo - b) / m), y_abajo, int((y_arriba - b) / m), y_arriba)


def dibujar_carril(frame, lineas):
    salida = frame.copy()
    for linea in lineas:
        if linea is not None:
            cv2.line(salida, linea[:2], linea[2:], COLOR_LINEA, GROSOR_LINEA)
    return salida


def procesar_frame(frame, mascara, previas):
    _, _, _, bordes_roi = detectar_bordes(frame, mascara)
    segmentos = detectar_segmentos(bordes_roi)
    izquierda, derecha = separar_segmentos(segmentos)
    alto = frame.shape[0]
    lineas = [linea_promedio(izquierda, alto), linea_promedio(derecha, alto)]
    # Si en un frame no se detecta un lado, se mantiene la línea del frame anterior
    detectadas = [l is not None for l in lineas]
    lineas = [nueva if nueva is not None else vieja for nueva, vieja in zip(lineas, previas)]
    return dibujar_carril(frame, lineas), lineas, detectadas


def mostrar_pasos(frame, mascara, nombre):
    # Muestra y guarda las etapas del procesamiento para un frame del video
    gris, suave, bordes, bordes_roi = detectar_bordes(frame, mascara)
    segmentos = detectar_segmentos(bordes_roi)
    izquierda, derecha = separar_segmentos(segmentos)
    alto = frame.shape[0]
    lineas = [linea_promedio(izquierda, alto), linea_promedio(derecha, alto)]

    print(f"  Pasos intermedios sobre el frame {FRAME_EJEMPLO}:")
    print(f"    Pixels de borde (Canny): {np.count_nonzero(bordes)} en toda la imagen, {np.count_nonzero(bordes_roi)} dentro de la ROI")
    print(f"    Segmentos detectados por HoughLinesP: {len(segmentos)}")
    print(f"    Segmentos de la línea izquierda: {len(izquierda)} | de la derecha: {len(derecha)} | descartados: {len(segmentos) - len(izquierda) - len(derecha)}")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    roi_vista = rgb.copy()
    roi_vista[mascara == 0] = roi_vista[mascara == 0] // 3          # oscurece lo que queda fuera de la ROI
    con_segmentos = rgb.copy()
    for x1, y1, x2, y2 in segmentos:
        m = (y2 - y1) / (x2 - x1) if x1 != x2 else np.inf
        color = (128, 128, 128) if abs(m) < PENDIENTE_MIN else ((255, 0, 0) if m < 0 else (0, 255, 0))
        cv2.line(con_segmentos, (x1, y1), (x2, y2), color, 3)
    resultado = cv2.cvtColor(dibujar_carril(frame, lineas), cv2.COLOR_BGR2RGB)

    etapas = [(rgb, "1. Frame original", True), (gris, "2. Escala de grises", False),
              (suave, f"3. Filtro gaussiano {K_GAUSS}x{K_GAUSS}", False),
              (bordes, f"4. Canny ({CANNY_TH1}, {CANNY_TH2})", False), (roi_vista, "5. ROI poligonal (fillPoly)", True),
              (bordes_roi, "6. Bordes dentro de la ROI", False),
              (con_segmentos, f"7. HoughLinesP: {len(segmentos)} segmentos\n(rojo: izq, verde: der, gris: descartados)", True),
              (resultado, "8. Carril detectado", True)]
    plt.figure(figsize=(16, 8))
    for i, (img, titulo, color) in enumerate(etapas):
        plt.subplot(2, 4, i + 1)
        imshow(img, new_fig=False, title=titulo, color_img=color, colorbar=False)
        archivo = os.path.join(CARPETA_SALIDAS, f"pasos_{nombre}_{i+1}.png")
        cv2.imwrite(archivo, cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if color else img)
    plt.suptitle(f"Etapas del procesamiento - {nombre}, frame {FRAME_EJEMPLO}")
    plt.tight_layout()
    plt.show(block=False)


def procesar_video(nombre_video):
    nombre = os.path.splitext(nombre_video)[0]
    ruta = os.path.join(CARPETA_SCRIPT, nombre_video)
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir {ruta}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n{nombre_video}: {width}x{height}, {fps} fps, {n_frames} frames")

    mascara = roi_carril(height, width)

    # Pasos intermedios sobre un frame de ejemplo
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_EJEMPLO)
    ret, frame = cap.read()
    if ret:
        mostrar_pasos(frame, mascara, nombre)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Procesamiento de todo el video y grabación (basado en ejemplo_grabar_video.py)
    ruta_salida = os.path.join(CARPETA_SALIDAS, f"{nombre}_carril.mp4")
    out = cv2.VideoWriter(ruta_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    previas = [None, None]
    procesados, sin_izq, sin_der = 0, 0, 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        salida, previas, (hay_izq, hay_der) = procesar_frame(frame, mascara, previas)
        sin_izq += not hay_izq
        sin_der += not hay_der
        out.write(salida)
        procesados += 1
        if MOSTRAR_VIDEO:
            cv2.imshow(f"Carril - {nombre}", cv2.resize(salida, dsize=(int(width/1.5), int(height/1.5))))
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"  Frames procesados: {procesados}")
    print(f"  Frames sin línea izquierda detectada: {sin_izq} | sin línea derecha: {sin_der} (se usó la del frame anterior)")
    print(f"  Video guardado en: {ruta_salida}")


if __name__ == "__main__":
    os.makedirs(CARPETA_SALIDAS, exist_ok=True)
    for video in VIDEOS:
        procesar_video(video)
    plt.show()
