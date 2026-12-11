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
CARPETA_FIGURAS = os.path.join(CARPETA_SALIDAS, "figuras")

K_GAUSS = 5                            # Suavizado previo a Canny (elimina ruido y la textura del asfalto)
CANNY_TH1, CANNY_TH2 = 50, 150         # Umbrales de histéresis de Canny
Y_HORIZONTE = 325                      # Fila donde termina la ROI (por encima está el horizonte y el resto de la ruta)
Y_FIN_LINEA = 330                      # Hasta qué fila se dibujan las líneas del carril
HOUGH_RHO, HOUGH_THETA = 1, np.pi/180  # Resolución del espacio de Hough: 1 pixel y 1 grado
HOUGH_UMBRAL = 20                      # Votos mínimos para aceptar un segmento
HOUGH_LONG_MIN = 20                    # minLineLength: descarta segmentos cortos (ruido)
HOUGH_GAP_MAX = 100                    # maxLineGap: une los tramos de la línea discontinua
PENDIENTE_MIN = 0.4                    # |pendiente| mínima: descarta segmentos casi horizontales
MAX_FRAMES_SIN_DETECCION = 12          # Frames (~0,5 s a 25 fps) que se mantiene la última recta si un lado no se detecta
COLOR_LINEA = (255, 0, 0)              # Azul en BGR (formato de cv2 para videos)
GROSOR_LINEA = 8
FRAME_EJEMPLO = 60                     # Frame que se usa para mostrar los pasos intermedios
ZONA_DETALLE = (300, 460, 0, 400)      # Recorte (fila inicial, fila final, columna inicial, columna final) que se amplía para ver el efecto del suavizado
AUMENTO_DETALLE = 3                    # Cuántas veces se agranda ese recorte
MOSTRAR_VIDEO = True                   # Muestra el video procesado mientras se graba ('q' corta solo la reproducción)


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


def separar_segmentos(segmentos, ancho):
    # En la imagen el eje y crece hacia abajo: la línea izquierda del carril tiene pendiente
    # negativa y la derecha positiva. Además, el punto medio del segmento tiene que estar en la
    # mitad de la imagen que le corresponde (un borde de otro carril con la misma inclinación no se toma).
    izquierda, derecha, descartados = [], [], []
    for x1, y1, x2, y2 in segmentos:
        if x1 == x2:                    # vertical: pendiente infinita, no es una línea del carril
            descartados.append((x1, y1, x2, y2))
            continue
        m = (y2 - y1) / (x2 - x1)
        x_medio = (x1 + x2) / 2
        if abs(m) < PENDIENTE_MIN:      # casi horizontal (juntas del asfalto, sombras)
            descartados.append((x1, y1, x2, y2))
        elif m < 0 and x_medio < ancho / 2:
            izquierda.append((x1, y1, x2, y2))
        elif m > 0 and x_medio > ancho / 2:
            derecha.append((x1, y1, x2, y2))
        else:
            descartados.append((x1, y1, x2, y2))
    return izquierda, derecha, descartados


def linea_carril(segmentos, alto):
    # Resume los segmentos de un lado en una sola recta.
    # Cada segmento se escribe como x = x1 + (y - y1) * (x2 - x1) / (y2 - y1): x en función de y,
    # porque las líneas del carril son más verticales que horizontales. Se evalúa en las dos filas
    # donde se dibuja la recta (borde inferior de la imagen y Y_FIN_LINEA) y se promedian esas x,
    # pesando cada segmento por su longitud (un segmento largo reúne más pixels de borde).
    if len(segmentos) == 0:
        return None
    s = np.array(segmentos, dtype=np.float64)
    x1, y1, x2, y2 = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    dx_dy = (x2 - x1) / (y2 - y1)       # y1 != y2 porque se descartaron los segmentos casi horizontales
    longitud = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    y_abajo, y_arriba = alto - 1, Y_FIN_LINEA
    x_abajo = np.sum(longitud * (x1 + (y_abajo - y1) * dx_dy)) / np.sum(longitud)
    x_arriba = np.sum(longitud * (x1 + (y_arriba - y1) * dx_dy)) / np.sum(longitud)
    return (int(round(x_abajo)), y_abajo, int(round(x_arriba)), y_arriba)


def dibujar_carril(frame, lineas, color=COLOR_LINEA):
    # cv2.line recorta sola la parte de la recta que quede fuera de la imagen
    salida = frame.copy()
    for linea in lineas:
        if linea is not None:
            cv2.line(salida, linea[:2], linea[2:], color, GROSOR_LINEA)
    return salida


def procesar_frame(frame, mascara, estado):
    # estado = {"lineas": [izq, der], "sin_detectar": [frames seguidos sin detectar cada lado]}
    _, _, _, bordes_roi = detectar_bordes(frame, mascara)
    segmentos = detectar_segmentos(bordes_roi)
    alto, ancho = frame.shape[:2]
    izquierda, derecha, _ = separar_segmentos(segmentos, ancho)
    nuevas = [linea_carril(izquierda, alto), linea_carril(derecha, alto)]
    detectadas = [linea is not None for linea in nuevas]
    for k in range(2):
        if detectadas[k]:
            estado["lineas"][k] = nuevas[k]
            estado["sin_detectar"][k] = 0
        else:
            # Si un lado no se detecta se mantiene la recta anterior, pero solo durante
            # MAX_FRAMES_SIN_DETECCION frames: después se deja de dibujar (no se inventan líneas)
            estado["sin_detectar"][k] += 1
            if estado["sin_detectar"][k] > MAX_FRAMES_SIN_DETECCION:
                estado["lineas"][k] = None
    return dibujar_carril(frame, estado["lineas"]), detectadas


def mostrar_pasos(frame, mascara, nombre, n_frame):
    # Muestra, informa y guarda las etapas del procesamiento para un frame del video
    gris, suave, bordes, bordes_roi = detectar_bordes(frame, mascara)
    segmentos = detectar_segmentos(bordes_roi)
    alto, ancho = frame.shape[:2]
    izquierda, derecha, descartados = separar_segmentos(segmentos, ancho)
    lineas = [linea_carril(izquierda, alto), linea_carril(derecha, alto)]

    print(f"  Pasos intermedios sobre el frame {n_frame}:")
    print(f"    Pixels de borde (Canny): {np.count_nonzero(bordes)} en toda la imagen, {np.count_nonzero(bordes_roi)} dentro de la ROI")
    print(f"    Segmentos detectados por HoughLinesP: {len(segmentos)}")
    print(f"    Segmentos de la línea izquierda: {len(izquierda)} | de la derecha: {len(derecha)} | descartados: {len(descartados)}")
    print(f"    Recta izquierda: {lineas[0]} | recta derecha: {lineas[1]}  (x1, y1, x2, y2)")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    roi_vista = rgb.copy()
    roi_vista[mascara == 0] = roi_vista[mascara == 0] // 3          # oscurece lo que queda fuera de la ROI
    con_segmentos = cv2.cvtColor(bordes_roi, cv2.COLOR_GRAY2RGB)
    for x1, y1, x2, y2 in segmentos:
        cv2.line(con_segmentos, (x1, y1), (x2, y2), (255, 0, 255), 2)
    clasificados = rgb.copy()
    for grupo, color in ((descartados, (128, 128, 128)), (izquierda, (255, 0, 0)), (derecha, (0, 255, 0))):
        for x1, y1, x2, y2 in grupo:
            cv2.line(clasificados, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
    rectas = dibujar_carril(cv2.cvtColor(bordes_roi, cv2.COLOR_GRAY2RGB), lineas, color=(0, 0, 255))
    resultado = cv2.cvtColor(dibujar_carril(frame, lineas), cv2.COLOR_BGR2RGB)

    etapas = [(rgb, "1. Frame original", True),
              (gris, "2. Escala de grises", False),
              (suave, f"3. Filtro gaussiano {K_GAUSS}x{K_GAUSS}", False),
              (bordes, f"4. Bordes con Canny (umbrales {CANNY_TH1} y {CANNY_TH2})", False),
              (roi_vista, "5. ROI poligonal (fillPoly): lo de afuera se ve oscurecido", True),
              (bordes_roi, "6. Bordes dentro de la ROI", False),
              (con_segmentos, f"7. HoughLinesP: {len(segmentos)} segmentos (magenta)", True),
              (clasificados, f"8. Clasificación: izquierda {len(izquierda)} (rojo), derecha {len(derecha)} (verde), descartados {len(descartados)} (gris)", True),
              (rectas, "9. Una recta por lado, sobre los bordes de la ROI", True),
              (resultado, "10. Carril detectado", True)]
    # Las etapas se muestran de a dos, grandes y una debajo de la otra, para que se vea el cambio de una a la siguiente
    for i in range(0, len(etapas), 2):
        figura_vertical(etapas[i:i + 2], f"Etapas {i + 1} y {i + 2} - {nombre}, frame {n_frame}", f"pasos_{nombre}_{i // 2 + 1}.png")

    # Detalle ampliado: Canny sin suavizar y después del filtro gaussiano, en la misma zona de la ruta
    f0, f1, c0, c1 = ZONA_DETALLE
    sin_suavizar = cv2.Canny(gris, CANNY_TH1, CANNY_TH2)
    def ampliar(img):
        return cv2.resize(img[f0:f1, c0:c1], None, fx=AUMENTO_DETALLE, fy=AUMENTO_DETALLE, interpolation=cv2.INTER_NEAREST)
    figura_vertical([(ampliar(sin_suavizar), f"Canny sin suavizar: {np.count_nonzero(sin_suavizar)} pixels de borde en toda la imagen", False),
                     (ampliar(bordes), f"Canny después del filtro gaussiano {K_GAUSS}x{K_GAUSS}: {np.count_nonzero(bordes)} pixels de borde", False)],
                    f"Detalle ampliado x{AUMENTO_DETALLE} (filas {f0}-{f1}, columnas {c0}-{c1}) - {nombre}, frame {n_frame}",
                    f"detalle_suavizado_{nombre}.png")
    print(f"    Pixels de borde de Canny sin suavizar: {np.count_nonzero(sin_suavizar)} (con el filtro gaussiano: {np.count_nonzero(bordes)})")


def figura_vertical(paneles, titulo, archivo):
    # Una figura con las imágenes una debajo de la otra, cada una ocupando todo el ancho
    alto, ancho = paneles[0][0].shape[:2]
    plt.figure(figsize=(12, len(paneles) * (12 * alto / ancho + 0.7)))
    for i, (img, subtitulo, color) in enumerate(paneles):
        plt.subplot(len(paneles), 1, i + 1)
        imshow(img, new_fig=False, title=subtitulo, color_img=color, colorbar=False)
    plt.suptitle(titulo)
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_FIGURAS, archivo), dpi=110)
    plt.show(block=False)


def mostrar_resultados(nombre, muestras, x_abajo):
    # Frames del video de salida, de a dos y grandes
    frames = sorted(muestras.items())
    for i in range(0, len(frames), 2):
        paneles = [(cv2.cvtColor(salida, cv2.COLOR_BGR2RGB), f"Frame {n}", True) for n, salida in frames[i:i + 2]]
        figura_vertical(paneles, f"Video de salida - {nombre}", f"frames_{nombre}_{i // 2 + 1}.png")
    # Posición de cada recta en la fila inferior, frame a frame (un gráfico por línea, cada uno con su escala)
    plt.figure(figsize=(12, 9))
    for k, (lado, color) in enumerate((("izquierda", "tab:blue"), ("derecha", "tab:orange"))):
        plt.subplot(2, 1, k + 1)
        plt.plot(x_abajo[k], color=color)
        plt.ylabel("x en la fila inferior (pixels)")
        plt.title(f"Línea {lado}")
        plt.grid(True)
    plt.xlabel("frame")
    plt.suptitle(f"Posición horizontal de cada recta a lo largo del video - {nombre}")
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_FIGURAS, f"posicion_{nombre}.png"), dpi=110)
    plt.show(block=False)


def verificar_salida(ruta_salida):
    # Vuelve a abrir el video generado para confirmar que se grabó completo
    cap = cv2.VideoCapture(ruta_salida)
    if not cap.isOpened():
        return None
    n = 0
    while True:
        ret, _ = cap.read()
        if not ret:
            break
        n += 1
    datos = (n, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return datos


def procesar_video(nombre_video):
    nombre = os.path.splitext(nombre_video)[0]
    ruta = os.path.join(CARPETA_SCRIPT, nombre_video)
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir {ruta}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n{nombre_video}: {width}x{height}, {fps:g} fps, {n_frames} frames")

    mascara = roi_carril(height, width)

    # Procesamiento de todo el video y grabación
    ruta_salida = os.path.join(CARPETA_SALIDAS, f"{nombre}_carril.mp4")
    out = cv2.VideoWriter(ruta_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise IOError(f"No se pudo crear el video de salida {ruta_salida}")

    estado = {"lineas": [None, None], "sin_detectar": [0, 0]}
    frames_muestra = sorted({0, n_frames // 3, 2 * n_frames // 3, n_frames - 1})
    muestras = {}
    x_abajo = [[], []]                  # x de cada recta en la fila inferior (nan si no se dibuja)
    detectados, mantenidos, sin_linea = [0, 0], [0, 0], [0, 0]
    frame_ejemplo = None
    mostrar = MOSTRAR_VIDEO
    procesados = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        salida, detectadas = procesar_frame(frame, mascara, estado)
        out.write(salida)
        for k in range(2):
            if detectadas[k]:
                detectados[k] += 1
            elif estado["lineas"][k] is not None:
                mantenidos[k] += 1
            else:
                sin_linea[k] += 1
            x_abajo[k].append(estado["lineas"][k][0] if estado["lineas"][k] is not None else np.nan)
        if procesados == FRAME_EJEMPLO:
            frame_ejemplo = frame.copy()
        if procesados in frames_muestra:
            muestras[procesados] = salida
        if mostrar:
            cv2.imshow(f"Carril - {nombre}", cv2.resize(salida, dsize=(int(width/1.5), int(height/1.5))))
            if cv2.waitKey(25) & 0xFF == ord('q'):
                mostrar = False         # deja de mostrar, pero el video se sigue procesando y grabando completo
                cv2.destroyAllWindows()
        procesados += 1
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"  Frames procesados: {procesados}")
    for k, lado in enumerate(("izquierda", "derecha")):
        saltos = np.abs(np.diff(np.array(x_abajo[k])))
        salto_max = np.nanmax(saltos) if np.any(~np.isnan(saltos)) else float("nan")
        print(f"  Línea {lado}: detectada en {detectados[k]} frames, mantenida del frame anterior en {mantenidos[k]}, "
              f"sin dibujar en {sin_linea[k]} | salto máximo entre frames en la fila inferior: {salto_max:.0f} px")
    datos = verificar_salida(ruta_salida)
    if datos is None:
        print(f"  ATENCIÓN: no se pudo volver a abrir {ruta_salida}")
    else:
        print(f"  Video guardado en: {ruta_salida} ({datos[0]} frames, {datos[1]}x{datos[2]}, {datos[3]:g} fps)")
        if datos[0] != procesados or (datos[1], datos[2]) != (width, height):
            print("  ATENCIÓN: el video guardado no coincide con el de entrada")

    # Etapas del procesamiento sobre un frame de ejemplo y resumen de resultados
    if frame_ejemplo is not None:
        mostrar_pasos(frame_ejemplo, mascara, nombre, FRAME_EJEMPLO)
    mostrar_resultados(nombre, muestras, x_abajo)


if __name__ == "__main__":
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    for video in VIDEOS:
        procesar_video(video)
    plt.show()
