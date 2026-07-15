import cv2
import time
import json
import numpy as np
import requests
from ultralytics import YOLO
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box as ShapelyBox
from flask import Flask, Response, render_template_string

app = Flask(__name__)

def generar_frames():
    try:
        with open("./zonasubb2.json", "r") as f:
            zonas_guardadas = json.load(f)
        print(f"Zonas cargadas correctamente: {list(zonas_guardadas.keys())}")
    except FileNotFoundError:
        print("No se encontró el archivo .json. Ejecuta el mapeador primero.")
        return

    try:
        modelo = YOLO('./best.pt') 
        print("Modelo YOLO cargado correctamente.")
    except Exception as e:
        print(f"Error al cargar modelo: {e}")
        return

    ruta_video = "./videoparkingubb2.mp4"
    cap = cv2.VideoCapture(ruta_video)

    if not cap.isOpened():
        print("No se pudo abrir el video.")
        return

    frames_a_saltar = 2 
    UMBRAL_COBERTURA = 0.15
    TIEMPO_ESPERA = 3.0

    estado_oficial = {nombre: "DISPONIBLE" for nombre in zonas_guardadas.keys()}
    temporizadores = {nombre: None for nombre in zonas_guardadas.keys()}
    ultimo_estado_enviado = None

    while cap.isOpened():
        tiempo_inicio = time.time()
        exito, frame = cap.read()
        
        if not exito:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        for _ in range(frames_a_saltar):
            cap.grab()

        frame = cv2.resize(frame, (1024, 768))
        deteccion_frame_actual = {nombre: False for nombre in zonas_guardadas.keys()}
        
        resultados = modelo.predict(source=frame, conf=0.4, imgsz=640, verbose=False)
        frame_anotado = frame.copy()
        cajas = resultados[0].boxes
        
        for nombre_plaza, puntos_plaza in zonas_guardadas.items():
            poligono_plaza = ShapelyPolygon(puntos_plaza)
            area_plaza = poligono_plaza.area
            
            for caja in cajas:
                x1, y1, x2, y2 = caja.xyxy[0].cpu().numpy()
                ancho = x2 - x1
                alto = y2 - y1
                hx1 = x1 + (ancho * 0.25)
                hx2 = x2 - (ancho * 0.25)
                hy1 = y1 + (alto * 0.50)
                hy2 = y2 - (alto * 0.15)
                
                caja_auto = ShapelyBox(hx1, hy1, hx2, hy2)
                cv2.rectangle(frame_anotado, (int(hx1), int(hy1)), (int(hx2), int(hy2)), (255, 150, 0), 2)

                if poligono_plaza.intersects(caja_auto):
                    area_choque = poligono_plaza.intersection(caja_auto).area
                    porcentaje_cobertura = area_choque / area_plaza
                    
                    if porcentaje_cobertura > UMBRAL_COBERTURA:
                        deteccion_frame_actual[nombre_plaza] = True
                        break 

        tiempo_actual = time.time()
        
        for nombre in zonas_guardadas.keys():
            estado_actual = estado_oficial[nombre]
            hay_auto_ahora = deteccion_frame_actual[nombre]

            if estado_actual == "DISPONIBLE" and hay_auto_ahora:
                if temporizadores[nombre] is None:
                    temporizadores[nombre] = tiempo_actual 
                elif (tiempo_actual - temporizadores[nombre]) >= TIEMPO_ESPERA:
                    estado_oficial[nombre] = "OCUPADO" 
                    temporizadores[nombre] = None
            elif estado_actual == "OCUPADO" and not hay_auto_ahora:
                if temporizadores[nombre] is None:
                    temporizadores[nombre] = tiempo_actual 
                elif (tiempo_actual - temporizadores[nombre]) >= TIEMPO_ESPERA:
                    estado_oficial[nombre] = "DISPONIBLE" 
                    temporizadores[nombre] = None
            else:
                temporizadores[nombre] = None

        for nombre_plaza, puntos_plaza in zonas_guardadas.items():
            contorno = np.array(puntos_plaza, dtype=np.int32).reshape((-1, 1, 2))
            color_linea = (0, 0, 255) if estado_oficial[nombre_plaza] == "OCUPADO" else (0, 255, 0)
            
            cv2.polylines(frame_anotado, [contorno], isClosed=True, color=color_linea, thickness=3)
            
            cx_texto = int(sum([p[0] for p in puntos_plaza]) / 4)
            cy_texto = int(sum([p[1] for p in puntos_plaza]) / 4)
            cv2.putText(frame_anotado, nombre_plaza, (cx_texto - 15, cy_texto), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_linea, 2)
            
            if temporizadores[nombre_plaza] is not None:
                progreso = min(1.0, (tiempo_actual - temporizadores[nombre_plaza]) / TIEMPO_ESPERA)
                cv2.putText(frame_anotado, f"... {int(progreso*100)}%", (cx_texto - 20, cy_texto + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        tiempo_fin = time.time()
        fps = 1.0 / (tiempo_fin - tiempo_inicio)
        cv2.putText(frame_anotado, f"FPS: {int(fps)}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        if ultimo_estado_enviado is None or estado_oficial != ultimo_estado_enviado:
            # Nota: Si el backend está en otro contenedor, "localhost" podría fallar.
            url_backend = "http://api_datos:8000/actualizar_estado"
            try:
                respuesta = requests.post(url_backend, json={"estado_plazas": estado_oficial}, timeout=0.1)
                if respuesta.status_code == 200:
                    ultimo_estado_enviado = estado_oficial.copy()
            except requests.exceptions.RequestException:
                pass

        # Codificar el frame para la web
        ret, buffer = cv2.imencode('.jpg', frame_anotado)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    # Una página web ultra simple para mostrar el video
    html = """
    <html>
      <head><title>SmartParking UBB</title></head>
      <body style="background-color: #222; color: white; text-align: center;">
        <h1>Video Detección</h1>
        <img src="{{ url_for('video_feed') }}" width="1024" style="border: 2px solid #555;" />
      </body>
    </html>
    """
    return render_template_string(html)

@app.route('/video_feed')
def video_feed():
    return Response(generar_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # Escucha en todas las interfaces para que Docker pueda exponer el puerto
    app.run(host='0.0.0.0', port=5000, debug=False)