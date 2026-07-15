# Usamos una imagen de Python ligera
FROM python:3.10-slim

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# Librerías de sistema que OpenCV necesita (libxcb.so.1, libGL, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*


RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copiamos dependencias e instalamos
COPY requirements.txt .
# ultralytics arrastra opencv-python (con GUI); lo reemplazamos por la versión headless.
# Desinstalamos TODAS las variantes y reinstalamos headless desde cero para evitar un cv2 corrupto.
# Fijamos numpy<2 al final porque opencv 4.9 fue compilado contra numpy 1.x.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless || true \
    && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==4.9.0.80 \
    && pip install --no-cache-dir "numpy<2"

# Que los print() salgan de inmediato en docker logs (sin buffer)
ENV PYTHONUNBUFFERED=1

# Copiamos el resto del proyecto (incluyendo los modelos y el video)
COPY . .

# Exponemos el puerto de Flask
EXPOSE 5000

# Comando para ejecutar el script
CMD ["python", "detector_video.py"]