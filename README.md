# Clasificación de Cáncer de Mama con Redes Neuronales

Este proyecto implementa una Red Neuronal Artificial (Perceptrón Multicapa) utilizando TensorFlow/Keras para clasificar tumores como malignos o benignos, empleando el dataset de *Breast Cancer Wisconsin* provisto por Scikit-Learn.

## Requisitos Previos

- Python 3.11, 3.12 o 3.13. 
  > **Nota Importante:** TensorFlow actualmente no es compatible con versiones de Python demasiado recientes (como Python 3.14+). Si tienes varias versiones instaladas, asegúrate de utilizar una versión soportada (ej. 3.13).
- Recomendable usar un entorno virtual.

## Instalación y Despliegue Rápido

1. Clona el repositorio o ubícate en la carpeta del proyecto.
2. Crea un entorno virtual (opcional pero recomendado). Si tienes múltiples versiones de Python, puedes forzar el uso de una versión compatible (ejemplo: 3.13) usando el Python Launcher en Windows:
   ```bash
   py -3.13 -m venv venv
   # O si usas el comando genérico de Python:
   python -m venv venv
   ```
3. Activa el entorno virtual:
   ```bash
   # En Windows:
   venv\Scripts\activate
   # En macOS/Linux:
   source venv/bin/activate
   ```
4. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Ejecuta el orquestador principal:
   ```bash
   python main.py
   ```

El script se encargará de descargar el dataset de scikit-learn, preprocesar los datos, entrenar el modelo y generar gráficos y métricas dentro de la carpeta `outputs/`.
