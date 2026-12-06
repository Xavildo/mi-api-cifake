import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODELO = "cifake_cnn.onnx"
CLASES = ["FAKE", "REAL"]

sesion = ort.InferenceSession(MODELO, providers=["CPUExecutionProvider"])
input_name = sesion.get_inputs()[0].name

app = FastAPI(title="API Clasificador CIFAKE")

@app.get("/")
def inicio():
    return {"mensaje": "Mi API de clasificacion FAKE vs REAL funciona. Prueba en /docs"}

@app.get("/health")
def health():
    return {"estado": "ok"}

@app.post("/predict")
async def predict(archivo: UploadFile = File(...)):
    datos = await archivo.read()
    try:
        img = Image.open(io.BytesIO(datos)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="El archivo no es una imagen válida")

    img = img.resize((32, 32))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0) 

    probabilidad = sesion.run(None, {input_name: x})[0][0][0]
    
    clase_idx = 1 if probabilidad >= 0.5 else 0
    confianza = float(probabilidad) if clase_idx == 1 else float(1.0 - probabilidad)

    return {"clase": CLASES[clase_idx], "probabilidad": round(confianza, 4)}
