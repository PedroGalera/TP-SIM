from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.motor import simular_exposicion
from backend.rk4 import calcular_tiempo_cerveza


app = FastAPI(
    title="Palacio Ferreyra API - Grupo 27",
    description="Simulación de eventos discretos del flujo de visitantes.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def estado_api():
    return {"estado": "ok", "aplicacion": "Simulación Palacio Ferreyra"}


@app.post("/simular")
def operar_simulacion(req: dict):
    try:
        (
            vector_parcial,
            ultima_fila,
            metricas,
            metricas_15min,
            parametros_usados,
        ) = simular_exposicion(req)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "vector_estado_parcial": vector_parcial,
        "ultima_fila": ultima_fila,
        "metricas": metricas,
        "metricas_15min": metricas_15min,
        "parametros_usados": parametros_usados,
    }


@app.get("/rk-tabla")
def obtener_tabla_rk(
    edad: int = Query(..., ge=0),
    h: float = Query(0.05, gt=0, le=1),
):
    tiempo, tabla = calcular_tiempo_cerveza(edad, h)
    return {"tiempo_segundos": tiempo, "h": h, "tabla": tabla}
