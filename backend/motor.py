# backend/motor.py
"""Motor de simulación de eventos discretos del Palacio Ferreyra."""

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import random
from statistics import NormalDist
from typing import Optional

from backend.rk4 import calcular_tiempo_cerveza


DURACION_DIA = 46_800.0  # 13 horas de operación (9:00 a 22:00)
INFINITO = float("inf")

FRANJAS_PINTURA_DEFAULT = [
    {"inicio": 0.0, "fin": 10_800.0, "media": 300.0, "desviacion": 60.0},
    {"inicio": 10_800.0, "fin": 18_000.0, "media": 220.0, "desviacion": 60.0},
    {"inicio": 18_000.0, "fin": 32_400.0, "media": 310.0, "desviacion": 60.0},
    {"inicio": 32_400.0, "fin": 46_800.0, "media": 350.0, "desviacion": 60.0},
]

FRANJAS_FOTOGRAFIA_DEFAULT = [
    {"inicio": 0.0, "fin": 10_800.0, "media": 190.0, "desviacion": 60.0},
    {"inicio": 10_800.0, "fin": 18_000.0, "media": 200.0, "desviacion": 60.0},
    {"inicio": 18_000.0, "fin": 32_400.0, "media": 250.0, "desviacion": 60.0},
    {"inicio": 32_400.0, "fin": 46_800.0, "media": 180.0, "desviacion": 60.0},
]


@dataclass
class Visitante:
    id: int
    puerta: str
    tiempo_arribo: float
    edad: Optional[int] = None
    estado: str = "Llegando"
    hora_ingreso_muestra: Optional[float] = None
    hora_inicio_espera_ventanilla: Optional[float] = None
    tiempo_espera_ventanilla: float = 0.0
    ventanilla_asignada: Optional[int] = None
    hora_inicio_atencion_ventanilla: Optional[float] = None
    hora_fin_atencion_ventanilla: Optional[float] = None
    hora_ingreso_pintura: Optional[float] = None
    abandono_sala_pintura: Optional[float] = None
    va_a_fotografia: Optional[bool] = None
    quiere_cerveza: Optional[bool] = None
    hora_inicio_espera_cerveza: Optional[float] = None
    tiempo_espera_cerveza: float = 0.0
    hora_inicio_servir_cerveza: Optional[float] = None
    fin_servir_cerveza: Optional[float] = None
    fin_tomar_cerveza: Optional[float] = None
    hora_ingreso_fotografia: Optional[float] = None
    abandono_sala_fotografia: Optional[float] = None
    hora_salida_sistema: Optional[float] = None
    tiempo_permanencia: Optional[float] = None
    tiempo_tomar_cerveza: Optional[float] = field(default=None, repr=False)


@dataclass
class Servidor:
    estado: str = "Libre"
    visitante: Optional[Visitante] = None
    fin: Optional[float] = None


def generar_normal_positiva(media: float, desviacion: float):
    if media <= 0 or desviacion <= 0:
        raise ValueError("La media y la desviación normal deben ser mayores que cero")
    distribucion = NormalDist(mu=media, sigma=desviacion)
    while True:
        rnd = random.random()
        if rnd <= 0 or rnd >= 1:
            continue
        valor = distribucion.inv_cdf(rnd)
        if valor > 0:
            return rnd, valor


def generar_uniforme(minimo: float, maximo: float):
    if minimo < 0 or maximo <= minimo:
        raise ValueError("El intervalo uniforme debe cumplir 0 <= mínimo < máximo")
    rnd = random.random()
    return rnd, minimo + rnd * (maximo - minimo)


def generar_edad_exponencial(media: float, edad_minima: int):
    if media <= 0:
        raise ValueError("La media de edad debe ser mayor que cero")
    rnd = random.random()
    while rnd >= 1:
        rnd = random.random()
    edad = int(-media * math.log(1 - rnd))
    return rnd, max(edad_minima, edad)


def _numero(params: dict, nombre: str, default, tipo=float, minimo=None, maximo=None):
    try:
        valor = tipo(params.get(nombre, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"El parámetro '{nombre}' no es válido") from exc
    if minimo is not None and valor < minimo:
        raise ValueError(f"El parámetro '{nombre}' debe ser >= {minimo}")
    if maximo is not None and valor > maximo:
        raise ValueError(f"El parámetro '{nombre}' debe ser <= {maximo}")
    return valor


def _normalizar_franjas(params: dict, nombre: str, defaults: list[dict]):
    recibidas = params.get(nombre, defaults)
    if not isinstance(recibidas, list) or not recibidas:
        raise ValueError(f"'{nombre}' debe ser una lista no vacía")

    franjas = []
    for indice, franja in enumerate(recibidas):
        if not isinstance(franja, dict):
            raise ValueError(f"Franja {indice + 1} de '{nombre}' inválida")
        try:
            normalizada = {
                "inicio": float(franja["inicio"]),
                "fin": float(franja["fin"]),
                "media": float(franja["media"]),
                "desviacion": float(franja["desviacion"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Franja {indice + 1} de '{nombre}' incompleta") from exc
        if (
            normalizada["inicio"] < 0
            or normalizada["fin"] <= normalizada["inicio"]
            or normalizada["media"] <= 0
            or normalizada["desviacion"] <= 0
        ):
            raise ValueError(f"Franja {indice + 1} de '{nombre}' fuera de rango")
        franjas.append(normalizada)
    return sorted(franjas, key=lambda item: item["inicio"])


def _tiempo_segun_horario(reloj: float, franjas: list[dict]):
    reloj_dia = reloj % DURACION_DIA
    if reloj > 0 and math.isclose(reloj_dia, 0.0, abs_tol=1e-9):
        reloj_dia = DURACION_DIA
    for franja in franjas:
        if franja["inicio"] <= reloj_dia < franja["fin"]:
            return franja["media"], franja["desviacion"]
    return franjas[-1]["media"], franjas[-1]["desviacion"]


def obtener_tiempo_pintura(reloj: float, franjas: list[dict]):
    return _tiempo_segun_horario(reloj, franjas)


def obtener_tiempo_fotografia(reloj: float, franjas: list[dict]):
    return _tiempo_segun_horario(reloj, franjas)


def formatear_hora_legible(reloj: float):
    if reloj > 0 and math.isclose(reloj % DURACION_DIA, 0.0, abs_tol=1e-9):
        dia = max(1, math.ceil(reloj / DURACION_DIA))
        segundos_dia = DURACION_DIA
    else:
        dia = int(reloj // DURACION_DIA) + 1
        segundos_dia = reloj % DURACION_DIA

    segundos_desde_medianoche = int(round(9 * 3600 + segundos_dia))
    hora = (segundos_desde_medianoche // 3600) % 24
    minuto = (segundos_desde_medianoche % 3600) // 60
    return dia, f"{hora:02d}:{minuto:02d}"


def _redondear(valor):
    if valor is None:
        return "-"
    if isinstance(valor, bool):
        return "Sí" if valor else "No"
    if isinstance(valor, float):
        if not math.isfinite(valor):
            return "-"
        return round(valor, 4)
    return valor


def _capturar_visitante(visitante: Visitante):
    return {
        "id": visitor_id if (visitor_id := visitante.id) != 0 else "Anon",
        "puerta": visitante.puerta,
        "edad": visitante.edad,
        "estado": visitante.estado,
        "tiempo_arribo": _redondear(visitante.tiempo_arribo),
        "hora_ingreso_muestra": _redondear(visitante.hora_ingreso_muestra),
        "hora_inicio_espera_ventanilla": _redondear(visitante.hora_inicio_espera_ventanilla),
        "tiempo_espera_ventanilla": _redondear(visitante.tiempo_espera_ventanilla),
        "ventanilla_asignada": visitante.ventanilla_asignada,
        "hora_inicio_atencion_ventanilla": _redondear(visitante.hora_inicio_atencion_ventanilla),
        "hora_fin_atencion_ventanilla": _redondear(visitante.hora_fin_atencion_ventanilla),
        "hora_ingreso_pintura": _redondear(visitante.hora_ingreso_pintura),
        "abandono_sala_pintura": _redondear(visitante.abandono_sala_pintura),
        "va_a_fotografia": _redondear(visitante.va_a_fotografia),
        "quiere_cerveza": _redondear(visitante.quiere_cerveza),
        "hora_inicio_espera_cerveza": _redondear(visitante.hora_inicio_espera_cerveza),
        "tiempo_espera_cerveza": _redondear(visitante.tiempo_espera_cerveza),
        "hora_inicio_servir_cerveza": _redondear(visitante.hora_inicio_servir_cerveza),
        "fin_servir_cerveza": _redondear(visitante.fin_servir_cerveza),
        "fin_tomar_cerveza": _redondear(visitante.fin_tomar_cerveza),
        "hora_ingreso_fotografia": _redondear(visitante.hora_ingreso_fotografia),
        "abandono_sala_fotografia": _redondear(visitante.abandono_sala_fotografia),
        "hora_salida_sistema": _redondear(visitante.hora_salida_sistema),
        "tiempo_permanencia": _redondear(visitante.tiempo_permanencia),
    }


def capturar_visitantes_activos(visitantes_activos: dict[int, Visitante]):
    return [
        _capturar_visitante(visitante)
        for visitante in sorted(visitantes_activos.values(), key=lambda item: item.id)
    ]


def _datos_evento_vacios():
    return {
        "Rnd llegada A": "-", "T entre llegada A": "-",
        "Rnd llegada B": "-", "T entre llegada B": "-",
        "Rnd llegada C": "-", "T entre llegada C": "-",
        "Rnd de eleccion de ventanilla": "-", "numero de ventanilla": "-",
        "Rnd fin at ventanillas": "-", "Tiempo de atencion": "-",
        "Rnd fin paso pintura": "-", "Tiempo en pintura": "-",
        "Fin paso sala pintura": "-",
        "Rnd va a fotografia": "-", "va a fotografia (si/no)": "-",
        "Rnd quier cerveza": "-", "quiere cerveza  (si/no)": "-",
        "RND fin servir cerveza": "-", "Tiempo de servir": "-",
        "Rnd edad": "-", "edad": "-",
        "T tomar cerveza (RK4)": "-", "Fin tomar cerveza": "-", # <-- CONTENEDORES INICIALES EN GUION
        "Rnd fin paso Fotografia": "-", "T en fotografia": "-",
        "Fin paso fotografia": "-",
    }


def _estado_servidor(servidor: Optional[Servidor]):
    if servidor is None:
        return "-"
    if servidor.estado == "Libre":
        return "Libre"
    return f"Ocupado (V{servidor.visitante.id})"


def _fin_servidor(servidor: Optional[Servidor]):
    if servidor is None or servidor.fin is None:
        return "-"
    return round(servidor.fin, 4)


def construir_fila_vector(
    iteracion: int,
    evento_actual: str,
    reloj: float,
    datos_evento: dict,
    proximas_llegadas: dict,
    ventanillas: list[list[Servidor]],
    colas_ventanillas: list[deque],
    servidores_cerveza: list[Servidor],
    cola_cervezas: deque,
    personas_en_pintura: int,
    personas_en_fotografia: int,
    acumuladores: dict,
    visitantes_activos: dict[int, Visitante],
    incluir_visitantes: bool,
):
    def servidor_ventanilla(numero_ventanilla: int, numero_empleado: int):
        try:
            return ventanillas[numero_ventanilla - 1][numero_empleado - 1]
        except IndexError:
            return None

    def servidor_cerveza(numero: int):
        try:
            return servidores_cerveza[numero - 1]
        except IndexError:
            return None

    dia, hora = formatear_hora_legible(reloj)

    fila = {
        "Iteración": iteracion,
        "Evento": evento_actual,
        "Reloj seg": round(reloj, 4),
        "Dia": dia,
        "Hora": hora,
        "Rnd llegada A": datos_evento["Rnd llegada A"],
        "T entre llegada A": datos_evento["T entre llegada A"],
        "Proxima llegada A": _redondear(proximas_llegadas["A"]),
        "Rnd llegada B": datos_evento["Rnd llegada B"],
        "T entre llegada B": datos_evento["T entre llegada B"],
        "Proxima llegada B": _redondear(proximas_llegadas["B"]),
        "Rnd llegada C": datos_evento["Rnd llegada C"],
        "T entre llegada C": datos_evento["T entre llegada C"],
        "Proxima llegada C": _redondear(proximas_llegadas["C"]),
        "Rnd de eleccion de ventanilla": datos_evento["Rnd de eleccion de ventanilla"],
        "numero de ventanilla": datos_evento["numero de ventanilla"],
        "Rnd fin at ventanillas": datos_evento["Rnd fin at ventanillas"],
        "Tiempo de atencion": datos_evento["Tiempo de atencion"],
        "Fin Atencion emp 1 vent 1": _fin_servidor(servidor_ventanilla(1, 1)),
        "Fin Atencion emp 2 vent 1": _fin_servidor(servidor_ventanilla(1, 2)),
        "Fin Atencion emp 1 vent 2": _fin_servidor(servidor_ventanilla(2, 1)),
        "Fin Atencion emp 2 vent 2": _fin_servidor(servidor_ventanilla(2, 2)),
        "Rnd fin paso pintura": datos_evento["Rnd fin paso pintura"],
        "Tiempo en pintura": datos_evento["Tiempo en pintura"],
        "Fin paso sala pintura": datos_evento["Fin paso sala pintura"],
        "Rnd va a fotografia": datos_evento["Rnd va a fotografia"],
        "va a fotografia (si/no)": datos_evento["va a fotografia (si/no)"],
        "Rnd quier cerveza": datos_evento["Rnd quier cerveza"],
        "quiere cerveza  (si/no)": datos_evento["quiere cerveza  (si/no)"],
        "RND fin servir cerveza": datos_evento["RND fin servir cerveza"],
        "Tiempo de servir": datos_evento["Tiempo de servir"],
        "Fin servir cerveza 1": _fin_servidor(servidor_cerveza(1)),
        "Fin servir cerveza 2": _fin_servidor(servidor_cerveza(2)),
        "Rnd edad": datos_evento["Rnd edad"],
        "edad": datos_evento["edad"],
        "T tomar cerveza (RK4)": datos_evento["T tomar cerveza (RK4)"],  # <-- NUEVA COLUMNA DINÁMICA LOCAL
        "Fin tomar cerveza": datos_evento["Fin tomar cerveza"],          # <-- NUEVA COLUMNA DINÁMICA LOCAL
        "Rnd fin paso Fotografia": datos_evento["Rnd fin paso Fotografia"],
        "T en fotografia": datos_evento["T en fotografia"],
        "Fin paso fotografia": datos_evento["Fin paso fotografia"],
        "Empleado 1 ventanilla 1": _estado_servidor(servidor_ventanilla(1, 1)),
        "Empleado 2 ventanilla 1": _estado_servidor(servidor_ventanilla(1, 2)),
        "cola ventanilla 1": len(colas_ventanillas[0]) if len(colas_ventanillas) >= 1 else 0,
        "Empleado 1 ventanilla 2": _estado_servidor(servidor_ventanilla(2, 1)),
        "Empleado 2 ventanilla 2": _estado_servidor(servidor_ventanilla(2, 2)),
        "Cola Ventanilla 2": len(colas_ventanillas[1]) if len(colas_ventanillas) >= 2 else 0,
        "Servidor de cerveza": _estado_servidor(servidor_cerveza(1)),
        "Servidor de cerveza 2": _estado_servidor(servidor_cerveza(2)),
        "Cola cervezas": len(cola_cervezas),
        "Ac de tiempo en cola cerveza": round(acumuladores["espera_cerveza"], 4),
        "cant de personas atendidas en cerveza": acumuladores["atendidos_cerveza"],
        "Ac de tiempo frente a ventanilla 1": round(acumuladores["espera_ventanillas"][0], 4) if len(acumuladores["espera_ventanillas"]) >= 1 else 0,
        "cant de personas con acceso a ventanilla 1": acumuladores["atendidos_ventanillas"][0] if len(acumuladores["atendidos_ventanillas"]) >= 1 else 0,
        "Ac de tiempo frente a ventanilla 2": round(acumuladores["espera_ventanillas"][1], 4) if len(acumuladores["espera_ventanillas"]) >= 2 else 0,
        "cant de personas con acceso a ventanilla 2": acumuladores["atendidos_ventanillas"][1] if len(acumuladores["atendidos_ventanillas"]) >= 2 else 0,
        "Ac de tiempo de permanencia en la exposicion": round(acumuladores["permanencia"], 4),
        "Cant de personas que salen de la exposicion": acumuladores["salieron"],
    }

    if incluir_visitantes:
        fila["_visitantes"] = capturar_visitantes_activos(visitantes_activos)
    return fila


def simular_exposicion(params: dict):
    if not isinstance(params, dict):
        raise TypeError("Los parámetros deben enviarse como un objeto JSON")

    iteraciones_max = _numero(params, "iteraciones_totales", 50_000, int, minimo=1, maximo=100_000)
    mostrar_desde = _numero(params, "mostrar_desde", 0, int, minimo=0)
    cantidad_a_mostrar = _numero(params, "cantidad_a_mostrar", 100, int, minimo=1, maximo=5_000)
    cantidad_dias = _numero(params, "cantidad_dias", 1, int, minimo=1, maximo=365)
    tiempo_solicitado = _numero(params, "tiempo_max_segundos", cantidad_dias * DURACION_DIA, float, minimo=0)
    tiempo_objetivo = min(tiempo_solicitado, cantidad_dias * DURACION_DIA)

    semilla = params.get("semilla")
    if semilla in ("", None):
        semilla = None
    else:
        try:
            semilla = int(semilla)
        except (TypeError, ValueError) as exc:
            raise ValueError("El parámetro 'semilla' debe ser entero") from exc
    random.seed(semilla)

    puertas = {
        "A": {"media": _numero(params, "media_puerta_a", 90.0, float, minimo=0.0001), "desviacion": _numero(params, "desviacion_puerta_a", 30.0, float, minimo=0.0001), "habilitacion": 0.0},
        "B": {"media": _numero(params, "media_puerta_b", 120.0, float, minimo=0.0001), "desviacion": _numero(params, "desviacion_puerta_b", 40.0, float, minimo=0.0001), "habilitacion": _numero(params, "habilitacion_puerta_b", 7_200.0, float, minimo=0, maximo=DURACION_DIA)},
        "C": {"media": _numero(params, "media_puerta_c", 60.0, float, minimo=0.0001), "desviacion": _numero(params, "desviacion_puerta_c", 20.0, float, minimo=0.0001), "habilitacion": _numero(params, "habilitacion_puerta_c", 18_000.0, float, minimo=0, maximo=DURACION_DIA)},
    }

    probabilidad_folleto = _numero(params, "probabilidad_pedir_folleto", 0.60, float, minimo=0, maximo=1)
    tiempo_atencion_min = _numero(params, "tiempo_atencion_min", 5.0, float, minimo=0)
    tiempo_atencion_max = _numero(params, "tiempo_atencion_max", 15.0, float, minimo=0.0001)
    cantidad_ventanillas = _numero(params, "cantidad_ventanillas", 2, int, minimo=1, maximo=10)
    empleados_por_ventanilla = _numero(params, "empleados_por_ventanilla", 2, int, minimo=1, maximo=10)

    probabilidad_fotografia = _numero(params, "probabilidad_fotografia", 0.40, float, minimo=0, maximo=1)
    probabilidad_degustar = _numero(params, "probabilidad_degustar", 0.50, float, minimo=0, maximo=1)
    cantidad_servidores_cerveza = _numero(params, "cantidad_servidores_cerveza", 2, int, minimo=1, maximo=20)
    tiempo_servir_min = _numero(params, "tiempo_servir_cerveza_min", 50.0, float, minimo=0)
    tiempo_servir_max = _numero(params, "tiempo_servir_cerveza_max", 90.0, float, minimo=0.0001)
    media_edad = _numero(params, "media_edad", 30.0, float, minimo=0.0001)
    edad_minima = _numero(params, "edad_minima_degustacion", 18, int, minimo=0, maximo=150)
    h_rk4 = _numero(params, "h_rk4", 0.05, float, minimo=0.0001, maximo=1)

    if tiempo_atencion_max <= tiempo_atencion_min:
        raise ValueError("'tiempo_atencion_max' debe ser mayor que 'tiempo_atencion_min'")
    if tiempo_servir_max <= tiempo_servir_min:
        raise ValueError("'tiempo_servir_cerveza_max' debe ser mayor que el mínimo")

    franjas_pintura = _normalizar_franjas(params, "franjas_pintura", FRANJAS_PINTURA_DEFAULT)
    franjas_fotografia = _normalizar_franjas(params, "franjas_fotografia", FRANJAS_FOTOGRAFIA_DEFAULT)

    parametros_usados = {
        "iteraciones_totales": iteraciones_max, "mostrar_desde": mostrar_desde, "cantidad_a_mostrar": cantidad_a_mostrar,
        "tiempo_max_segundos_solicitado": tiempo_solicitado, "tiempo_max_segundos_efectivo": tiempo_objetivo,
        "cantidad_dias": cantidad_dias, "semilla": semilla, "media_puerta_a": puertas["A"]["media"],
        "desviacion_puerta_a": puertas["A"]["desviacion"], "media_puerta_b": puertas["B"]["media"],
        "desviacion_puerta_b": puertas["B"]["desviacion"], "media_puerta_c": puertas["C"]["media"],
        "desviacion_puerta_c": puertas["C"]["desviacion"], "habilitacion_puerta_b": puertas["B"]["habilitacion"],
        "habilitacion_puerta_c": puertas["C"]["habilitacion"], "probabilidad_pedir_folleto": probabilidad_folleto,
        "tiempo_atencion_min": tiempo_atencion_min, "tiempo_atencion_max": tiempo_atencion_max,
        "cantidad_ventanillas": cantidad_ventanillas, "empleados_por_ventanilla": empleados_por_ventanilla,
        "probabilidad_fotografia": probabilidad_fotografia, "franjas_pintura": franjas_pintura,
        "franjas_fotografia": franjas_fotografia, "probabilidad_degustar": probabilidad_degustar,
        "cantidad_servidores_cerveza": cantidad_servidores_cerveza, "tiempo_servir_cerveza_min": tiempo_servir_min,
        "tiempo_servir_cerveza_max": tiempo_servir_max, "media_edad": media_edad, "edad_minima_degustacion": edad_minima,
        "h_rk4": h_rk4,
    }

    reloj = 0.0
    iteracion = 0
    secuencia = 0
    proximo_control = 900.0
    total_visitantes = 0
    personas_en_pintura = 0
    personas_en_fotografia = 0

    ventanillas = [[Servidor() for _ in range(empleados_por_ventanilla)] for _ in range(cantidad_ventanillas)]
    colas_ventanillas = [deque() for _ in range(cantidad_ventanillas)]
    servidores_cerveza = [Servidor() for _ in range(cantidad_servidores_cerveza)]
    cola_cervezas = deque()

    fines_pintura = []
    fines_tomar_cerveza = []
    fines_fotografia = []
    visitantes_activos: dict[int, Visitante] = {}

    acumuladores = {
        "espera_ventanillas": [0.0 for _ in range(cantidad_ventanillas)],
        "atendidos_ventanillas": [0 for _ in range(cantidad_ventanillas)],
        "permanencia": 0.0, "salieron": 0, "folletos": 0, "fotografia": 0,
        "espera_cerveza": 0.0, "atendidos_cerveza": 0, "max_cola_cerveza": 0,
    }

    vector_estado_parcial = []
    metricas_15min = []
    ultima_fila = {}

    def siguiente_secuencia():
        nonlocal secuencia
        secuencia += 1
        return secuencia

    def programar_llegada(puerta: str, desde: Optional[float] = None):
        configuracion = puertas[puerta]
        rnd, intervalo = generar_normal_positiva(configuracion["media"], configuracion["desviacion"])

        if desde is None:
            dia = 0
            base = configuracion["habilitacion"]
        else:
            dia = int(desde // DURACION_DIA)
            if desde > 0 and math.isclose(desde % DURACION_DIA, 0.0, abs_tol=1e-9):
                base = (dia * DURACION_DIA) + configuracion["habilitacion"]
            else:
                base = desde

        candidata = base + intervalo
        fin_dia = (dia + 1) * DURACION_DIA
        
        if candidata > fin_dia:
            dia += 1
            candidata = (dia * DURACION_DIA) + configuracion["habilitacion"] + intervalo
            
        if dia >= cantidad_dias:
            candidata = INFINITO
        return rnd, intervalo, candidata

    proximas_llegadas = {}
    datos_iniciales = _datos_evento_vacios()
    for puerta in ("A", "B", "C"):
        rnd, intervalo, proxima = programar_llegada(puerta)
        proximas_llegadas[puerta] = proxima
        datos_iniciales[f"Rnd llegada {puerta}"] = round(rnd, 6)
        datos_iniciales[f"T entre llegada {puerta}"] = round(intervalo, 4)

    def mandar_visitante_a_pintura(visitante: Visitante, tiempo: float, datos_evento: dict):
        nonlocal personas_en_pintura
        media, desviacion = obtener_tiempo_pintura(tiempo, franjas_pintura)
        rnd, duracion = generar_normal_positiva(media, desviacion)
        fin = tiempo + duracion
        visitante.estado = "En sala pintura"
        visitante.hora_ingreso_pintura = tiempo
        visitante.abandono_sala_pintura = fin
        personas_en_pintura += 1
        heapq.heappush(fines_pintura, (fin, siguiente_secuencia(), visitante))
        datos_evento["Rnd fin paso pintura"] = round(rnd, 6)
        datos_evento["Tiempo en pintura"] = round(duracion, 4)
        datos_evento["Fin paso sala pintura"] = round(fin, 4)

    def mandar_visitante_a_fotografia(visitante: Visitante, tiempo: float, datos_evento: dict):
        nonlocal personas_en_fotografia
        media, desviacion = obtener_tiempo_fotografia(tiempo, franjas_fotografia)
        rnd, duracion = generar_normal_positiva(media, desviacion)
        fin = tiempo + duracion
        visitante.estado = "En sala fotografia"
        visitante.hora_ingreso_fotografia = tiempo
        visitante.abandono_sala_fotografia = fin
        personas_en_fotografia += 1
        heapq.heappush(fines_fotografia, (fin, siguiente_secuencia(), visitante))
        datos_evento["Rnd fin paso Fotografia"] = round(rnd, 6)
        datos_evento["T en fotografia"] = round(duracion, 4)
        datos_evento["Fin paso fotografia"] = round(fin, 4)

    def registrar_espera_ventanilla(
        visitante: Visitante, indice_ventanilla: int, tiempo_actual: float
    ):
        """Acumula la espera cuando el visitante sale de la cola para ser atendido."""
        if visitante.hora_inicio_espera_ventanilla is None:
            raise ValueError(
                f"El visitante {visitante.id} no tiene hora de inicio de espera "
                "en ventanilla"
            )

        tiempo_espera = max(
            0.0, tiempo_actual - visitante.hora_inicio_espera_ventanilla
        )
        visitante.tiempo_espera_ventanilla = tiempo_espera
        acumuladores["espera_ventanillas"][indice_ventanilla] += tiempo_espera
        acumuladores["atendidos_ventanillas"][indice_ventanilla] += 1

    def iniciar_atencion_ventanilla(indice_ventanilla: int, indice_empleado: int, tiempo: float, datos_evento: dict):
        servidor = ventanillas[indice_ventanilla][indice_empleado]
        cola = colas_ventanillas[indice_ventanilla]
        if servidor.estado != "Libre" or not cola:
            return False

        visitante = cola.popleft()
        rnd, duracion = generar_uniforme(tiempo_atencion_min, tiempo_atencion_max)
        registrar_espera_ventanilla(visitante, indice_ventanilla, tiempo)

        visitante.estado = f"Siendo atendido ventanilla {indice_ventanilla + 1}"
        visitante.hora_inicio_atencion_ventanilla = tiempo
        visitante.hora_fin_atencion_ventanilla = tiempo + duracion
        servidor.estado = "Ocupado"
        servidor.visitante = visitante
        servidor.fin = tiempo + duracion
        datos_evento["Rnd fin at ventanillas"] = round(rnd, 6)
        datos_evento["Tiempo de atencion"] = round(duracion, 4)
        return True

    def iniciar_atenciones_disponibles(indice_ventanilla: int, tiempo: float, datos_evento: dict):
        for indice_empleado in range(empleados_por_ventanilla):
            iniciar_atencion_ventanilla(indice_ventanilla, indice_empleado, tiempo, datos_evento)

    def registrar_espera_cerveza(visitante: Visitante, tiempo_actual: float):
        """Acumula la espera únicamente cuando el visitante sale de la cola."""
        if visitante.hora_inicio_espera_cerveza is None:
            raise ValueError(
                f"El visitante {visitante.id} no tiene hora de inicio de espera en cerveza"
            )

        tiempo_espera = max(
            0.0, tiempo_actual - visitante.hora_inicio_espera_cerveza
        )
        visitante.tiempo_espera_cerveza = tiempo_espera
        acumuladores["espera_cerveza"] += tiempo_espera
        acumuladores["atendidos_cerveza"] += 1

    def iniciar_servicio_cerveza(indice_servidor: int, tiempo: float, datos_evento: dict):
        servidor = servidores_cerveza[indice_servidor]
        if servidor.estado != "Libre" or not cola_cervezas:
            return False

        visitante = cola_cervezas.popleft()
        rnd, duracion = generar_uniforme(tiempo_servir_min, tiempo_servir_max)
        registrar_espera_cerveza(visitante, tiempo)

        visitante.estado = "Siendo servido cerveza"
        visitante.hora_inicio_servir_cerveza = tiempo
        visitante.fin_servir_cerveza = tiempo + duracion
        servidor.estado = "Ocupado"
        servidor.visitante = visitante
        servidor.fin = tiempo + duracion
        datos_evento["RND fin servir cerveza"] = round(rnd, 6)
        datos_evento["Tiempo de servir"] = round(duracion, 4)
        return True

    def iniciar_servicios_cerveza_disponibles(tiempo: float, datos_evento: dict):
        for indice_servidor in range(cantidad_servidores_cerveza):
            iniciar_servicio_cerveza(indice_servidor, tiempo, datos_evento)

    def registrar_salida(visitante: Visitante, tiempo: float):
        visitante.estado = "Salió"
        visitante.hora_salida_sistema = tiempo
        visitante.tiempo_permanencia = tiempo - visitante.tiempo_arribo
        acumuladores["permanencia"] += visitante.tiempo_permanencia
        acumuladores["salieron"] += 1
        visitantes_activos.pop(visitante.id, None)

    def registrar_metricas_15_minutos(tiempo: float):
        dia, hora = formatear_hora_legible(tiempo)
        metricas_15min.append({
            "reloj_segundos": round(tiempo, 4),
            "dia": dia,
            "hora": hora,
            "personas_en_sala_pintura": personas_en_pintura,
            "personas_en_sala_fotografia": personas_en_fotografia,
        })

    def guardar_fila(numero_iteracion: int, evento: str, tiempo: float, datos_evento: dict):
        nonlocal ultima_fila
        esta_en_rango = mostrar_desde <= numero_iteracion < mostrar_desde + cantidad_a_mostrar
        fila = construir_fila_vector(
            numero_iteracion, evento, tiempo, datos_evento, proximas_llegadas, ventanillas,
            colas_ventanillas, servidores_cerveza, cola_cervezas, personas_en_pintura,
            personas_en_fotografia, acumuladores, visitantes_activos, esta_en_rango
        )
        if esta_en_rango:
            vector_estado_parcial.append(fila)
        ultima_fila = {clave: valor for clave, valor in fila.items() if clave != "_visitantes"}

    guardar_fila(0, "Inicialización", 0.0, datos_iniciales)

    while iteracion < iteraciones_max:
        candidatos = []
        dia_actual = int(reloj // DURACION_DIA)
        proximo_cierre_dia = (dia_actual + 1) * DURACION_DIA

        candidatos.append((proximo_cierre_dia, -1, 0, "Cierre Fin de Jornada", None))

        for orden, puerta in enumerate(("A", "B", "C")):
            candidatos.append((proximas_llegadas[puerta], 5 + orden, orden, f"Llegada {puerta}", puerta))

        for indice_ventanilla, empleados in enumerate(ventanillas):
            for indice_empleado, servidor in enumerate(empleados):
                if servidor.fin is not None:
                    nombre = f"Fin Atencion emp {indice_empleado + 1} vent {indice_ventanilla + 1}"
                    desempate = indice_ventanilla * 100 + indice_empleado
                    candidatos.append((servidor.fin, 0, desempate, nombre, (indice_ventanilla, indice_empleado)))

        if fines_pintura:
            fin, orden, visitante = fines_pintura[0]
            candidatos.append((fin, 1, orden, "Fin paso sala pintura", visitante))

        for indice_servidor, servidor in enumerate(servidores_cerveza):
            if servidor.fin is not None:
                candidatos.append((servidor.fin, 2, indice_servidor, f"Fin servir cerveza {indice_servidor + 1}", indice_servidor))

        if fines_tomar_cerveza:
            fin, orden, visitante = fines_tomar_cerveza[0]
            candidatos.append((fin, 3, orden, "Fin tomar cerveza", visitante))

        if fines_fotografia:
            fin, orden, visitante = fines_fotografia[0]
            candidatos.append((fin, 4, orden, "Fin paso fotografia", visitante))

        tiempo_evento, _, _, evento_actual, referencia = min(candidatos)

        if math.isinf(tiempo_evento) or tiempo_evento > tiempo_objetivo:
            if not math.isclose(reloj, tiempo_objetivo, abs_tol=1e-9):
                iteracion += 1
                reloj = tiempo_objetivo
                guardar_fila(iteracion, "Fin simulación X", reloj, _datos_evento_vacios())
            break

        while proximo_control <= tiempo_evento and proximo_control <= tiempo_objetivo:
            registrar_metricas_15_minutos(proximo_control)
            proximo_control += 900.0

        reloj = tiempo_evento
        iteracion += 1
        datos_evento = _datos_evento_vacios()

        if evento_actual == "Cierre Fin de Jornada":
            personas_en_pintura = 0
            personas_en_fotografia = 0
            visitantes_activos.clear()
            fines_pintura.clear()
            fines_tomar_cerveza.clear()
            fines_fotografia.clear()
            cola_cervezas.clear()
            
            for empleados in ventanillas:
                for servidor in empleados:
                    servidor.estado = "Libre"
                    servidor.visitante = None
                    servidor.fin = None
            for servidor in servidores_cerveza:
                servidor.estado = "Libre"
                servidor.visitante = None
                servidor.fin = None
            for q in colas_ventanillas:
                q.clear()

            guardar_fila(iteracion, evento_actual, reloj, datos_evento)

            proximo_dia_inicio = proximo_cierre_dia
            if dia_actual + 1 >= cantidad_dias or proximo_dia_inicio >= tiempo_objetivo:
                break

            reloj = proximo_dia_inicio + 1.0

            datos_evento_manana = _datos_evento_vacios()

            for puerta in ("A", "B", "C"):
                rnd, intervalo, proxima = programar_llegada(puerta, proximo_dia_inicio)
                proximas_llegadas[puerta] = proxima
                datos_evento_manana[f"Rnd llegada {puerta}"] = round(rnd, 6)
                datos_evento_manana[f"T entre llegada {puerta}"] = round(intervalo, 4)

            proximo_control = proximo_dia_inicio + 900.0
            
            iteracion += 1
            guardar_fila(iteracion, "Apertura Inicio de Jornada", reloj, datos_evento_manana)
            continue

        if evento_actual.startswith("Llegada "):
            puerta = referencia
            total_visitantes += 1
            visitante = Visitante(id=total_visitantes, puerta=puerta, tiempo_arribo=reloj, hora_ingreso_muestra=reloj)
            visitantes_activos[visitante.id] = visitante

            rnd_llegada, intervalo, proxima = programar_llegada(puerta, reloj)
            proximas_llegadas[puerta] = proxima
            datos_evento[f"Rnd llegada {puerta}"] = round(rnd_llegada, 6)
            datos_evento[f"T entre llegada {puerta}"] = round(intervalo, 4)

            rnd_destino = random.random()
            datos_evento["Rnd de eleccion de ventanilla"] = round(rnd_destino, 6)
            if rnd_destino < probabilidad_folleto:
                amplitud = probabilidad_folleto / cantidad_ventanillas
                indice_ventanilla = min(int(rnd_destino / amplitud), cantidad_ventanillas - 1)
                visitante.ventanilla_asignada = indice_ventanilla + 1
                visitante.hora_inicio_espera_ventanilla = reloj
                visitante.estado = f"En cola ventanilla {indice_ventanilla + 1}"
                colas_ventanillas[indice_ventanilla].append(visitante)
                acumuladores["folletos"] += 1
                datos_evento["numero de ventanilla"] = indice_ventanilla + 1
                iniciar_atenciones_disponibles(indice_ventanilla, reloj, datos_evento)
            else:
                datos_evento["numero de ventanilla"] = "Directo"
                mandar_visitante_a_pintura(visitante, reloj, datos_evento)

        elif evento_actual.startswith("Fin Atencion"):
            indice_ventanilla, indice_empleado = referencia
            servidor = ventanillas[indice_ventanilla][indice_empleado]
            visitante = servidor.visitante
            servidor.estado = "Libre"
            servidor.visitante = None
            servidor.fin = None
            visitante.hora_fin_atencion_ventanilla = reloj
            mandar_visitante_a_pintura(visitante, reloj, datos_evento)
            iniciar_atenciones_disponibles(indice_ventanilla, reloj, datos_evento)

        elif evento_actual == "Fin paso sala pintura":
            _, _, visitante = heapq.heappop(fines_pintura)
            personas_en_pintura -= 1
            visitante.abandono_sala_pintura = reloj
            rnd_fotografia = random.random()
            va_a_fotografia = rnd_fotografia < probabilidad_fotografia
            visitante.va_a_fotografia = va_a_fotografia
            datos_evento["Rnd va a fotografia"] = round(rnd_fotografia, 6)
            datos_evento["va a fotografia (si/no)"] = "Sí" if va_a_fotografia else "No"

            if not va_a_fotografia:
                registrar_salida(visitante, reloj)
            else:
                acumuladores["fotografia"] += 1
                rnd_cerveza = random.random()
                quiere_cerveza = rnd_cerveza < probabilidad_degustar
                visitante.quiere_cerveza = quiere_cerveza
                datos_evento["Rnd quier cerveza"] = round(rnd_cerveza, 6)
                datos_evento["quiere cerveza  (si/no)"] = "Sí" if quiere_cerveza else "No"

                if quiere_cerveza:
                    rnd_edad, edad = generar_edad_exponencial(media_edad, edad_minima)
                    visitante.edad = edad
                    visitante.tiempo_tomar_cerveza, _ = calcular_tiempo_cerveza(edad, h_rk4)
                    visitante.estado = "En cola cervezas"
                    visitante.hora_inicio_espera_cerveza = reloj
                    cola_cervezas.append(visitante)
                    acumuladores["max_cola_cerveza"] = max(
                        acumuladores["max_cola_cerveza"], len(cola_cervezas)
                    )
                    datos_evento["Rnd edad"] = round(rnd_edad, 6)
                    datos_evento["edad"] = edad
                    iniciar_servicios_cerveza_disponibles(reloj, datos_evento)
                else:
                    mandar_visitante_a_fotografia(visitante, reloj, datos_evento)

        elif evento_actual.startswith("Fin servir cerveza"):
            indice_servidor = referencia
            servidor = servidores_cerveza[indice_servidor]
            visitante = servidor.visitante
            servidor.estado = "Libre"
            servidor.visitante = None
            servidor.fin = None

            visitante.fin_servir_cerveza = reloj
            visitante.estado = "Tomando cerveza"
            
            # Cálculo de fin de Runge Kutta guardado puntualmente aquí
            visitante.fin_tomar_cerveza = reloj + visitante.tiempo_tomar_cerveza
            
            datos_evento["T tomar cerveza (RK4)"] = round(visitante.tiempo_tomar_cerveza, 4)  # <-- REGISTRO LOCAL
            datos_evento["Fin tomar cerveza"] = round(visitante.fin_tomar_cerveza, 4)          # <-- REGISTRO LOCAL

            heapq.heappush(fines_tomar_cerveza, (visitante.fin_tomar_cerveza, siguiente_secuencia(), visitante))
            iniciar_servicios_cerveza_disponibles(reloj, datos_evento)

        elif evento_actual == "Fin tomar cerveza":
            _, _, visitante = heapq.heappop(fines_tomar_cerveza)
            visitante.fin_tomar_cerveza = reloj
            mandar_visitante_a_fotografia(visitante, reloj, datos_evento)

        elif evento_actual == "Fin paso fotografia":
            _, _, visitante = heapq.heappop(fines_fotografia)
            personas_en_fotografia -= 1
            visitante.abandono_sala_fotografia = reloj
            registrar_salida(visitante, reloj)

        guardar_fila(iteracion, evento_actual, reloj, datos_evento)

    def promedio(total: float, cantidad: int):
        return round(total / candy, 4) if (candy := cantidad) else 0.0

    metricas_finales = {
        "tiempo_promedio_cola_ventanilla_1_segundos": promedio(acumuladores["espera_ventanillas"][0], acumuladores["atendidos_ventanillas"][0]) if cantidad_ventanillas >= 1 else 0.0,
        "tiempo_promedio_cola_ventanilla_2_segundos": promedio(acumuladores["espera_ventanillas"][1], acumuladores["atendidos_ventanillas"][1]) if cantidad_ventanillas >= 2 else 0.0,
        "tiempo_promedio_permanencia_exposicion_segundos": promedio(acumuladores["permanencia"], acumuladores["salieron"]),
        "total_visitantes_ingresaron": total_visitantes,
        "porcentaje_visitantes_pidieron_folleto": round(100 * acumuladores["folletos"] / total_visitantes, 4) if total_visitantes else 0.0,
        "porcentaje_visitantes_fotografia": round(100 * acumuladores["fotografia"] / total_visitantes, 4) if total_visitantes else 0.0,
        "tiempo_promedio_espera_cerveza_segundos": promedio(acumuladores["espera_cerveza"], acumuladores["atendidos_cerveza"]),
        "maxima_cola_cerveza": acumuladores["max_cola_cerveza"],
    }

    return vector_estado_parcial, ultima_fila, metricas_finales, metricas_15min, parametros_usados
