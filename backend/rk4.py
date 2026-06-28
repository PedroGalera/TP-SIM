"""Integración RK4 usada para calcular el tiempo de tomar cerveza."""


def calcular_tiempo_cerveza(edad_inicial: int, h: float = 0.05):
    """
    Resuelve dC/dt = (t² - C) * h², con C(0) = edad.

    Se integra hasta que la velocidad se vuelve positiva. Según el enunciado,
    una unidad de t equivale a 20 segundos.
    """
    if h <= 0:
        raise ValueError("h debe ser mayor que cero")
    if edad_inicial < 0:
        raise ValueError("La edad no puede ser negativa")

    t = 0.0
    concentracion = float(edad_inicial)
    tabla = []
    max_iteraciones = 100_000

    def derivada(t_actual: float, c_actual: float) -> float:
        return (t_actual**2 - c_actual) * (h**2)

    for iteracion in range(max_iteraciones):
        velocidad = derivada(t, concentracion)

        if velocidad > 0 and t > 0:
            tabla.append(
                {
                    "iteracion": iteracion,
                    "t": round(t, 6),
                    "C": round(concentracion, 6),
                    "k1": 0.0,
                    "k2": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                    "C_siguiente": round(concentracion, 6),
                    "derivada": round(velocidad, 8),
                    "velocidad": round(velocidad, 8),
                }
            )
            return round(t * 20, 4), tabla

        k1 = derivada(t, concentracion)
        k2 = derivada(t + h / 2, concentracion + (h / 2) * k1)
        k3 = derivada(t + h / 2, concentracion + (h / 2) * k2)
        k4 = derivada(t + h, concentracion + h * k3)
        siguiente = concentracion + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

        tabla.append(
            {
                "iteracion": iteracion,
                "t": round(t, 6),
                "C": round(concentracion, 6),
                "k1": round(k1, 8),
                "k2": round(k2, 8),
                "k3": round(k3, 8),
                "k4": round(k4, 8),
                "C_siguiente": round(siguiente, 6),
                "derivada": round(velocidad, 8),
                "velocidad": round(velocidad, 8),
            }
        )

        concentracion = siguiente
        t += h

    raise RuntimeError("RK4 no alcanzó una velocidad positiva")
