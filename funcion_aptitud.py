"""Evalúa una red neuronal en partidas reproducibles."""

import numpy as np

from entorno_flappy_bird import PASOS_POR_SEGUNDO, EntornoFlappyBird
from red_neuronal import PerceptronMulticapa

SEMILLAS_ENTRENAMIENTO = (101, 202, 303)
SEMILLAS_PRUEBA = tuple(range(2001, 2011))
RECOMPENSA_POR_TUBERIA = 100


def evaluar_solucion(vector_parametros, semillas):
    """Devuelve la aptitud promedio y las métricas de cada partida."""
    semillas = tuple(semillas)
    if not semillas:
        raise ValueError("Se necesita al menos una semilla.")

    red = PerceptronMulticapa(vector_parametros)
    entorno = EntornoFlappyBird()
    metricas_partidas = []
    for semilla in semillas:
        entorno.reiniciar(semilla)
        while not entorno.partida_terminada:
            estado = entorno.obtener_estado()
            salida = red.propagar_hacia_adelante(estado)
            accion = int(salida >= 0.5)
            entorno.ejecutar_paso(accion)

        # Superar una tubería aporta el equivalente a 100 fotogramas.
        fotogramas = entorno.fotogramas_sobrevividos
        tuberias_superadas = entorno.tuberias_superadas
        aptitud = fotogramas + RECOMPENSA_POR_TUBERIA * tuberias_superadas
        metricas_partidas.append({
            "semilla": semilla,
            "fotogramas_sobrevividos": fotogramas,
            "pasos_ejecutados": entorno.pasos_ejecutados,
            "tuberias_superadas": tuberias_superadas,
            "segundos_supervivencia": fotogramas / PASOS_POR_SEGUNDO,
            "aptitud": aptitud,
            "motivo_terminacion": "limite" if entorno.vivo else "colision",
        })

    aptitud_promedio = float(np.mean([
        partida["aptitud"] for partida in metricas_partidas
    ]))
    return aptitud_promedio, metricas_partidas
