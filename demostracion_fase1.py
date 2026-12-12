"""Muestra en consola las partidas de una red inicializada al azar."""

import numpy as np

from funcion_aptitud import SEMILLAS_ENTRENAMIENTO, evaluar_solucion
from red_neuronal import PerceptronMulticapa

SEMILLA_PARAMETROS = 42


def mostrar_demostracion():
    """Genera una red reproducible e imprime sus métricas de partida."""
    generador_aleatorio = np.random.default_rng(SEMILLA_PARAMETROS)
    vector_parametros = generador_aleatorio.uniform(
        -1, 1, PerceptronMulticapa.NUMERO_PARAMETROS
    )
    aptitud_promedio, metricas_partidas = evaluar_solucion(
        vector_parametros, SEMILLAS_ENTRENAMIENTO
    )
    for partida in metricas_partidas:
        print(partida)
    print(f"Aptitud promedio de la RNA aleatoria: {aptitud_promedio:.2f}")


if __name__ == "__main__":
    mostrar_demostracion()
