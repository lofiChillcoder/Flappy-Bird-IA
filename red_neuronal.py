"""Calcula la propagación hacia adelante de un perceptrón 4-4-1."""

import numpy as np


class PerceptronMulticapa:
    """Transforma cuatro entradas en una salida sigmoide."""

    NUMERO_PARAMETROS = 25

    def __init__(self, vector_parametros):
        self.asignar_parametros(vector_parametros)

    def asignar_parametros(self, vector_parametros):
        """Desempaqueta pesos y sesgos en el orden de la arquitectura."""
        parametros = np.asarray(vector_parametros, dtype=float)
        if parametros.shape != (self.NUMERO_PARAMETROS,) or not np.all(
            np.isfinite(parametros)
        ):
            raise ValueError("Se requieren 25 parámetros reales finitos.")

        # Cada fila contiene los cuatro pesos de una neurona oculta.
        parametros = parametros.copy()
        self.pesos_capa_oculta = parametros[0:16].reshape(4, 4)
        self.sesgos_capa_oculta = parametros[16:20]
        self.pesos_capa_salida = parametros[20:24]
        self.sesgo_capa_salida = parametros[24]

    def propagar_hacia_adelante(self, entradas):
        """Calcula la salida sin modificar los parámetros de la red."""
        entradas = np.asarray(entradas, dtype=float)
        if entradas.shape != (4,):
            raise ValueError("La red requiere cuatro entradas.")

        suma_oculta = self.pesos_capa_oculta @ entradas + self.sesgos_capa_oculta
        activaciones_ocultas = np.tanh(suma_oculta)
        suma_salida = (
            self.pesos_capa_salida @ activaciones_ocultas + self.sesgo_capa_salida
        )
        # Limitar la suma evita desbordamientos al calcular la exponencial.
        suma_limitada = np.clip(suma_salida, -60, 60)
        return float(1 / (1 + np.exp(-suma_limitada)))
