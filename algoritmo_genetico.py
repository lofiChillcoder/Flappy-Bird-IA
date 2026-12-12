"""Optimiza los parámetros de la red mediante selección, cruce y mutación."""

import math

import numpy as np

from funcion_aptitud import SEMILLAS_ENTRENAMIENTO, evaluar_solucion
from red_neuronal import PerceptronMulticapa
from registro_optimizacion import UMBRALES_APTITUD, registrar_umbrales

GENERACIONES_PREDETERMINADAS = 30
SEMILLA_PREDETERMINADA = 42


class AlgoritmoGenetico:
    """Maximiza la aptitud promedio en las semillas de entrenamiento."""

    def __init__(
        self,
        tamano_poblacion=30,
        generaciones=GENERACIONES_PREDETERMINADAS,
        tamano_torneo=3,
        probabilidad_cruzamiento=0.8,
        probabilidad_mutacion=0.1,
        desviacion_mutacion=0.3,
        semilla=SEMILLA_PREDETERMINADA,
    ):
        if not 1 <= tamano_torneo <= tamano_poblacion:
            raise ValueError("El torneo debe caber en la población.")
        if generaciones < 0:
            raise ValueError("El número de generaciones debe ser no negativo.")
        if not 0 <= probabilidad_cruzamiento <= 1:
            raise ValueError("El cruzamiento requiere probabilidad en [0, 1].")
        if not 0 <= probabilidad_mutacion <= 1:
            raise ValueError("La mutación requiere probabilidad en [0, 1].")
        if not math.isfinite(desviacion_mutacion) or desviacion_mutacion < 0:
            raise ValueError("La desviación debe ser finita y no negativa.")
        if semilla < 0:
            raise ValueError("La semilla debe ser no negativa.")

        self.tamano_poblacion = tamano_poblacion
        self.generaciones = generaciones
        self.numero_parametros = PerceptronMulticapa.NUMERO_PARAMETROS
        self.tamano_torneo = tamano_torneo
        self.probabilidad_cruzamiento = probabilidad_cruzamiento
        self.probabilidad_mutacion = probabilidad_mutacion
        self.desviacion_mutacion = desviacion_mutacion
        self.semilla = semilla
        self.generador_aleatorio = np.random.default_rng(semilla)

    def inicializar_poblacion(self):
        """Genera un vector uniforme en [-1, 1] para cada individuo."""
        dimensiones = (self.tamano_poblacion, self.numero_parametros)
        return self.generador_aleatorio.uniform(-1, 1, size=dimensiones)

    def evaluar_poblacion(self, poblacion):
        """Devuelve las aptitudes y métricas en el orden de la población."""
        aptitudes = np.empty(len(poblacion))
        metricas_poblacion = []
        for indice, individuo in enumerate(poblacion):
            aptitud, partidas = evaluar_solucion(
                individuo, SEMILLAS_ENTRENAMIENTO
            )
            aptitudes[indice] = aptitud
            metricas_poblacion.append(partidas)
        return aptitudes, metricas_poblacion

    def seleccionar_por_torneo(self, poblacion, aptitudes):
        """Selecciona al individuo más apto entre los índices del torneo."""
        indices = self.generador_aleatorio.choice(
            len(poblacion), size=self.tamano_torneo, replace=False
        )
        indice_ganador = indices[np.argmax(aptitudes[indices])]
        return poblacion[indice_ganador]

    def realizar_cruzamiento(self, primer_padre, segundo_padre):
        """Mezcla ambos padres con una sola proporción para todo el vector."""
        if self.generador_aleatorio.random() >= self.probabilidad_cruzamiento:
            return primer_padre.copy()

        alfa = self.generador_aleatorio.random()
        return alfa * primer_padre + (1 - alfa) * segundo_padre

    def aplicar_mutacion(self, individuo):
        """Perturba genes elegidos de forma independiente en una copia."""
        descendiente = individuo.copy()
        sorteos = self.generador_aleatorio.random(self.numero_parametros)
        genes_mutados = sorteos < self.probabilidad_mutacion
        cantidad_mutaciones = np.count_nonzero(genes_mutados)
        ruido = self.generador_aleatorio.normal(
            0, self.desviacion_mutacion, size=cantidad_mutaciones
        )
        descendiente[genes_mutados] += ruido
        return descendiente

    def generar_nueva_poblacion(self, poblacion, aptitudes):
        """Copia al élite y completa la población con descendientes."""
        nueva_poblacion = np.empty_like(poblacion)
        nueva_poblacion[0] = poblacion[np.argmax(aptitudes)]
        for indice in range(1, len(nueva_poblacion)):
            primer_padre = self.seleccionar_por_torneo(poblacion, aptitudes)
            segundo_padre = self.seleccionar_por_torneo(poblacion, aptitudes)
            descendiente = self.realizar_cruzamiento(
                primer_padre, segundo_padre
            )
            nueva_poblacion[indice] = self.aplicar_mutacion(descendiente)
        return nueva_poblacion

    def ejecutar(self, informar_generacion=None):
        """Evalúa la generación 0 y las generaciones evolutivas solicitadas."""
        self.generador_aleatorio = np.random.default_rng(self.semilla)
        poblacion = self.inicializar_poblacion()
        historial = []
        individuos_por_generacion = []
        evaluaciones_acumuladas = 0
        partidas_acumuladas = 0
        mejor_aptitud_historica = -np.inf
        primer_limite_en_todas_las_semillas = None
        evaluaciones_hasta_umbral = dict.fromkeys(UMBRALES_APTITUD)

        for generacion in range(self.generaciones + 1):
            aptitudes, metricas_poblacion = self.evaluar_poblacion(poblacion)
            indice_mejor = int(np.argmax(aptitudes))
            mejor_aptitud = float(aptitudes[indice_mejor])
            if mejor_aptitud > mejor_aptitud_historica:
                mejor_aptitud_historica = mejor_aptitud
                mejor_vector = poblacion[indice_mejor].copy()
                generacion_descubrimiento = generacion
                metricas_mejor_solucion = metricas_poblacion[indice_mejor]

            for aptitud, partidas in zip(aptitudes, metricas_poblacion):
                evaluaciones_acumuladas += 1
                partidas_acumuladas += len(partidas)
                registrar_umbrales(
                    aptitud, evaluaciones_acumuladas, evaluaciones_hasta_umbral
                )
                if (
                    primer_limite_en_todas_las_semillas is None
                    and len(partidas) == len(SEMILLAS_ENTRENAMIENTO)
                    and all(
                        partida["motivo_terminacion"] == "limite"
                        for partida in partidas
                    )
                ):
                    primer_limite_en_todas_las_semillas = {
                        "generacion": generacion,
                        "evaluaciones_acumuladas": evaluaciones_acumuladas,
                    }

            registro = {
                "generacion": generacion,
                "mejor_aptitud": mejor_aptitud,
                "aptitud_promedio": float(np.mean(aptitudes)),
                "mejor_aptitud_historica": mejor_aptitud_historica,
                "evaluaciones_acumuladas": evaluaciones_acumuladas,
            }
            historial.append(registro)
            individuos_por_generacion.append({
                **registro,
                "vector_parametros": poblacion[indice_mejor].copy(),
            })
            if informar_generacion is not None:
                informar_generacion(registro.copy())
            if generacion < self.generaciones:
                poblacion = self.generar_nueva_poblacion(poblacion, aptitudes)

        return {
            "historial": historial,
            "mejores_individuos_por_generacion": individuos_por_generacion,
            "mejor_vector": mejor_vector,
            "generacion_descubrimiento": generacion_descubrimiento,
            "metricas_mejor_solucion": metricas_mejor_solucion,
            "evaluaciones_totales": evaluaciones_acumuladas,
            "partidas_totales": partidas_acumuladas,
            "evaluaciones_hasta_umbral": evaluaciones_hasta_umbral,
            "primer_limite_en_todas_las_semillas": (
                primer_limite_en_todas_las_semillas
            ),
        }
