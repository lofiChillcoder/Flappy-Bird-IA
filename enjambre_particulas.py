"""Optimiza los pesos y sesgos de la RNA con un enjambre sincrónico."""

import math

import numpy as np

from funcion_aptitud import SEMILLAS_ENTRENAMIENTO, evaluar_solucion
from red_neuronal import PerceptronMulticapa
from registro_optimizacion import UMBRALES_APTITUD, registrar_umbrales


class EnjambreParticulas:
    """Maximiza la aptitud en las tres semillas de entrenamiento."""

    def __init__(
        self,
        tamano_enjambre=30,
        iteraciones=30,
        inercia=0.7,
        coeficiente_cognitivo=1.5,
        coeficiente_social=1.5,
        semilla=42,
    ):
        if type(tamano_enjambre) is not int or tamano_enjambre < 1:
            raise ValueError("Se requiere un tamaño de enjambre positivo.")
        if type(iteraciones) is not int or iteraciones < 0:
            raise ValueError("Las iteraciones deben ser un entero desde cero.")
        if type(semilla) is not int or semilla < 0:
            raise ValueError("La semilla debe ser un entero no negativo.")
        if not all(
            math.isfinite(valor) and valor >= 0
            for valor in (inercia, coeficiente_cognitivo, coeficiente_social)
        ):
            raise ValueError("Los coeficientes deben ser finitos y >= 0.")

        self.tamano_enjambre = tamano_enjambre
        self.iteraciones = iteraciones
        self.numero_parametros = PerceptronMulticapa.NUMERO_PARAMETROS
        self.inercia = inercia
        self.coeficiente_cognitivo = coeficiente_cognitivo
        self.coeficiente_social = coeficiente_social
        self.semilla = semilla
        self.generador_aleatorio = np.random.default_rng(semilla)

    def inicializar_enjambre(self):
        """Sortea toda la matriz de posiciones antes de las velocidades."""
        dimensiones = (self.tamano_enjambre, self.numero_parametros)
        posiciones = self.generador_aleatorio.uniform(-1, 1, size=dimensiones)
        velocidades = self.generador_aleatorio.uniform(
            -0.1, 0.1, size=dimensiones
        )
        return posiciones, velocidades

    def evaluar_enjambre(self, posiciones):
        """Evalúa las posiciones actuales en el orden de sus filas."""
        if not np.all(np.isfinite(posiciones)):
            raise FloatingPointError("Posiciones no finitas en el enjambre.")
        aptitudes = np.empty(len(posiciones))
        metricas_enjambre = []
        for indice, posicion in enumerate(posiciones):
            aptitud, partidas = evaluar_solucion(
                posicion, SEMILLAS_ENTRENAMIENTO
            )
            aptitudes[indice] = aptitud
            metricas_enjambre.append(partidas)
        if not np.all(np.isfinite(aptitudes)):
            raise FloatingPointError("El enjambre tiene aptitudes no finitas.")
        return aptitudes, metricas_enjambre

    def actualizar_mejores_posiciones(
        self, posiciones, aptitudes, mejores_personales, aptitudes_personales,
        mejor_global, aptitud_global,
    ):
        """Actualiza las memorias solo ante mejoras estrictas."""
        mejoras_personales = aptitudes > aptitudes_personales
        mejores_personales[mejoras_personales] = posiciones[mejoras_personales]
        aptitudes_personales[mejoras_personales] = aptitudes[
            mejoras_personales
        ]

        indice_mejor = int(np.argmax(aptitudes))
        if aptitudes[indice_mejor] > aptitud_global:
            mejor_global = posiciones[indice_mejor].copy()
            aptitud_global = float(aptitudes[indice_mejor])
        return mejor_global, aptitud_global

    def actualizar_velocidades(
        self, posiciones, velocidades, mejores_personales, mejor_global
    ):
        """Calcula movimientos usando la misma memoria global previa."""
        azar_cognitivo = self.generador_aleatorio.random(posiciones.shape)
        azar_social = self.generador_aleatorio.random(posiciones.shape)
        with np.errstate(over="raise", invalid="raise"):
            cognitivo = (
                self.coeficiente_cognitivo * azar_cognitivo
                * (mejores_personales - posiciones)
            )
            social = (
                self.coeficiente_social * azar_social
                * (mejor_global - posiciones)
            )
            nuevas_velocidades = (
                self.inercia * velocidades + cognitivo + social
            )
        if not np.all(np.isfinite(nuevas_velocidades)):
            raise FloatingPointError("PSO produjo velocidades no finitas.")
        return nuevas_velocidades

    def actualizar_posiciones(self, posiciones, velocidades):
        """Desplaza las partículas en todas las dimensiones del vector."""
        with np.errstate(over="raise", invalid="raise"):
            nuevas_posiciones = posiciones + velocidades
        if not np.all(np.isfinite(nuevas_posiciones)):
            raise FloatingPointError("PSO produjo posiciones no finitas.")
        return nuevas_posiciones

    def ejecutar(self):
        """Evalúa el enjambre inicial y ejecuta las rondas de búsqueda."""
        self.generador_aleatorio = np.random.default_rng(self.semilla)
        posiciones, velocidades = self.inicializar_enjambre()
        mejores_personales = posiciones.copy()
        aptitudes_personales = np.full(self.tamano_enjambre, -np.inf)
        mejor_global = None
        aptitud_global = -np.inf
        historial = []
        mejores_individuos = []
        evaluaciones_acumuladas = 0
        partidas_acumuladas = 0
        evaluaciones_hasta_umbral = dict.fromkeys(UMBRALES_APTITUD)
        primer_limite = None

        for iteracion in range(self.iteraciones + 1):
            try:
                if iteracion:
                    velocidades = self.actualizar_velocidades(
                        posiciones, velocidades, mejores_personales,
                        mejor_global,
                    )
                    posiciones = self.actualizar_posiciones(
                        posiciones, velocidades
                    )
                aptitudes, metricas = self.evaluar_enjambre(posiciones)
            except FloatingPointError as error:
                contexto = f"PSO (semilla {self.semilla}, ronda {iteracion})"
                raise FloatingPointError(f"{contexto}: {error}") from error

            indice_mejor = int(np.argmax(aptitudes))
            aptitud_mejor_actual = float(aptitudes[indice_mejor])
            if aptitud_mejor_actual > aptitud_global:
                iteracion_descubrimiento = iteracion
                evaluacion_descubrimiento = (
                    evaluaciones_acumuladas + indice_mejor + 1
                )
                metricas_mejor_solucion = metricas[indice_mejor]
            mejor_global, aptitud_global = self.actualizar_mejores_posiciones(
                posiciones, aptitudes, mejores_personales,
                aptitudes_personales,
                mejor_global, aptitud_global,
            )

            for aptitud, partidas in zip(aptitudes, metricas):
                evaluaciones_acumuladas += 1
                partidas_acumuladas += len(partidas)
                registrar_umbrales(
                    aptitud, evaluaciones_acumuladas, evaluaciones_hasta_umbral
                )
                if (
                    primer_limite is None
                    and len(partidas) == len(SEMILLAS_ENTRENAMIENTO)
                    and all(
                        partida["motivo_terminacion"] == "limite"
                        for partida in partidas
                    )
                ):
                    primer_limite = {
                        "iteracion": iteracion,
                        "evaluaciones_acumuladas": evaluaciones_acumuladas,
                    }

            registro = {
                "iteracion": iteracion,
                "mejor_aptitud": aptitud_mejor_actual,
                "aptitud_promedio": float(np.mean(aptitudes)),
                "mejor_aptitud_historica": aptitud_global,
                "evaluaciones_acumuladas": evaluaciones_acumuladas,
            }
            historial.append(registro)
            mejores_individuos.append({
                **registro, "vector_parametros": mejor_global.copy(),
            })

        return {
            "historial": historial,
            "mejores_individuos_por_iteracion": mejores_individuos,
            "mejor_vector": mejor_global,
            "iteracion_descubrimiento": iteracion_descubrimiento,
            "evaluacion_descubrimiento": evaluacion_descubrimiento,
            "metricas_mejor_solucion": metricas_mejor_solucion,
            "evaluaciones_totales": evaluaciones_acumuladas,
            "partidas_totales": partidas_acumuladas,
            "evaluaciones_hasta_umbral": evaluaciones_hasta_umbral,
            "primer_limite_en_todas_las_semillas": primer_limite,
        }
