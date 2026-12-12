"""Verifica el archivo generacional y su reproducción sin abrir ventanas."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pygame

from algoritmo_genetico import AlgoritmoGenetico
from demostracion_visual import (
    RUTA_ENTRENAMIENTO,
    SEGUNDOS_ENTRE_GENERACIONES,
    DemostracionVisual,
    cargar_registros_evolucion,
)
from entrenar_agente import guardar_resultados


def evaluar_suma(vector, semillas):
    """Calcula una aptitud controlada a partir del vector."""
    aptitud = float(np.sum(vector))
    partidas = [
        {
            "semilla": semilla,
            "aptitud": aptitud,
            "motivo_terminacion": "colision",
        }
        for semilla in semillas
    ]
    return aptitud, partidas


class PruebasRegistroEvolutivo(unittest.TestCase):
    def test_un_individuo_por_generacion_y_copias_independientes(self):
        algoritmo = AlgoritmoGenetico(
            tamano_poblacion=3, generaciones=2,
            probabilidad_cruzamiento=0, probabilidad_mutacion=0,
        )
        with patch(
            "algoritmo_genetico.evaluar_solucion", side_effect=evaluar_suma
        ):
            resultado = algoritmo.ejecutar()
        registros = resultado["mejores_individuos_por_generacion"]
        self.assertEqual(
            [registro["generacion"] for registro in registros], [0, 1, 2]
        )
        primero, segundo, tercero = [
            registro["vector_parametros"] for registro in registros
        ]
        np.testing.assert_array_equal(primero, segundo)
        np.testing.assert_array_equal(primero, tercero)
        self.assertFalse(np.shares_memory(primero, segundo))
        self.assertFalse(np.shares_memory(primero, resultado["mejor_vector"]))
        primero[0] += 1
        self.assertNotEqual(primero[0], segundo[0])
        np.testing.assert_array_equal(segundo, resultado["mejor_vector"])

    def test_json_con_vectores_finitos_y_metricas_del_historial(self):
        algoritmo = AlgoritmoGenetico(tamano_poblacion=3, generaciones=2)
        with (
            TemporaryDirectory() as temporal,
            patch(
                "algoritmo_genetico.evaluar_solucion", side_effect=evaluar_suma
            ),
            patch(
                "entrenar_agente.evaluar_solucion", side_effect=evaluar_suma
            ),
            patch("entrenar_agente.CARPETA_ENTRENAMIENTO", Path(temporal)),
        ):
            resultado = algoritmo.ejecutar()
            carpeta = guardar_resultados(algoritmo, resultado, 0.0)
            registros = cargar_registros_evolucion(carpeta)
            with (carpeta / "historial_generaciones.csv").open(
                encoding="utf-8", newline=""
            ) as archivo:
                historial = list(csv.DictReader(archivo))

        self.assertEqual(len(registros), len(historial))
        self.assertEqual(len(registros), 3)
        for registro, fila in zip(registros, historial):
            vector = registro["vector_parametros"]
            self.assertEqual(len(vector), 25)
            self.assertTrue(np.all(np.isfinite(vector)))
            self.assertEqual(float(np.sum(vector)), registro["mejor_aptitud"])
            self.assertEqual(
                {campo: str(registro[campo]) for campo in fila}, fila
            )


class PruebasReproduccionEvolutiva(unittest.TestCase):
    def setUp(self):
        self.ruta = Path(self.enterContext(TemporaryDirectory()))
        self.archivo = self.ruta / "mejores_individuos_por_generacion.json"
        self.registros = [
            {
                "generacion": generacion,
                "vector_parametros": [0.0] * 24 + [float(generacion - 1)],
                "mejor_aptitud": 50.0 + generacion,
                "aptitud_promedio": 35.0 + generacion,
                "mejor_aptitud_historica": 50.0 + generacion,
                "evaluaciones_acumuladas": 30 * (generacion + 1),
            }
            for generacion in range(3)
        ]
        self.archivo.write_text(json.dumps(self.registros), encoding="utf-8")

    def crear_demostracion(self, **opciones):
        return DemostracionVisual(
            "evolucion", ruta_entrenamiento=self.ruta, **opciones
        )

    def pulsar_tecla(self, demostracion, tecla):
        evento = pygame.event.Event(pygame.KEYDOWN, key=tecla)
        return demostracion.procesar_evento(evento)

    def test_carga_y_validacion_del_historial_evolutivo(self):
        self.assertEqual(cargar_registros_evolucion(self.ruta), self.registros)
        self.registros[1]["vector_parametros"][5] = float("nan")
        self.archivo.write_text(json.dumps(self.registros), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "generación 1"):
            cargar_registros_evolucion(self.ruta)
        self.registros[1]["vector_parametros"] = [0.0] * 24
        self.archivo.write_text(json.dumps(self.registros), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "generación 1"):
            cargar_registros_evolucion(self.ruta)

    def test_cambio_de_generacion_reinicia_y_conserva_la_semilla(self):
        demostracion = self.crear_demostracion(generacion_inicial=1)
        self.assertEqual(demostracion.semilla, 101)
        estado_inicial = demostracion.entorno.obtener_estado()
        demostracion.actualizar_simulacion()
        red = demostracion.redes["evolucion"]
        self.pulsar_tecla(demostracion, pygame.K_RIGHT)
        self.assertEqual(demostracion.generacion_actual, 2)
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
        np.testing.assert_array_equal(
            demostracion.entorno.obtener_estado(), estado_inicial
        )
        self.assertIs(demostracion.redes["evolucion"], red)
        self.assertEqual(red.sesgo_capa_salida, 1.0)

    def test_navegacion_limitada_e_inicio_y_fin(self):
        demostracion = self.crear_demostracion(semilla=919)
        demostracion.actualizar_simulacion()
        self.pulsar_tecla(demostracion, pygame.K_LEFT)
        self.assertEqual(demostracion.generacion_actual, 0)
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 1)
        self.pulsar_tecla(demostracion, pygame.K_END)
        self.pulsar_tecla(demostracion, pygame.K_RIGHT)
        self.assertEqual(demostracion.generacion_actual, 2)
        self.pulsar_tecla(demostracion, pygame.K_HOME)
        self.assertEqual(demostracion.generacion_actual, 0)
        self.assertEqual(demostracion.semilla, 919)
        with self.assertRaises(ValueError):
            self.crear_demostracion(generacion_inicial=3)

    def test_reproduccion_automatica_avanza_y_termina_en_la_ultima(self):
        demostracion = self.crear_demostracion()
        self.pulsar_tecla(demostracion, pygame.K_a)
        self.assertTrue(demostracion.reproduccion_automatica)
        for generacion in range(3):
            self.assertEqual(demostracion.generacion_actual, generacion)
            while not demostracion.entorno.partida_terminada:
                demostracion.actualizar_simulacion()
            instante = demostracion.instante_anterior
            with patch(
                "demostracion_visual.perf_counter",
                return_value=instante + SEGUNDOS_ENTRE_GENERACIONES + 0.1,
            ):
                demostracion.actualizar_por_tiempo()
            if generacion < 2:
                self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
        self.assertEqual(demostracion.generacion_actual, 2)
        self.assertFalse(demostracion.reproduccion_automatica)
        self.assertTrue(demostracion.entorno.partida_terminada)

    def test_pausa_impide_avanzar_la_partida_y_la_reproduccion(self):
        demostracion = self.crear_demostracion(velocidad=8)
        self.pulsar_tecla(demostracion, pygame.K_a)
        self.pulsar_tecla(demostracion, pygame.K_p)
        with patch(
            "demostracion_visual.perf_counter",
            return_value=demostracion.instante_anterior + 5,
        ):
            demostracion.actualizar_por_tiempo()
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
        self.pulsar_tecla(demostracion, pygame.K_p)
        while not demostracion.entorno.partida_terminada:
            demostracion.actualizar_simulacion()
        self.pulsar_tecla(demostracion, pygame.K_p)
        with patch(
            "demostracion_visual.perf_counter",
            return_value=demostracion.instante_anterior + 5,
        ):
            demostracion.actualizar_por_tiempo()
        self.assertEqual(demostracion.generacion_actual, 0)
        self.assertEqual(demostracion.segundos_resultado, 0)

    def test_aceleracion_ejecuta_las_mismas_acciones(self):
        resultados = []
        pasos_del_primer_fotograma = []
        for velocidad in (1, 8):
            demostracion = self.crear_demostracion(velocidad=velocidad)
            entorno = demostracion.entorno
            instante = demostracion.instante_anterior
            with (
                patch("demostracion_visual.perf_counter") as reloj,
                patch.object(
                    entorno, "ejecutar_paso", wraps=entorno.ejecutar_paso
                ) as ejecutar,
            ):
                for fotograma in range(1, 121):
                    reloj.return_value = instante + fotograma / 64
                    demostracion.actualizar_por_tiempo()
                    if fotograma == 1:
                        pasos_del_primer_fotograma.append(ejecutar.call_count)
                    if entorno.partida_terminada:
                        break
                self.assertTrue(entorno.partida_terminada)
                resultados.append((
                    ejecutar.call_args_list,
                    demostracion.calcular_aptitud(),
                    entorno.altura_pajaro,
                    entorno.tuberias,
                ))
        self.assertEqual(pasos_del_primer_fotograma, [0, 7])
        self.assertEqual(resultados[0], resultados[1])

    def test_corrida_antigua_conserva_sus_modos(self):
        demostracion = DemostracionVisual(
            "optimizada", ruta_entrenamiento=RUTA_ENTRENAMIENTO
        )
        with patch("sys.stderr"):
            self.assertTrue(self.pulsar_tecla(demostracion, pygame.K_4))
        self.assertEqual(demostracion.modo, "optimizada")
        self.assertTrue(demostracion.error_carga)
        self.assertEqual(demostracion.semilla, 2001)
        self.pulsar_tecla(demostracion, pygame.K_2)
        self.assertEqual(demostracion.modo, "aleatoria")
        self.pulsar_tecla(demostracion, pygame.K_1)
        self.assertEqual(demostracion.modo, "manual")

    def test_panel_distingue_entrenamiento_y_partida_visual(self):
        demostracion = self.crear_demostracion(generacion_inicial=1)
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            pygame.font.init()
            try:
                demostracion.preparar_ventana()
                with patch.object(
                    demostracion, "dibujar_filas_panel",
                    wraps=demostracion.dibujar_filas_panel,
                ) as filas:
                    demostracion.dibujar_entorno()
                entrenamiento, partida = [
                    llamada.args[0] for llamada in filas.call_args_list
                ]
                self.assertIn(
                    ("Mejor de la generación", "51.00"), entrenamiento
                )
                self.assertIn(
                    ("Promedio de la población", "36.00"), entrenamiento
                )
                self.assertIn(("Aptitud de esta partida", 0), partida)
                self.assertIn(("Semilla", 101), partida)
            finally:
                pygame.font.quit()
                pygame.display.quit()
