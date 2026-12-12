"""Verifica los modos de PSO y la evaluación complementaria."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pygame

import evaluar_agente
import generar_graficas
from demostracion_visual import (
    ALTO_PANEL,
    RUTA_ENTRENAMIENTO,
    RUTA_EVOLUCION,
    RUTA_PSO,
    SEGUNDOS_ENTRE_GENERACIONES,
    TAMANO_VENTANA,
    DemostracionVisual,
    cargar_registros_evolucion,
)
from funcion_aptitud import SEMILLAS_PRUEBA, evaluar_solucion


def vector_de_red(red):
    """Recupera los parámetros en el orden original del archivo."""
    return np.concatenate((
        red.pesos_capa_oculta.ravel(),
        red.sesgos_capa_oculta,
        red.pesos_capa_salida,
        [red.sesgo_capa_salida],
    ))


def pulsar_tecla(demostracion, tecla):
    """Envía un evento de teclado sin pulsaciones físicas."""
    evento = pygame.event.Event(pygame.KEYDOWN, key=tecla)
    return demostracion.procesar_evento(evento)


class PruebasModosPso(unittest.TestCase):
    def test_carga_optimizada_pso_y_rechazo_de_una_solucion_ga(self):
        solucion = evaluar_agente.cargar_solucion(
            RUTA_PSO, metaheuristica_esperada="PSO"
        )
        demostracion = DemostracionVisual("optimizada_pso")
        self.assertEqual(demostracion.semilla, 2001)
        np.testing.assert_array_equal(
            vector_de_red(demostracion.redes["optimizada_pso"]),
            solucion["vector_parametros"],
        )
        with self.assertRaisesRegex(ValueError, "corresponder a PSO"):
            DemostracionVisual("optimizada_pso", ruta_pso=RUTA_ENTRENAMIENTO)

    def test_carga_los_31_registros_de_iteracion_y_su_gbest(self):
        registros = cargar_registros_evolucion(RUTA_PSO, "iteracion")
        self.assertEqual(
            [registro["iteracion"] for registro in registros], list(range(31))
        )
        for registro in registros:
            self.assertEqual(len(registro["vector_parametros"]), 25)
        registro = registros[9]
        self.assertAlmostEqual(registro["mejor_aptitud"], 4073.3333333333335)
        self.assertEqual(registro["mejor_aptitud_historica"], 12900)
        solucion = evaluar_agente.cargar_solucion(RUTA_PSO)
        self.assertEqual(
            registro["vector_parametros"], solucion["vector_parametros"]
        )

    def test_cambio_entre_seis_modos_con_rutas_independientes(self):
        demostracion = DemostracionVisual(
            "manual", ruta_entrenamiento=RUTA_EVOLUCION, ruta_pso=RUTA_PSO,
            generacion_inicial=1, iteracion_inicial=9,
        )
        secuencia = (
            (pygame.K_2, "aleatoria", 2001),
            (pygame.K_3, "optimizada", 2001),
            (pygame.K_4, "evolucion", 101),
            (pygame.K_5, "optimizada_pso", 2001),
            (pygame.K_6, "evolucion_pso", 101),
            (pygame.K_1, "manual", 2001),
            (pygame.K_4, "evolucion", 101),
        )
        for tecla, modo, semilla in secuencia:
            with self.subTest(modo=modo):
                self.assertTrue(pulsar_tecla(demostracion, tecla))
                self.assertEqual(demostracion.modo, modo)
                self.assertEqual(demostracion.semilla, semilla)
                self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)

        rutas = {"optimizada": RUTA_EVOLUCION, "optimizada_pso": RUTA_PSO}
        for modo, ruta in rutas.items():
            solucion = evaluar_agente.cargar_solucion(ruta)
            np.testing.assert_array_equal(
                vector_de_red(demostracion.redes[modo]),
                solucion["vector_parametros"],
            )
        self.assertEqual(demostracion.generacion_actual, 1)
        self.assertIn("generacion", demostracion.registros_evolucion[1])
        pulsar_tecla(demostracion, pygame.K_6)
        self.assertEqual(demostracion.generacion_actual, 9)
        registro = demostracion.registros_evolucion[9]
        self.assertEqual(registro["iteracion"], 9)
        np.testing.assert_array_equal(
            vector_de_red(demostracion.redes["evolucion_pso"]),
            registro["vector_parametros"],
        )

    def test_ga_antiguo_sigue_funcionando_y_pso_usa_su_propia_ruta(self):
        demostracion = DemostracionVisual(
            "optimizada", ruta_entrenamiento=RUTA_ENTRENAMIENTO
        )
        with patch("sys.stderr"):
            pulsar_tecla(demostracion, pygame.K_4)
        self.assertEqual(demostracion.modo, "optimizada")
        self.assertTrue(demostracion.error_carga)
        pulsar_tecla(demostracion, pygame.K_5)
        self.assertEqual(demostracion.modo, "optimizada_pso")
        pulsar_tecla(demostracion, pygame.K_6)
        self.assertEqual(demostracion.modo, "evolucion_pso")
        pulsar_tecla(demostracion, pygame.K_3)
        self.assertEqual(demostracion.modo, "optimizada")
        self.assertFalse(demostracion.error_carga)

    def test_navegacion_pausa_y_reproduccion_con_semilla_fija(self):
        demostracion = DemostracionVisual("evolucion_pso", semilla=101)
        estado = demostracion.entorno.obtener_estado()
        pulsar_tecla(demostracion, pygame.K_END)
        pulsar_tecla(demostracion, pygame.K_RIGHT)
        self.assertEqual(demostracion.generacion_actual, 30)
        pulsar_tecla(demostracion, pygame.K_HOME)
        pulsar_tecla(demostracion, pygame.K_LEFT)
        self.assertEqual(demostracion.generacion_actual, 0)
        pulsar_tecla(demostracion, pygame.K_RIGHT)
        self.assertEqual(demostracion.generacion_actual, 1)
        self.assertEqual(demostracion.semilla, 101)
        np.testing.assert_array_equal(
            estado, demostracion.entorno.obtener_estado()
        )

        pulsar_tecla(demostracion, pygame.K_HOME)
        pulsar_tecla(demostracion, pygame.K_a)
        pulsar_tecla(demostracion, pygame.K_p)
        demostracion.actualizar_simulacion()
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
        pulsar_tecla(demostracion, pygame.K_p)
        while not demostracion.entorno.partida_terminada:
            demostracion.actualizar_simulacion()
        pulsar_tecla(demostracion, pygame.K_p)
        with patch(
            "demostracion_visual.perf_counter",
            return_value=demostracion.instante_anterior + 5,
        ):
            demostracion.actualizar_por_tiempo()
        self.assertEqual(demostracion.generacion_actual, 0)
        pulsar_tecla(demostracion, pygame.K_p)
        instante = demostracion.instante_anterior
        instante += SEGUNDOS_ENTRE_GENERACIONES + 1
        with patch("demostracion_visual.perf_counter", return_value=instante):
            demostracion.actualizar_por_tiempo()
        self.assertEqual(demostracion.generacion_actual, 1)
        self.assertEqual(demostracion.semilla, 101)
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
        np.testing.assert_array_equal(
            estado, demostracion.entorno.obtener_estado()
        )

    def test_metricas_pso_equivalentes_en_reproduccion_acelerada(self):
        solucion = evaluar_agente.cargar_solucion(RUTA_PSO)
        _, partidas = evaluar_solucion(solucion["vector_parametros"], (101,))
        for velocidad in (1, 8):
            with self.subTest(velocidad=velocidad):
                demostracion = DemostracionVisual(
                    "evolucion_pso", iteracion_inicial=9, velocidad=velocidad
                )
                entorno = demostracion.entorno
                with patch("demostracion_visual.perf_counter") as reloj:
                    while not entorno.partida_terminada:
                        reloj.return_value = demostracion.instante_anterior + 1
                        demostracion.actualizar_por_tiempo()
                esperado = partidas[0]
                self.assertEqual(
                    entorno.pasos_ejecutados, esperado["pasos_ejecutados"]
                )
                self.assertEqual(
                    entorno.fotogramas_sobrevividos,
                    esperado["fotogramas_sobrevividos"],
                )
                self.assertEqual(
                    entorno.tuberias_superadas, esperado["tuberias_superadas"]
                )
                self.assertEqual(
                    demostracion.calcular_aptitud(), esperado["aptitud"]
                )
                self.assertTrue(entorno.vivo)

    def test_panel_y_grafica_pso_muestran_gbest_y_caben_los_controles(self):
        demostracion = DemostracionVisual("evolucion_pso", iteracion_inicial=9)
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            pygame.font.init()
            try:
                demostracion.preparar_ventana()
                with (
                    patch.object(
                        demostracion, "dibujar_filas_panel",
                        wraps=demostracion.dibujar_filas_panel,
                    ) as filas,
                    patch.object(
                        demostracion, "dibujar_texto",
                        wraps=demostracion.dibujar_texto,
                    ) as textos,
                    patch.object(
                        pygame.draw, "lines", wraps=pygame.draw.lines
                    ) as linea,
                ):
                    demostracion.dibujar_entorno()

                entrenamiento = filas.call_args_list[0].args[0]
                self.assertIn(
                    ("Mejor de la iteración", "4073.33"), entrenamiento
                )
                self.assertIn(
                    ("Mejor histórica global (gBest)", "12900.00"),
                    entrenamiento,
                )
                puntos = linea.call_args.args[3]
                self.assertEqual(puntos[6][1], puntos[9][1])
                self.assertLess(puntos[6][1], puntos[0][1])
                controles = [
                    llamada.args for llamada in textos.call_args_list
                    if llamada.args[2][1] >= ALTO_PANEL
                ]
                self.assertIn("6 Evolución PSO", controles[0][1])
                for _, texto, (horizontal, vertical), fuente, *_ in controles:
                    ancho, alto = fuente.size(texto)
                    self.assertLessEqual(horizontal + ancho, TAMANO_VENTANA[0])
                    self.assertLessEqual(vertical + alto, TAMANO_VENTANA[1])
            finally:
                pygame.font.quit()
                pygame.display.quit()


class PruebasGeneralizacionPso(unittest.TestCase):
    def test_evaluacion_ejecuta_solo_pso_y_guarda_las_diez_partidas(self):
        partidas = [
            {
                "semilla": semilla,
                "fotogramas_sobrevividos": 5000,
                "pasos_ejecutados": 5000,
                "tuberias_superadas": 79,
                "segundos_supervivencia": 5000 / 60,
                "aptitud": 12900,
                "motivo_terminacion": "limite",
            }
            for semilla in SEMILLAS_PRUEBA
        ]
        with (
            patch(
                "evaluar_agente.evaluar_solucion",
                return_value=(12900, partidas),
            ) as evaluar,
            patch("evaluar_agente.generar_vector_aleatorio") as inicializar,
        ):
            metricas, resumen = evaluar_agente.evaluar_generalizacion_pso(
                RUTA_PSO
            )
        solucion = evaluar_agente.cargar_solucion(RUTA_PSO)
        evaluar.assert_called_once_with(
            solucion["vector_parametros"], SEMILLAS_PRUEBA
        )
        inicializar.assert_not_called()
        with TemporaryDirectory() as temporal:
            with patch.object(
                evaluar_agente, "CARPETA_EVALUACION", Path(temporal)
            ):
                carpeta = evaluar_agente.guardar_evaluacion(metricas, resumen)
            archivo = carpeta / "resumen_evaluacion.json"
            guardado = json.loads(archivo.read_text(encoding="utf-8"))
            with (carpeta / "metricas_por_partida.csv").open(
                newline="", encoding="utf-8"
            ) as archivo_csv:
                filas = list(csv.DictReader(archivo_csv))
        self.assertEqual(len(filas), 10)
        configuraciones = {fila["configuracion"] for fila in filas}
        self.assertEqual(configuraciones, {"optimizada_pso"})
        self.assertEqual(guardado["metaheuristica"], "PSO")
        self.assertEqual(guardado["partidas_referencia_repetidas"], 0)
        datos = guardado["configuraciones"]["optimizada_pso"]
        self.assertEqual(datos["partidas_completadas"], 10)
        self.assertEqual(datos["estadisticas"]["aptitud"]["media"], 12900)

    def test_grafica_reutiliza_los_dos_csv_y_rechaza_semillas_distintas(self):
        with TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            ga, pso = raiz / "ga", raiz / "pso"
            series = (
                (ga, {"aleatoria": 37, "optimizada": 800}, {}),
                (pso, {"optimizada_pso": 12900}, {"metaheuristica": "PSO"}),
            )
            for ruta, aptitudes, resumen in series:
                ruta.mkdir()
                resumen["semillas_prueba"] = list(SEMILLAS_PRUEBA)
                archivo = ruta / "resumen_evaluacion.json"
                archivo.write_text(json.dumps(resumen), encoding="utf-8")
                with (ruta / "metricas_por_partida.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as archivo_csv:
                    escritor = csv.writer(archivo_csv)
                    escritor.writerow(("configuracion", "semilla", "aptitud"))
                    escritor.writerows(
                        (configuracion, semilla, aptitud)
                        for configuracion, aptitud in aptitudes.items()
                        for semilla in SEMILLAS_PRUEBA
                    )
            with (
                patch.object(
                    generar_graficas, "CARPETA_GRAFICAS", raiz / "graficas"
                ),
                patch.object(
                    generar_graficas, "graficar_aptitud_por_semilla",
                    wraps=generar_graficas.graficar_aptitud_por_semilla,
                ) as graficar,
            ):
                generar = generar_graficas.generar_grafica_generalizacion_pso
                carpeta = generar(ga, pso)
                aptitudes = graficar.call_args.args[2]
                self.assertEqual(len(aptitudes), 30)
                self.assertEqual(aptitudes["aleatoria", 2001], 37)
                self.assertEqual(aptitudes["optimizada", 2001], 800)
                self.assertEqual(aptitudes["optimizada_pso", 2001], 12900)
                imagen = carpeta / "generalizacion_aleatoria_ga_pso.png"
                self.assertTrue(imagen.is_file())
                archivo = pso / "resumen_evaluacion.json"
                resumen["semillas_prueba"] = list(range(2002, 2012))
                archivo.write_text(json.dumps(resumen), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "diez semillas"):
                    generar(ga, pso)
