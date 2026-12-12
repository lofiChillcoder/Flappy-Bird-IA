"""Verifica la evaluación y las gráficas con datos controlados."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import evaluar_agente
import generar_graficas
from demostracion_fase1 import mostrar_demostracion
from funcion_aptitud import SEMILLAS_ENTRENAMIENTO, SEMILLAS_PRUEBA


def evaluar_partidas_controladas(vector, semillas):
    """Devuelve partidas distintas para dos vectores sin simular el entorno."""
    fotogramas = 30 if vector[0] > 0 else 60
    partidas = [
        {
            "semilla": semilla,
            "fotogramas_sobrevividos": fotogramas,
            "pasos_ejecutados": fotogramas + 1,
            "tuberias_superadas": 0,
            "segundos_supervivencia": fotogramas / 60,
            "aptitud": fotogramas,
            "motivo_terminacion": "colision",
        }
        for semilla in semillas
    ]
    return float(fotogramas), partidas


class PruebasEvaluacion(unittest.TestCase):
    def setUp(self):
        directorio = self.enterContext(TemporaryDirectory())
        self.carpeta_temporal = Path(directorio)
        self.ruta_entrenamiento = self.carpeta_temporal / "corrida de prueba"
        self.ruta_entrenamiento.mkdir()
        self.solucion = {
            "arquitectura": [4, 4, 1],
            "vector_parametros": [0.0] * 25,
            "semillas_entrenamiento": list(SEMILLAS_ENTRENAMIENTO),
            "generacion_descubrimiento": 1,
            "mejor_aptitud": 90.0,
        }
        self.guardar_solucion_controlada()

    def guardar_solucion_controlada(self):
        ruta = self.ruta_entrenamiento / "mejor_solucion.json"
        ruta.write_text(json.dumps(self.solucion), encoding="utf-8")

    def guardar_evaluacion_controlada(self):
        with patch(
            "evaluar_agente.evaluar_solucion",
            side_effect=evaluar_partidas_controladas,
        ):
            metricas, resumen = evaluar_agente.evaluar_configuraciones(
                self.ruta_entrenamiento
            )
        with patch.object(
            evaluar_agente, "CARPETA_EVALUACION",
            self.carpeta_temporal / "evaluaciones",
        ):
            return evaluar_agente.guardar_evaluacion(metricas, resumen)

    def test_semillas_disjuntas_y_unicas(self):
        evaluar_agente.validar_semillas(
            SEMILLAS_PRUEBA, SEMILLAS_ENTRENAMIENTO
        )
        self.assertEqual(SEMILLAS_PRUEBA, tuple(range(2001, 2011)))
        with self.assertRaises(ValueError):
            evaluar_agente.validar_semillas(SEMILLAS_PRUEBA, (2001,))
        with self.assertRaises(ValueError):
            evaluar_agente.validar_semillas(
                (2001,) * 10, SEMILLAS_ENTRENAMIENTO
            )
        with self.assertRaises(ValueError):
            evaluar_agente.validar_semillas(
                (101, *SEMILLAS_PRUEBA[1:]), (404,)
            )

    def test_vector_aleatorio_reproduce_demostracion(self):
        vector = evaluar_agente.generar_vector_aleatorio()
        self.assertEqual(vector.shape, (25,))
        self.assertTrue(np.all((-1 <= vector) & (vector <= 1)))
        np.testing.assert_array_equal(
            vector, evaluar_agente.generar_vector_aleatorio()
        )
        with patch(
            "demostracion_fase1.evaluar_solucion", return_value=(0.0, [])
        ) as evaluacion, patch("builtins.print"):
            mostrar_demostracion()
        np.testing.assert_array_equal(vector, evaluacion.call_args.args[0])

    def test_cargar_solucion_valida_sin_redondear(self):
        self.solucion["vector_parametros"][0] = 0.12345678901234567
        self.guardar_solucion_controlada()
        cargada = evaluar_agente.cargar_solucion(self.ruta_entrenamiento)
        self.assertEqual(cargada, self.solucion)

    def test_rechazar_parametros_y_arquitectura_invalidos(self):
        for vector in ([0.0] * 24, [float("nan")] * 25, [float("inf")] * 25):
            with self.subTest(vector=vector):
                self.solucion["vector_parametros"] = vector
                self.guardar_solucion_controlada()
                with self.assertRaises(ValueError):
                    evaluar_agente.cargar_solucion(self.ruta_entrenamiento)

        self.solucion["vector_parametros"] = [0.0] * 25
        self.solucion["arquitectura"] = [3, 4, 1]
        self.guardar_solucion_controlada()
        with self.assertRaises(ValueError):
            evaluar_agente.cargar_solucion(self.ruta_entrenamiento)

    def test_media_desviacion_poblacional_y_completadas(self):
        partidas = [
            {
                "fotogramas_sobrevividos": 60, "tuberias_superadas": 0,
                "segundos_supervivencia": 1.0, "aptitud": 60,
                "motivo_terminacion": "colision",
            },
            {
                "fotogramas_sobrevividos": 180, "tuberias_superadas": 2,
                "segundos_supervivencia": 3.0, "aptitud": 380,
                "motivo_terminacion": "limite",
            },
        ]
        resumen = evaluar_agente.resumir_partidas(partidas)
        esperadas = {
            "fotogramas_sobrevividos": (120, 60),
            "tuberias_superadas": (1, 1),
            "segundos_supervivencia": (2, 1),
            "aptitud": (220, 160),
        }
        for metrica, (media, desviacion) in esperadas.items():
            self.assertEqual(
                resumen["estadisticas"][metrica],
                {"media": media, "desviacion_estandar": desviacion},
            )
        self.assertEqual(resumen["partidas_completadas"], 1)
        self.assertEqual(resumen["porcentaje_completadas"], 50)

    @patch(
        "evaluar_agente.evaluar_solucion",
        side_effect=evaluar_partidas_controladas,
    )
    def test_mismas_semillas_y_un_vector_por_configuracion(self, evaluacion):
        metricas, _ = evaluar_agente.evaluar_configuraciones(
            self.ruta_entrenamiento
        )
        self.assertEqual(evaluacion.call_count, 2)
        antes, despues = (
            llamada.args for llamada in evaluacion.call_args_list
        )
        self.assertEqual(antes[1], SEMILLAS_PRUEBA)
        self.assertEqual(despues[1], SEMILLAS_PRUEBA)
        np.testing.assert_array_equal(
            antes[0], evaluar_agente.generar_vector_aleatorio()
        )
        self.assertEqual(despues[0], self.solucion["vector_parametros"])
        self.assertEqual(len(metricas), 20)

    def test_estructura_de_csv_y_json(self):
        carpeta = self.guardar_evaluacion_controlada()
        with (carpeta / "metricas_por_partida.csv").open(
            encoding="utf-8", newline=""
        ) as archivo:
            lector = csv.DictReader(archivo)
            self.assertEqual(
                lector.fieldnames,
                [
                    "configuracion", "semilla", "fotogramas_sobrevividos",
                    "pasos_ejecutados", "tuberias_superadas",
                    "segundos_supervivencia", "aptitud", "motivo_terminacion",
                ],
            )
            partidas = list(lector)
        self.assertEqual(len(partidas), 20)
        self.assertEqual(
            {(partida["configuracion"], int(partida["semilla"]))
             for partida in partidas},
            {(configuracion, semilla)
             for configuracion in ("aleatoria", "optimizada")
             for semilla in SEMILLAS_PRUEBA},
        )
        with (carpeta / "resumen_evaluacion.csv").open(
            encoding="utf-8", newline=""
        ) as archivo:
            lector = csv.DictReader(archivo)
            self.assertEqual(
                lector.fieldnames,
                ["configuracion", "metrica", "media", "desviacion_estandar"],
            )
            self.assertEqual(len(list(lector)), 8)

        contenido = (carpeta / "resumen_evaluacion.json").read_text(
            encoding="utf-8"
        )
        resumen = json.loads(contenido)
        self.assertEqual(
            Path(resumen["ruta_entrenamiento"]), self.ruta_entrenamiento
        )
        self.assertEqual(resumen["arquitectura"], [4, 4, 1])
        self.assertEqual(resumen["semilla_parametros_aleatorios"], 42)
        self.assertEqual(len(resumen["vector_parametros_aleatorios"]), 25)
        self.assertEqual(resumen["semillas_prueba"], list(SEMILLAS_PRUEBA))
        self.assertEqual(
            resumen["semillas_entrenamiento"], list(SEMILLAS_ENTRENAMIENTO)
        )
        self.assertEqual(resumen["partidas_realizadas"], 20)
        self.assertEqual(
            resumen["desviacion_estandar"],
            {"convencion": "poblacional", "ddof": 0},
        )
        optimizada = resumen["configuraciones"]["optimizada"]
        self.assertEqual(
            optimizada["estadisticas"]["aptitud"],
            {"media": 60.0, "desviacion_estandar": 0.0},
        )
        self.assertNotEqual(carpeta, self.guardar_evaluacion_controlada())

    def test_generar_cinco_graficas_con_archivos_validos(self):
        ruta_evaluacion = self.guardar_evaluacion_controlada()
        ruta_historial = self.ruta_entrenamiento / "historial_generaciones.csv"
        ruta_historial.write_text(
            "generacion,mejor_aptitud,mejor_aptitud_historica,"
            "aptitud_promedio\n"
            "0,40,40,20\n1,90,90,55\n2,90,90,45\n",
            encoding="utf-8",
        )
        with patch.object(
            generar_graficas, "CARPETA_GRAFICAS",
            self.carpeta_temporal / "graficas",
        ):
            carpeta = generar_graficas.generar_graficas(
                self.ruta_entrenamiento, ruta_evaluacion
            )
            with self.assertRaisesRegex(ValueError, "otro entrenamiento"):
                generar_graficas.generar_graficas(
                    self.carpeta_temporal / "otra corrida", ruta_evaluacion
                )

        self.assertEqual(
            {archivo.name for archivo in carpeta.iterdir()},
            {
                "mejor_aptitud.png", "aptitud_promedio.png",
                "convergencia_algoritmo_genetico.png",
                "comparacion_antes_despues.png", "aptitud_por_semilla.png",
            },
        )
        for archivo in carpeta.iterdir():
            firma_png = b"\x89PNG\r\n\x1a\n"
            self.assertTrue(archivo.read_bytes().startswith(firma_png))
