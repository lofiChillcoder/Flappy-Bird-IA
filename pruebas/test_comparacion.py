"""Verifica el protocolo, sus archivos y sus gráficas con datos controlados."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import comparar_metaheuristicas
from algoritmo_genetico import AlgoritmoGenetico
from evaluar_agente import cargar_solucion
from funcion_aptitud import SEMILLAS_ENTRENAMIENTO
from graficar_comparacion import generar_graficas_comparativas


def evaluar_para_pruebas(vector, semillas):
    """Genera aptitudes distintas sin ejecutar partidas de Flappy Bird."""
    aptitud = 1000 + float(np.sum(vector))
    return aptitud, [
        {
            "semilla": semilla,
            "aptitud": aptitud,
            "motivo_terminacion": "colision",
        }
        for semilla in semillas
    ]


def leer_csv(ruta):
    """Lee filas para comprobar las salidas del experimento controlado."""
    with ruta.open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


class PruebasComparacion(unittest.TestCase):
    def test_estadisticas_poblacionales_y_fallos_por_umbral(self):
        filas = [
            {
                "mejor_aptitud_historica_final": 100,
                "aptitud_promedio_final": 45,
                "segundos_optimizacion": 2,
                "evaluacion_umbral_1000": None,
                "evaluacion_umbral_12900": None,
            },
            {
                "mejor_aptitud_historica_final": 1200,
                "aptitud_promedio_final": 65,
                "segundos_optimizacion": 4,
                "evaluacion_umbral_1000": 25,
                "evaluacion_umbral_12900": None,
            },
        ]
        resumen = comparar_metaheuristicas.resumir_algoritmo(filas)
        self.assertEqual(resumen["mejor_aptitud"], 1200)
        self.assertEqual(
            resumen["mejores_aptitudes_finales"],
            {"media": 650, "desviacion_estandar": 550},
        )
        self.assertEqual(resumen["aptitudes_promedio_finales"]["media"], 55)
        self.assertEqual(
            resumen["segundos_optimizacion"],
            {"media": 3, "desviacion_estandar": 1},
        )
        self.assertEqual(resumen["umbrales"]["1000"], {
            "ejecuciones_exitosas": 1, "porcentaje_exito": 50,
            "media": 25, "desviacion_estandar": 0,
        })
        self.assertEqual(resumen["umbrales"]["12900"], {
            "ejecuciones_exitosas": 0, "porcentaje_exito": 0,
            "media": None, "desviacion_estandar": None,
        })

    def test_ga_registra_el_primer_umbral_sin_cambiar_el_historial(self):
        genetico = AlgoritmoGenetico(tamano_poblacion=3, generaciones=1)
        aptitudes = (100, 2000, 500, 8000, 12900, 12900)
        resultados = [
            (aptitud, [
                {"semilla": semilla, "motivo_terminacion": "colision"}
                for semilla in SEMILLAS_ENTRENAMIENTO
            ])
            for aptitud in aptitudes
        ]
        with patch(
            "algoritmo_genetico.evaluar_solucion", side_effect=resultados
        ):
            resultado = genetico.ejecutar()
        self.assertEqual(
            resultado["evaluaciones_hasta_umbral"], {1000: 2, 12900: 5}
        )
        self.assertEqual(
            [fila["mejor_aptitud"] for fila in resultado["historial"]],
            [2000, 12900],
        )
        self.assertEqual(resultado["evaluaciones_totales"], 6)

    def test_archivos_graficas_y_presupuesto_emparejado(self):
        with (
            TemporaryDirectory() as temporal,
            patch.object(
                comparar_metaheuristicas, "CARPETA_COMPARACION", Path(temporal)
            ),
            patch("comparar_metaheuristicas.SEMILLAS_EJECUCIONES", (42, 43)),
            patch("comparar_metaheuristicas.TAMANO_POBLACION", 3),
            patch("comparar_metaheuristicas.RONDAS_EVOLUTIVAS", 2),
            patch(
                "algoritmo_genetico.evaluar_solucion",
                side_effect=evaluar_para_pruebas,
            ) as evaluacion_ga,
            patch(
                "enjambre_particulas.evaluar_solucion",
                side_effect=evaluar_para_pruebas,
            ) as evaluacion_pso,
            patch.object(
                comparar_metaheuristicas, "evaluar_solucion",
                side_effect=evaluar_para_pruebas,
            ) as verificacion,
            patch("builtins.print"),
        ):
            carpeta = comparar_metaheuristicas.ejecutar_comparacion()
            generar_graficas_comparativas(carpeta)
            self.assertEqual(evaluacion_ga.call_count, 18)
            self.assertEqual(evaluacion_pso.call_count, 18)
            self.assertEqual(verificacion.call_count, 4)
            for semilla in (42, 43):
                tipos_ronda = {"GA": "generacion", "PSO": "iteracion"}
                for nombre, ronda in tipos_ronda.items():
                    destino = carpeta / nombre / f"semilla_{semilla}"
                    solucion = cargar_solucion(destino)
                    self.assertEqual(solucion["metaheuristica"], nombre)
                    self.assertEqual(len(solucion["vector_parametros"]), 25)
                    ruta_resumen = destino / "resumen_ejecucion.json"
                    self.assertTrue(ruta_resumen.is_file())
                    vectores = destino / f"mejores_individuos_por_{ronda}.json"
                    self.assertEqual(len(json.loads(vectores.read_text())), 3)

            filas = leer_csv(carpeta / "resultados_por_ejecucion.csv")
            self.assertEqual(
                [(fila["algoritmo"], fila["semilla"]) for fila in filas],
                [("GA", "42"), ("PSO", "42"), ("PSO", "43"), ("GA", "43")],
            )
            self.assertEqual(
                [fila["evaluacion_umbral_12900"] for fila in filas], [""] * 4
            )
            self.assertEqual(
                [fila["evaluaciones_totales"] for fila in filas], ["9"] * 4
            )
            self.assertEqual(
                [fila["partidas_totales"] for fila in filas], ["27"] * 4
            )
            resumen = leer_csv(carpeta / "resumen_comparacion.csv")
            self.assertEqual(len(resumen), 12)
            convergencia = leer_csv(carpeta / "convergencia_promedio.csv")
            self.assertEqual(
                [fila["evaluaciones_acumuladas"] for fila in convergencia],
                ["3", "6", "9"] * 2,
            )
            ruta_resumen = carpeta / "resumen_comparacion.json"
            resumen_json = json.loads(ruta_resumen.read_text(encoding="utf-8"))
            self.assertEqual(resumen_json["totales"], {
                "evaluaciones_totales": 36, "partidas_totales": 108,
                "evaluaciones_verificacion": 4, "partidas_verificacion": 12,
            })
            self.assertEqual(
                {archivo.name for archivo in carpeta.glob("*.png")},
                {
                    "convergencia_promedio_ga_pso.png",
                    "aptitud_final_por_ejecucion.png",
                    "comparacion_aptitud_final.png",
                    "evaluaciones_hasta_umbral.png",
                    "comparacion_tiempo.png",
                    "tasa_exito.png",
                },
            )
            for archivo in carpeta.glob("*.png"):
                firma_png = b"\x89PNG\r\n\x1a\n"
                self.assertEqual(archivo.read_bytes()[:8], firma_png)
