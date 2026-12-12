"""Verifica los operadores y el presupuesto del algoritmo genético."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from algoritmo_genetico import AlgoritmoGenetico
from funcion_aptitud import SEMILLAS_ENTRENAMIENTO
from red_neuronal import PerceptronMulticapa


def evaluar_para_pruebas(individuo, semillas):
    """Devuelve una aptitud sencilla para aislar la evolución de la física."""
    aptitud = float(np.sum(individuo))
    partidas = [
        {
            "semilla": semilla,
            "aptitud": aptitud,
            "motivo_terminacion": "colision",
        }
        for semilla in semillas
    ]
    return aptitud, partidas


class PruebasAlgoritmoGenetico(unittest.TestCase):
    def test_dimensiones_y_rango_inicial(self):
        poblacion = AlgoritmoGenetico().inicializar_poblacion()
        self.assertEqual(
            poblacion.shape, (30, PerceptronMulticapa.NUMERO_PARAMETROS)
        )
        self.assertTrue(np.isrealobj(poblacion))
        self.assertTrue(np.all(np.isfinite(poblacion)))
        self.assertTrue(np.all((-1 <= poblacion) & (poblacion <= 1)))

    def test_inicializacion_reproducible(self):
        primer_algoritmo = AlgoritmoGenetico(semilla=17)
        segundo_algoritmo = AlgoritmoGenetico(semilla=17)
        np.testing.assert_array_equal(
            primer_algoritmo.inicializar_poblacion(),
            segundo_algoritmo.inicializar_poblacion(),
        )

    def test_seleccion_por_torneo(self):
        algoritmo = AlgoritmoGenetico(tamano_poblacion=4)
        poblacion = algoritmo.inicializar_poblacion()
        aptitudes = np.array([4, 30, 2, 20])
        algoritmo.generador_aleatorio = Mock()
        algoritmo.generador_aleatorio.choice.return_value = np.array([0, 2, 3])

        seleccionado = algoritmo.seleccionar_por_torneo(poblacion, aptitudes)

        np.testing.assert_array_equal(seleccionado, poblacion[3])
        algoritmo.generador_aleatorio.choice.assert_called_once_with(
            4, size=3, replace=False
        )

    def test_cruzamiento_aritmetico(self):
        algoritmo = AlgoritmoGenetico()
        primer_padre = np.ones(algoritmo.numero_parametros)
        segundo_padre = np.zeros(algoritmo.numero_parametros)
        algoritmo.generador_aleatorio = Mock()
        algoritmo.generador_aleatorio.random.side_effect = [0.5, 0.25]

        descendiente = algoritmo.realizar_cruzamiento(
            primer_padre, segundo_padre
        )

        np.testing.assert_array_equal(descendiente, np.full(25, 0.25))
        self.assertEqual(algoritmo.generador_aleatorio.random.call_count, 2)

    def test_probabilidad_cero_de_cruzamiento(self):
        algoritmo = AlgoritmoGenetico(probabilidad_cruzamiento=0)
        primer_padre = np.ones(25)
        hijo = algoritmo.realizar_cruzamiento(primer_padre, np.zeros(25))
        np.testing.assert_array_equal(hijo, primer_padre)
        self.assertFalse(np.shares_memory(hijo, primer_padre))

    def test_probabilidad_cero_de_mutacion(self):
        algoritmo = AlgoritmoGenetico(probabilidad_mutacion=0)
        individuo = np.ones(25)
        descendiente = algoritmo.aplicar_mutacion(individuo)
        np.testing.assert_array_equal(descendiente, individuo)
        self.assertFalse(np.shares_memory(descendiente, individuo))

    def test_mutacion_reproducible_de_todos_los_genes(self):
        primer_algoritmo = AlgoritmoGenetico(
            probabilidad_mutacion=1, semilla=2
        )
        segundo_algoritmo = AlgoritmoGenetico(
            probabilidad_mutacion=1, semilla=2
        )
        individuo = np.ones(25)
        primer_descendiente = primer_algoritmo.aplicar_mutacion(individuo)
        np.testing.assert_array_equal(
            primer_descendiente, segundo_algoritmo.aplicar_mutacion(individuo)
        )
        self.assertTrue(np.all(primer_descendiente != individuo))
        self.assertTrue(np.any(primer_descendiente > 1))

    def test_descendientes_preservan_padres(self):
        algoritmo = AlgoritmoGenetico(
            probabilidad_cruzamiento=0, probabilidad_mutacion=1
        )
        poblacion = algoritmo.inicializar_poblacion()
        copia_original = poblacion.copy()
        nueva = algoritmo.generar_nueva_poblacion(poblacion, np.arange(30))
        np.testing.assert_array_equal(poblacion, copia_original)
        self.assertFalse(np.shares_memory(nueva, poblacion))

    def test_elite_se_conserva_sin_cruzar_ni_mutar(self):
        algoritmo = AlgoritmoGenetico(
            probabilidad_cruzamiento=1, probabilidad_mutacion=1
        )
        poblacion = algoritmo.inicializar_poblacion()
        aptitudes = np.arange(30)
        with (
            patch.object(
                algoritmo, "realizar_cruzamiento",
                wraps=algoritmo.realizar_cruzamiento
            ) as cruzamiento,
            patch.object(
                algoritmo, "aplicar_mutacion", wraps=algoritmo.aplicar_mutacion
            ) as mutacion,
        ):
            nueva = algoritmo.generar_nueva_poblacion(poblacion, aptitudes)
        np.testing.assert_array_equal(nueva[0], poblacion[-1])
        self.assertEqual(cruzamiento.call_count, 29)
        self.assertEqual(mutacion.call_count, 29)

    def test_tamano_constante_de_poblacion(self):
        algoritmo = AlgoritmoGenetico(tamano_poblacion=6)
        poblacion = algoritmo.inicializar_poblacion()
        for _ in range(3):
            poblacion = algoritmo.generar_nueva_poblacion(
                poblacion, np.arange(6)
            )
            self.assertEqual(poblacion.shape, (6, 25))

    @patch(
        "algoritmo_genetico.evaluar_solucion", side_effect=evaluar_para_pruebas
    )
    def test_aptitud_historica_no_decrece(self, evaluacion):
        algoritmo = AlgoritmoGenetico(tamano_poblacion=6, generaciones=5)
        resultado = algoritmo.ejecutar()
        self.assertEqual(evaluacion.call_count, 36)
        historial = resultado["historial"]
        aptitudes_historicas = [
            registro["mejor_aptitud_historica"] for registro in historial
        ]
        self.assertEqual(aptitudes_historicas, sorted(aptitudes_historicas))
        self.assertEqual(
            aptitudes_historicas,
            [registro["mejor_aptitud"] for registro in historial],
        )
        mejor_vector = resultado["mejor_vector"]
        self.assertAlmostEqual(np.sum(mejor_vector), aptitudes_historicas[-1])
        self.assertEqual(
            resultado["generacion_descubrimiento"],
            aptitudes_historicas.index(aptitudes_historicas[-1]),
        )

    @patch(
        "algoritmo_genetico.evaluar_solucion", side_effect=evaluar_para_pruebas
    )
    def test_conteo_de_evaluaciones_partidas_y_registros(self, evaluacion):
        algoritmo = AlgoritmoGenetico()
        informar_generacion = Mock()
        resultado = algoritmo.ejecutar(informar_generacion)
        historial = resultado["historial"]
        self.assertEqual(evaluacion.call_count, 930)
        self.assertEqual(informar_generacion.call_count, 31)
        self.assertEqual(resultado["evaluaciones_totales"], 930)
        self.assertEqual(resultado["partidas_totales"], 2790)
        self.assertEqual(
            [registro["generacion"] for registro in historial], list(range(31))
        )
        self.assertEqual(
            [registro["evaluaciones_acumuladas"] for registro in historial],
            list(range(30, 931, 30)),
        )
        self.assertTrue(all(
            llamada.args[1] == SEMILLAS_ENTRENAMIENTO
            for llamada in evaluacion.call_args_list
        ))
        poblacion_inicial = [
            llamada.args[0] for llamada in evaluacion.call_args_list[:30]
        ]
        aptitudes_iniciales = [
            np.sum(individuo) for individuo in poblacion_inicial
        ]
        elite_inicial = poblacion_inicial[np.argmax(aptitudes_iniciales)]
        np.testing.assert_array_equal(
            evaluacion.call_args_list[30].args[0], elite_inicial
        )
