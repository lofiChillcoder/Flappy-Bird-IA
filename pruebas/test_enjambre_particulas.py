"""Verifica los operadores de PSO y el conteo de evaluaciones."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from algoritmo_genetico import AlgoritmoGenetico
from enjambre_particulas import EnjambreParticulas
from funcion_aptitud import SEMILLAS_ENTRENAMIENTO


def partidas_controladas(aptitud, semillas):
    """Emula métricas para verificar la orquestación sin simular el entorno."""
    motivo = "limite" if aptitud == 12900 else "colision"
    return aptitud, [
        {"semilla": semilla, "aptitud": aptitud, "motivo_terminacion": motivo}
        for semilla in semillas
    ]


def evaluar_para_pruebas(posicion, semillas):
    """Usa la suma de parámetros como objetivo en las pruebas."""
    return partidas_controladas(float(np.sum(posicion)), semillas)


class PruebasEnjambreParticulas(unittest.TestCase):
    def test_dimensiones_e_intervalos_de_inicializacion(self):
        posiciones, velocidades = EnjambreParticulas().inicializar_enjambre()
        self.assertEqual(posiciones.shape, (30, 25))
        self.assertEqual(velocidades.shape, (30, 25))
        self.assertTrue(np.all((-1 <= posiciones) & (posiciones <= 1)))
        self.assertTrue(np.all((-0.1 <= velocidades) & (velocidades <= 0.1)))

    def test_reproducibilidad_y_posiciones_emparejadas_con_ga(self):
        for semilla in (42, 43, 44, 45, 46):
            with self.subTest(semilla=semilla):
                primero = EnjambreParticulas(semilla=semilla)
                segundo = EnjambreParticulas(semilla=semilla)
                genetico = AlgoritmoGenetico(semilla=semilla)
                posiciones, velocidades = primero.inicializar_enjambre()
                posiciones_repetidas, velocidades_repetidas = (
                    segundo.inicializar_enjambre()
                )
                np.testing.assert_array_equal(posiciones, posiciones_repetidas)
                np.testing.assert_array_equal(
                    velocidades, velocidades_repetidas
                )
                np.testing.assert_array_equal(
                    posiciones, genetico.inicializar_poblacion()
                )

    def test_velocidad_con_azar_controlado_por_dimension(self):
        enjambre = EnjambreParticulas(
            inercia=0.5, coeficiente_cognitivo=2, coeficiente_social=1
        )
        posiciones = np.array([[0, 1], [2, 3]], dtype=float)
        velocidades = np.array([[1, 2], [-1, 0]], dtype=float)
        personales = np.array([[2, 1], [1, 5]], dtype=float)
        mejor_global = np.array([4, 0], dtype=float)
        enjambre.generador_aleatorio = Mock()
        enjambre.generador_aleatorio.random.side_effect = [
            np.array([[0.5, 0.25], [0.75, 0.5]]),
            np.array([[0.25, 0.5], [0.25, 0.75]]),
        ]
        nuevas = enjambre.actualizar_velocidades(
            posiciones, velocidades, personales, mejor_global
        )
        np.testing.assert_array_equal(nuevas, [[3.5, 0.5], [-1.5, -0.25]])
        sorteos = enjambre.generador_aleatorio.random.call_args_list
        self.assertEqual([sorteo.args for sorteo in sorteos], [((2, 2),)] * 2)
        np.testing.assert_array_equal(velocidades, [[1, 2], [-1, 0]])

    def test_posiciones_sin_recorte_y_sin_aliasing(self):
        enjambre = EnjambreParticulas()
        posiciones = np.array([[1.0, -1.0], [0.5, -0.5]])
        velocidades = np.array([[0.5, -0.25], [-2.0, 2.0]])
        nuevas = enjambre.actualizar_posiciones(posiciones, velocidades)
        np.testing.assert_array_equal(nuevas, [[1.5, -1.25], [-1.5, 1.5]])
        np.testing.assert_array_equal(posiciones, [[1, -1], [0.5, -0.5]])
        self.assertFalse(np.shares_memory(nuevas, posiciones))

    def test_mejores_personales_se_actualizan_solo_si_mejoran(self):
        enjambre = EnjambreParticulas()
        posiciones = np.array([[3., 4.], [5., 6.], [7., 8.]])
        aptitudes = np.array([8., 9., 4.])
        mejores = np.zeros((3, 2))
        aptitudes_personales = np.array([8., 1., 6.])
        enjambre.actualizar_mejores_posiciones(
            posiciones, aptitudes, mejores, aptitudes_personales,
            np.ones(2), 12.0,
        )
        posiciones.fill(-1)
        np.testing.assert_array_equal(mejores, [[0, 0], [5, 6], [0, 0]])
        np.testing.assert_array_equal(aptitudes_personales, [8, 9, 6])

    def test_mejor_global_independiente_y_con_empate_estable(self):
        enjambre = EnjambreParticulas()
        posiciones = np.array([[0., 0.], [1., 2.], [4., 5.]])
        aptitudes = np.array([1., 4., 4.])
        mejores = np.zeros((3, 2))
        personales = np.full(3, -np.inf)
        mejor, aptitud = enjambre.actualizar_mejores_posiciones(
            posiciones, aptitudes, mejores, personales, None, -np.inf,
        )
        np.testing.assert_array_equal(mejor, [1, 2])
        self.assertEqual(aptitud, 4)
        posiciones.fill(-1)
        mejores.fill(-2)
        conservado, misma_aptitud = enjambre.actualizar_mejores_posiciones(
            posiciones, aptitudes, mejores, personales, mejor, aptitud,
        )
        self.assertIs(conservado, mejor)
        np.testing.assert_array_equal(conservado, [1, 2])
        self.assertEqual(misma_aptitud, 4)

    def test_historial_y_presupuesto_completo_con_enjambre_constante(self):
        enjambre = EnjambreParticulas()
        with patch(
            "enjambre_particulas.evaluar_solucion",
            side_effect=evaluar_para_pruebas,
        ) as evaluacion:
            resultado = enjambre.ejecutar()
        self.assertEqual(evaluacion.call_count, 930)
        self.assertTrue(all(
            llamada.args[0].shape == (25,)
            and llamada.args[1] == SEMILLAS_ENTRENAMIENTO
            for llamada in evaluacion.call_args_list
        ))
        self.assertEqual(resultado["evaluaciones_totales"], 930)
        self.assertEqual(resultado["partidas_totales"], 2790)
        historial = resultado["historial"]
        self.assertEqual(
            [fila["iteracion"] for fila in historial], list(range(31))
        )
        self.assertEqual(
            [fila["evaluaciones_acumuladas"] for fila in historial],
            list(range(30, 931, 30)),
        )
        historicas = [fila["mejor_aptitud_historica"] for fila in historial]
        self.assertEqual(historicas, sorted(historicas))
        aptitudes_evaluadas = [
            float(np.sum(llamada.args[0]))
            for llamada in evaluacion.call_args_list
        ]
        for umbral in (1000, 12900):
            primera = next((
                numero for numero, aptitud in enumerate(aptitudes_evaluadas, 1)
                if aptitud >= umbral
            ), None)
            self.assertEqual(
                resultado["evaluaciones_hasta_umbral"][umbral], primera
            )
        registros = resultado["mejores_individuos_por_iteracion"]
        self.assertEqual(len(registros), 31)
        for registro in registros:
            vector = registro["vector_parametros"]
            aptitud_guardada = registro["mejor_aptitud_historica"]
            self.assertAlmostEqual(np.sum(vector), aptitud_guardada)
            self.assertFalse(
                np.shares_memory(vector, resultado["mejor_vector"])
            )

    def test_umbrales_descubrimiento_y_limite_sin_parada_anticipada(self):
        enjambre = EnjambreParticulas(tamano_enjambre=3, iteraciones=1)
        aptitudes = (50, 1200, 800, 12900, 12900, 400)
        evaluaciones = [
            partidas_controladas(aptitud, SEMILLAS_ENTRENAMIENTO)
            for aptitud in aptitudes
        ]
        with patch(
            "enjambre_particulas.evaluar_solucion", side_effect=evaluaciones
        ):
            resultado = enjambre.ejecutar()
        self.assertEqual(
            resultado["evaluaciones_hasta_umbral"], {1000: 2, 12900: 4}
        )
        self.assertEqual(resultado["iteracion_descubrimiento"], 1)
        self.assertEqual(resultado["evaluacion_descubrimiento"], 4)
        self.assertEqual(resultado["evaluaciones_totales"], 6)
        self.assertEqual(resultado["primer_limite_en_todas_las_semillas"], {
            "iteracion": 1, "evaluaciones_acumuladas": 4,
        })

    def test_rechaza_coeficientes_y_estados_no_finitos(self):
        with self.assertRaises(ValueError):
            EnjambreParticulas(inercia=float("nan"))
        enjambre = EnjambreParticulas()
        with self.assertRaises(FloatingPointError):
            enjambre.evaluar_enjambre(np.full((30, 25), np.inf))
        with self.assertRaises(FloatingPointError):
            enjambre.actualizar_posiciones(
                np.ones((30, 25)), np.full((30, 25), np.inf)
            )
        with self.assertRaises(FloatingPointError):
            enjambre.actualizar_velocidades(
                np.zeros((30, 25)), np.full((30, 25), np.inf),
                np.zeros((30, 25)), np.zeros(25),
            )
