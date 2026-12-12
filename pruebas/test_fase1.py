"""Verifica el entorno, la red neuronal y la evaluación de la fase 1."""

import unittest

import numpy as np

from entorno_flappy_bird import (
    ALTO_ENTORNO,
    ANCHO_ENTORNO,
    ANCHO_TUBERIA,
    MAXIMO_PASOS,
    POSICION_HORIZONTAL_PAJARO,
    SEMITAMANO_CAJA_PAJARO,
    VELOCIDAD_TUBERIAS,
    EntornoFlappyBird,
    Tuberia,
)
from funcion_aptitud import (
    SEMILLAS_ENTRENAMIENTO,
    SEMILLAS_PRUEBA,
    evaluar_solucion,
)
from red_neuronal import PerceptronMulticapa


def accion_de_diagnostico(estado):
    """Aplica una regla manual para verificar que el entorno es jugable."""
    diferencia_altura = estado[3]
    velocidad_vertical = estado[1]
    return int(diferencia_altura + 0.08 * velocidad_vertical >= 0.01)


class PruebasFaseUno(unittest.TestCase):
    def test_misma_semilla(self):
        primer_entorno = EntornoFlappyBird()
        segundo_entorno = EntornoFlappyBird()
        np.testing.assert_array_equal(
            primer_entorno.reiniciar(101), segundo_entorno.reiniciar(101)
        )
        for _ in range(500):
            accion = accion_de_diagnostico(primer_entorno.obtener_estado())
            self.assertEqual(
                primer_entorno.ejecutar_paso(accion),
                segundo_entorno.ejecutar_paso(accion),
            )
            self.assertEqual(primer_entorno.tuberias, segundo_entorno.tuberias)
            np.testing.assert_array_equal(
                primer_entorno.obtener_estado(),
                segundo_entorno.obtener_estado(),
            )
            if primer_entorno.partida_terminada:
                break

        self.assertEqual(
            primer_entorno.fotogramas_sobrevividos,
            segundo_entorno.fotogramas_sobrevividos,
        )
        self.assertEqual(
            primer_entorno.pasos_ejecutados, segundo_entorno.pasos_ejecutados
        )
        self.assertEqual(
            primer_entorno.tuberias_superadas,
            segundo_entorno.tuberias_superadas,
        )
        self.assertGreaterEqual(primer_entorno.tuberias_superadas, 3)

    def test_semillas_distintas(self):
        entorno = EntornoFlappyBird()
        entorno.reiniciar(101)
        primer_centro = entorno.tuberias[0].centro_hueco
        entorno.reiniciar(202)
        self.assertNotEqual(primer_centro, entorno.tuberias[0].centro_hueco)
        semillas_entrenamiento = set(SEMILLAS_ENTRENAMIENTO)
        self.assertTrue(semillas_entrenamiento.isdisjoint(SEMILLAS_PRUEBA))

    def test_parametros_y_propagacion(self):
        vector_parametros = np.arange(25, dtype=float)
        red = PerceptronMulticapa(vector_parametros)
        np.testing.assert_array_equal(
            red.pesos_capa_oculta, vector_parametros[:16].reshape(4, 4)
        )
        np.testing.assert_array_equal(
            red.sesgos_capa_oculta, vector_parametros[16:20]
        )
        np.testing.assert_array_equal(
            red.pesos_capa_salida, vector_parametros[20:24]
        )
        self.assertEqual(red.sesgo_capa_salida, vector_parametros[24])
        vector_parametros[0] = -99
        self.assertEqual(red.pesos_capa_oculta[0, 0], 0)

        red.asignar_parametros(np.zeros(25))
        self.assertEqual(red.propagar_hacia_adelante(np.zeros(4)), 0.5)
        vector_parametros = np.zeros(25)
        vector_parametros[0] = 1
        vector_parametros[20] = 1
        red.asignar_parametros(vector_parametros)
        salida_esperada = 1 / (1 + np.exp(-np.tanh(1)))
        self.assertAlmostEqual(
            red.propagar_hacia_adelante([1, 0, 0, 0]), salida_esperada
        )
        with self.assertRaises(ValueError):
            red.asignar_parametros(np.zeros(24))
        with self.assertRaises(ValueError):
            red.asignar_parametros(np.full(25, np.nan))
        with self.assertRaises(ValueError):
            red.propagar_hacia_adelante(np.zeros(3))

    def test_colision_con_techo_y_suelo(self):
        entorno = EntornoFlappyBird()
        entorno.altura_pajaro = ALTO_ENTORNO - SEMITAMANO_CAJA_PAJARO
        self.assertTrue(entorno.ejecutar_paso(0))
        self.assertFalse(entorno.vivo)
        self.assertEqual(entorno.pasos_ejecutados, 1)
        self.assertEqual(entorno.fotogramas_sobrevividos, 0)

        entorno.reiniciar(101)
        entorno.altura_pajaro = SEMITAMANO_CAJA_PAJARO
        self.assertTrue(entorno.ejecutar_paso(1))
        self.assertFalse(entorno.vivo)

    def test_colision_con_tuberia_y_puntuacion(self):
        entorno = EntornoFlappyBird()
        entorno.tuberias = [Tuberia(POSICION_HORIZONTAL_PAJARO, 300)]
        entorno.altura_pajaro = 100
        self.assertTrue(entorno.ejecutar_paso(0))
        self.assertEqual(entorno.tuberias_superadas, 0)

        entorno.reiniciar(101)
        # Tras un paso, el borde trasero apenas toca la caja del pájaro.
        posicion_tuberia = (
            POSICION_HORIZONTAL_PAJARO - SEMITAMANO_CAJA_PAJARO
            - ANCHO_TUBERIA + VELOCIDAD_TUBERIAS
        )
        entorno.tuberias = [Tuberia(posicion_tuberia, 240), Tuberia(300, 240)]
        entorno.altura_pajaro = 240
        self.assertFalse(entorno.ejecutar_paso(0))
        self.assertEqual(entorno.tuberias_superadas, 0)
        self.assertEqual(
            entorno.obtener_estado()[2],
            (-SEMITAMANO_CAJA_PAJARO - ANCHO_TUBERIA) / ANCHO_ENTORNO,
        )
        self.assertFalse(entorno.ejecutar_paso(0))
        self.assertEqual(entorno.tuberias_superadas, 1)
        self.assertGreater(entorno.obtener_estado()[2], 0)
        entorno.ejecutar_paso(0)
        self.assertEqual(entorno.tuberias_superadas, 1)

        # Un paso fatal coincide con el rebase de una tubería pendiente.
        entorno.reiniciar(101)
        posicion_antes_del_rebase = posicion_tuberia - VELOCIDAD_TUBERIAS
        entorno.tuberias = [Tuberia(posicion_antes_del_rebase, 240)]
        entorno.altura_pajaro = SEMITAMANO_CAJA_PAJARO
        self.assertTrue(entorno.ejecutar_paso(1))
        self.assertEqual(entorno.tuberias_superadas, 0)

    def test_limite_de_pasos(self):
        entorno = EntornoFlappyBird()
        entorno.pasos_ejecutados = MAXIMO_PASOS - 1
        entorno.fotogramas_sobrevividos = MAXIMO_PASOS - 1
        self.assertTrue(entorno.ejecutar_paso(0))
        self.assertTrue(entorno.vivo)
        self.assertEqual(entorno.fotogramas_sobrevividos, MAXIMO_PASOS)
        self.assertEqual(entorno.pasos_ejecutados, MAXIMO_PASOS)
        with self.assertRaises(RuntimeError):
            entorno.ejecutar_paso(0)
        self.assertEqual(entorno.pasos_ejecutados, MAXIMO_PASOS)

    def test_jugabilidad_con_controlador_de_diagnostico(self):
        for semilla in SEMILLAS_ENTRENAMIENTO:
            with self.subTest(semilla=semilla):
                entorno = EntornoFlappyBird()
                entorno.reiniciar(semilla)
                while not entorno.partida_terminada:
                    accion = accion_de_diagnostico(entorno.obtener_estado())
                    entorno.ejecutar_paso(accion)
                self.assertTrue(entorno.vivo)
                self.assertEqual(entorno.pasos_ejecutados, MAXIMO_PASOS)
                self.assertEqual(entorno.fotogramas_sobrevividos, MAXIMO_PASOS)
                self.assertGreater(entorno.tuberias_superadas, 0)

    def test_reinicio_y_accion_invalida(self):
        entorno = EntornoFlappyBird()
        estado_inicial = entorno.reiniciar(101)
        primer_centro = entorno.tuberias[0].centro_hueco
        entorno.ejecutar_paso(0)
        with self.assertRaises(ValueError):
            entorno.ejecutar_paso(2)
        self.assertEqual(entorno.pasos_ejecutados, 1)

        np.testing.assert_array_equal(entorno.reiniciar(101), estado_inicial)
        self.assertEqual(entorno.tuberias[0].centro_hueco, primer_centro)
        self.assertEqual(entorno.pasos_ejecutados, 0)
        self.assertEqual(entorno.fotogramas_sobrevividos, 0)
        self.assertEqual(entorno.tuberias_superadas, 0)
        self.assertTrue(entorno.vivo)
        self.assertFalse(entorno.partida_terminada)

    def test_red_aleatoria_y_aptitud_reproducible(self):
        generador_aleatorio = np.random.default_rng(42)
        vector_parametros = generador_aleatorio.uniform(
            -1, 1, PerceptronMulticapa.NUMERO_PARAMETROS
        )
        promedio, partidas = evaluar_solucion(
            vector_parametros, SEMILLAS_ENTRENAMIENTO
        )
        self.assertEqual(len(partidas), 3)
        self.assertEqual(
            (promedio, partidas),
            evaluar_solucion(vector_parametros, SEMILLAS_ENTRENAMIENTO),
        )
        for semilla, partida in zip(SEMILLAS_ENTRENAMIENTO, partidas):
            with self.subTest(semilla=semilla):
                self.assertEqual(partida["semilla"], semilla)
                fotogramas = partida["fotogramas_sobrevividos"]
                pasos = partida["pasos_ejecutados"]
                motivo = partida["motivo_terminacion"]
                self.assertTrue(0 <= fotogramas <= MAXIMO_PASOS)
                self.assertTrue(1 <= pasos <= MAXIMO_PASOS)
                self.assertIn(motivo, ("colision", "limite"))
                if motivo == "colision":
                    self.assertEqual(fotogramas, pasos - 1)
                else:
                    self.assertEqual(fotogramas, MAXIMO_PASOS)
                self.assertEqual(
                    partida["segundos_supervivencia"], fotogramas / 60
                )
                tuberias_superadas = partida["tuberias_superadas"]
                self.assertEqual(
                    partida["aptitud"], fotogramas + 100 * tuberias_superadas
                )
        self.assertAlmostEqual(
            promedio, sum(partida["aptitud"] for partida in partidas) / 3
        )
        with self.assertRaises(ValueError):
            evaluar_solucion(vector_parametros, ())
