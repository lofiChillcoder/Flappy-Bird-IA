"""Verifica la interfaz visual con el controlador de video dummy de SDL."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pygame

from demostracion_visual import (
    RUTA_ENTRENAMIENTO,
    RUTA_RECURSOS,
    TAMANO_VENTANA,
    DemostracionVisual,
    cargar_imagen,
)
from entorno_flappy_bird import (
    ALTO_ENTORNO,
    ALTURA_HUECO,
    ANCHO_ENTORNO,
    ANCHO_TUBERIA,
    PASOS_POR_SEGUNDO,
)
from evaluar_agente import cargar_solucion, generar_vector_aleatorio
from funcion_aptitud import evaluar_solucion


class PruebasDemostracionVisual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        controlador_dummy = {"SDL_VIDEODRIVER": "dummy"}
        cls.enterClassContext(patch.dict(os.environ, controlador_dummy))
        pygame.display.init()
        cls.addClassCleanup(pygame.display.quit)
        pygame.font.init()
        cls.addClassCleanup(pygame.font.quit)
        pygame.display.set_mode(TAMANO_VENTANA)

    def test_carga_de_los_seis_recursos(self):
        recursos = {
            "imagenes/fondo.png": (288, 512),
            "imagenes/suelo.png": (336, 112),
            "sprites/tuberia.png": (52, 320),
            "sprites/pajaro_fotograma_1.png": (34, 24),
            "sprites/pajaro_fotograma_2.png": (34, 24),
            "sprites/pajaro_fotograma_3.png": (34, 24),
        }
        for nombre, tamano in recursos.items():
            with self.subTest(nombre=nombre):
                imagen = cargar_imagen(RUTA_RECURSOS / nombre)
                self.assertEqual(imagen.get_size(), tamano)
                if nombre.startswith("sprites/"):
                    alfa = pygame.surfarray.array_alpha(imagen)
                    self.assertTrue(np.any(alfa == 0))
                    self.assertTrue(np.any(alfa == 255))

    def test_tuberia_superior_invertida_y_hueco_visible(self):
        demostracion = DemostracionVisual("manual")
        demostracion.preparar_ventana()
        inferior = demostracion.tuberia_inferior
        superior = demostracion.tuberia_superior
        self.assertEqual(inferior.get_width(), ANCHO_TUBERIA)
        self.assertEqual(superior.get_size(), inferior.get_size())
        np.testing.assert_array_equal(
            pygame.surfarray.array3d(superior),
            pygame.surfarray.array3d(inferior)[:, ::-1],
        )
        np.testing.assert_array_equal(
            pygame.surfarray.array_alpha(superior),
            pygame.surfarray.array_alpha(inferior)[:, ::-1],
        )
        demostracion.dibujar_entorno()
        tuberia = demostracion.entorno.tuberias[0]
        horizontal = round(tuberia.posicion_horizontal) + ANCHO_TUBERIA // 2
        borde = round(tuberia.centro_hueco - ALTURA_HUECO / 2)
        fin = borde + ALTURA_HUECO
        escena = demostracion.area_juego
        fondo = demostracion.fondo
        np.testing.assert_array_equal(
            pygame.surfarray.array3d(escena)[horizontal, borde:fin],
            pygame.surfarray.array3d(fondo)[horizontal, borde:fin],
        )
        self.assertNotEqual(
            escena.get_at((horizontal, borde - 1)),
            fondo.get_at((horizontal, borde - 1)),
        )
        self.assertNotEqual(
            escena.get_at((horizontal, fin)), fondo.get_at((horizontal, fin))
        )
        self.assertEqual(escena.get_size(), (ANCHO_ENTORNO, ALTO_ENTORNO))
        # El suelo ocupa la franja izquierda aunque una baldosa desborde.
        limite_suelo = (ANCHO_ENTORNO, ALTO_ENTORNO + 5)
        color_panel = demostracion.ventana.get_at(limite_suelo)
        demostracion.dibujar_suelo()
        color_despues = demostracion.ventana.get_at(limite_suelo)
        self.assertEqual(color_despues, color_panel)

    def test_pajaro_escalado_proporcionalmente(self):
        demostracion = DemostracionVisual("manual")
        demostracion.cargar_recursos()
        self.assertEqual(len(demostracion.fotogramas_pajaro), 3)
        for fotograma in demostracion.fotogramas_pajaro:
            self.assertEqual(fotograma.get_size(), (24, round(24 * 24 / 34)))

    def test_acciones_y_lecturas_del_ultimo_paso_neuronal(self):
        for modo in ("aleatoria", "optimizada"):
            with self.subTest(modo=modo):
                demostracion = DemostracionVisual(modo)
                esperado = demostracion.entorno.obtener_estado()
                red = demostracion.redes[modo]
                with patch.object(
                    red, "propagar_hacia_adelante", side_effect=[0.5, 0.49]
                ) as propagar:
                    demostracion.actualizar_simulacion()
                    self.assertEqual(demostracion.ultima_accion, 1)
                    self.assertEqual(demostracion.ultima_salida, 0.5)
                    np.testing.assert_array_equal(
                        demostracion.ultimas_entradas, esperado
                    )
                    np.testing.assert_array_equal(
                        propagar.call_args.args[0], esperado
                    )
                    estado_paso_dos = demostracion.entorno.obtener_estado()
                    demostracion.actualizar_simulacion()
                    self.assertEqual(demostracion.ultima_accion, 0)
                    self.assertEqual(demostracion.ultima_salida, 0.49)
                    np.testing.assert_array_equal(
                        demostracion.ultimas_entradas, estado_paso_dos
                    )

    def test_aptitud_mostrada(self):
        demostracion = DemostracionVisual("manual")
        demostracion.entorno.fotogramas_sobrevividos = 250
        demostracion.entorno.tuberias_superadas = 3
        self.assertEqual(demostracion.calcular_aptitud(), 550)
        demostracion.preparar_ventana()
        with patch.object(demostracion, "dibujar_filas_panel") as dibujar:
            demostracion.dibujar_panel()
        self.assertIn(("Aptitud acumulada", 550), dibujar.call_args.args[0])

    def test_cambio_de_modo_y_reinicio_con_la_misma_semilla(self):
        demostracion = DemostracionVisual("aleatoria", semilla=519)
        inicial = demostracion.entorno.obtener_estado()
        demostracion.actualizar_simulacion()
        cambiar = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3)
        demostracion.procesar_evento(cambiar)
        self.assertEqual(demostracion.modo, "optimizada")
        self.assertEqual(demostracion.semilla, 519)
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
        self.assertIsNone(demostracion.ultima_salida)
        np.testing.assert_array_equal(
            demostracion.entorno.obtener_estado(), inicial
        )

        demostracion.actualizar_simulacion()
        reiniciar = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)
        demostracion.procesar_evento(reiniciar)
        self.assertEqual(demostracion.modo, "optimizada")
        np.testing.assert_array_equal(
            demostracion.entorno.obtener_estado(), inicial
        )
        self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)

    def test_pausa_sin_pasos_y_sin_recuperar_tiempo(self):
        demostracion = DemostracionVisual("optimizada")
        pausa = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p)
        with patch("demostracion_visual.perf_counter", return_value=100):
            demostracion.procesar_evento(pausa)
        with patch("demostracion_visual.perf_counter", return_value=150):
            demostracion.actualizar_por_tiempo()
            demostracion.actualizar_simulacion()
            self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
            demostracion.procesar_evento(pausa)
        with patch("demostracion_visual.perf_counter", return_value=151):
            demostracion.actualizar_por_tiempo()
        self.assertEqual(
            demostracion.entorno.pasos_ejecutados, PASOS_POR_SEGUNDO
        )

    def test_manual_usa_una_accion_por_pulsacion_sin_json(self):
        with TemporaryDirectory() as carpeta:
            demostracion = DemostracionVisual(
                "manual", ruta_entrenamiento=Path(carpeta)
            )
            demostracion.actualizar_simulacion()
            self.assertEqual(demostracion.entorno.pasos_ejecutados, 0)
            presion = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
            liberacion = pygame.event.Event(pygame.KEYUP, key=pygame.K_SPACE)
            demostracion.procesar_evento(presion)
            demostracion.procesar_evento(presion)
            demostracion.actualizar_simulacion()
            self.assertEqual(demostracion.ultima_accion, 1)
            demostracion.actualizar_simulacion()
            self.assertEqual(demostracion.ultima_accion, 0)
            demostracion.procesar_evento(liberacion)
            demostracion.procesar_evento(presion)
            demostracion.actualizar_simulacion()
            self.assertEqual(demostracion.ultima_accion, 1)
            with patch("sys.stderr"):
                cambiar = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3)
                self.assertTrue(demostracion.procesar_evento(cambiar))
            self.assertEqual(demostracion.modo, "manual")
            self.assertTrue(demostracion.error_carga)

    def test_equivalencia_de_ambas_rna_con_y_sin_interfaz(self):
        semilla = 2001
        solucion = cargar_solucion(RUTA_ENTRENAMIENTO)
        configuraciones = (
            (
                "aleatoria", generar_vector_aleatorio(),
                (37, 38, 0, 37, "colision"),
            ),
            (
                "optimizada", solucion["vector_parametros"],
                (5000, 5000, 79, 12900, "limite"),
            ),
        )
        for modo, vector, metricas_esperadas in configuraciones:
            with self.subTest(modo=modo):
                _, partidas = evaluar_solucion(vector, (semilla,))
                demostracion = DemostracionVisual(modo, semilla=semilla)
                while not demostracion.entorno.partida_terminada:
                    demostracion.actualizar_simulacion()
                entorno = demostracion.entorno
                metricas_visuales = (
                    entorno.fotogramas_sobrevividos,
                    entorno.pasos_ejecutados,
                    entorno.tuberias_superadas,
                    demostracion.calcular_aptitud(),
                    "limite" if entorno.vivo else "colision",
                )
                self.assertEqual(metricas_visuales, metricas_esperadas)
                claves = (
                    "fotogramas_sobrevividos", "pasos_ejecutados",
                    "tuberias_superadas", "aptitud", "motivo_terminacion",
                )
                metricas_sin_interfaz = tuple(
                    partidas[0][clave] for clave in claves
                )
                self.assertEqual(metricas_visuales, metricas_sin_interfaz)
                demostracion.actualizar_simulacion()
                self.assertEqual(
                    entorno.pasos_ejecutados, metricas_esperadas[1]
                )
