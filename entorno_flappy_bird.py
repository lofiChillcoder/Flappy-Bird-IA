"""Simula partidas de Flappy Bird con pasos de duración fija."""

from dataclasses import dataclass

import numpy as np

ANCHO_ENTORNO = 480
ALTO_ENTORNO = 480
PASOS_POR_SEGUNDO = 60
POSICION_HORIZONTAL_PAJARO = 90
SEMITAMANO_CAJA_PAJARO = 12
GRAVEDAD = 0.45
VELOCIDAD_ALETEO = -6.5
VELOCIDAD_MAXIMA_CAIDA = 8.5
VELOCIDAD_TUBERIAS = 3.5
ANCHO_TUBERIA = 60
ALTURA_HUECO = 180
SEPARACION_TUBERIAS = 220
POSICION_PRIMERA_TUBERIA = 300
MARGEN_CENTRO_HUECO = 140
MAXIMO_PASOS = 5000


@dataclass
class Tuberia:
    """Representa un par de obstáculos con un hueco entre ellos."""

    posicion_horizontal: float
    centro_hueco: float
    superada: bool = False


class EntornoFlappyBird:
    """Mantiene el estado y aplica las reglas de una partida."""

    def __init__(self):
        self.reiniciar(0)

    def reiniciar(self, semilla):
        """Inicia una partida reproducible y devuelve su estado inicial."""
        self.generador_aleatorio = np.random.default_rng(semilla)
        self.altura_pajaro = ALTO_ENTORNO / 2
        self.velocidad_vertical = 0.0
        self.pasos_ejecutados = 0
        self.fotogramas_sobrevividos = 0
        self.tuberias_superadas = 0
        self.vivo = True
        self.partida_terminada = False
        self.tuberias = [self._crear_tuberia(POSICION_PRIMERA_TUBERIA)]
        return self.obtener_estado()

    def _crear_tuberia(self, posicion_horizontal):
        centro_hueco = self.generador_aleatorio.uniform(
            MARGEN_CENTRO_HUECO, ALTO_ENTORNO - MARGEN_CENTRO_HUECO
        )
        return Tuberia(posicion_horizontal, float(centro_hueco))

    def obtener_estado(self):
        """Devuelve las cuatro entradas normalizadas de la red neuronal."""
        tuberia_objetivo = next(
            tuberia for tuberia in self.tuberias if not tuberia.superada
        )
        distancia_horizontal = (
            tuberia_objetivo.posicion_horizontal - POSICION_HORIZONTAL_PAJARO
        )
        diferencia_altura = self.altura_pajaro - tuberia_objetivo.centro_hueco
        return np.array([
            self.altura_pajaro / ALTO_ENTORNO,
            self.velocidad_vertical / VELOCIDAD_MAXIMA_CAIDA,
            distancia_horizontal / ANCHO_ENTORNO,
            diferencia_altura / ALTO_ENTORNO,
        ], dtype=float)

    def _hay_colision(self):
        borde_superior = self.altura_pajaro - SEMITAMANO_CAJA_PAJARO
        borde_inferior = self.altura_pajaro + SEMITAMANO_CAJA_PAJARO
        borde_izquierdo = POSICION_HORIZONTAL_PAJARO - SEMITAMANO_CAJA_PAJARO
        borde_derecho = POSICION_HORIZONTAL_PAJARO + SEMITAMANO_CAJA_PAJARO
        if borde_superior <= 0 or borde_inferior >= ALTO_ENTORNO:
            return True

        for tuberia in self.tuberias:
            borde_trasero = tuberia.posicion_horizontal + ANCHO_TUBERIA
            coincide_horizontalmente = (
                borde_derecho >= tuberia.posicion_horizontal
                and borde_izquierdo <= borde_trasero
            )
            techo_hueco = tuberia.centro_hueco - ALTURA_HUECO / 2
            suelo_hueco = tuberia.centro_hueco + ALTURA_HUECO / 2
            toca_obstaculo = (
                borde_superior <= techo_hueco or borde_inferior >= suelo_hueco
            )
            if coincide_horizontalmente and toca_obstaculo:
                return True
        return False

    def _mover_tuberias(self):
        for tuberia in self.tuberias:
            tuberia.posicion_horizontal -= VELOCIDAD_TUBERIAS

        # La siguiente tubería aparece antes de que el pájaro supere la actual.
        posicion_ultima = self.tuberias[-1].posicion_horizontal
        if posicion_ultima <= POSICION_PRIMERA_TUBERIA - SEPARACION_TUBERIAS:
            nueva_posicion = posicion_ultima + SEPARACION_TUBERIAS
            self.tuberias.append(self._crear_tuberia(nueva_posicion))

    def _contar_tuberias_superadas(self):
        borde_izquierdo = POSICION_HORIZONTAL_PAJARO - SEMITAMANO_CAJA_PAJARO
        for tuberia in self.tuberias:
            borde_trasero = tuberia.posicion_horizontal + ANCHO_TUBERIA
            if not tuberia.superada and borde_trasero < borde_izquierdo:
                tuberia.superada = True
                self.tuberias_superadas += 1

    def ejecutar_paso(self, accion):
        """Aplica la acción y devuelve si la partida terminó en este paso."""
        if self.partida_terminada:
            raise RuntimeError("La partida terminó. Debes reiniciarla.")
        if accion not in (0, 1):
            raise ValueError("Usa 0 para no aletear o 1 para aletear.")

        # El aleteo fija la velocidad antes de aplicar la gravedad.
        if accion == 1:
            self.velocidad_vertical = VELOCIDAD_ALETEO
        self.velocidad_vertical = min(
            self.velocidad_vertical + GRAVEDAD, VELOCIDAD_MAXIMA_CAIDA
        )
        self.altura_pajaro += self.velocidad_vertical
        self.pasos_ejecutados += 1

        self._mover_tuberias()
        self.vivo = not self._hay_colision()
        if self.vivo:
            self.fotogramas_sobrevividos += 1
            self._contar_tuberias_superadas()

        self.tuberias = [
            tuberia for tuberia in self.tuberias
            if tuberia.posicion_horizontal + ANCHO_TUBERIA >= 0
        ]
        self.partida_terminada = (
            not self.vivo or self.pasos_ejecutados >= MAXIMO_PASOS
        )
        return self.partida_terminada
