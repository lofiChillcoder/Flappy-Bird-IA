"""Presenta en Pygame las partidas del simulador de Flappy Bird."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import pygame

from entorno_flappy_bird import (
    ALTO_ENTORNO,
    ALTURA_HUECO,
    ANCHO_ENTORNO,
    ANCHO_TUBERIA,
    PASOS_POR_SEGUNDO,
    POSICION_HORIZONTAL_PAJARO,
    SEMITAMANO_CAJA_PAJARO,
    VELOCIDAD_TUBERIAS,
    EntornoFlappyBird,
)
from evaluar_agente import (
    ARQUITECTURA,
    cargar_solucion,
    generar_vector_aleatorio,
)
from funcion_aptitud import RECOMPENSA_POR_TUBERIA, SEMILLAS_ENTRENAMIENTO
from red_neuronal import PerceptronMulticapa

RAIZ_PROYECTO = Path(__file__).resolve().parent
RUTA_RECURSOS = RAIZ_PROYECTO / "recursos"
CARPETA_ENTRENAMIENTOS = RAIZ_PROYECTO / "resultados" / "entrenamiento"
RUTA_ENTRENAMIENTO = (
    CARPETA_ENTRENAMIENTOS / "semilla_42_generaciones_30_ewwwvbhx"
)
RUTA_EVOLUCION = CARPETA_ENTRENAMIENTOS / "semilla_42_generaciones_30_dcpbfdsv"
RUTA_PSO = (
    RAIZ_PROYECTO / "resultados" / "comparacion" / "ga_pso_9f39ea002cc3"
    / "PSO" / "semilla_42"
)
SEMILLA_PREDETERMINADA = 2001
SEMILLA_EVOLUCION = SEMILLAS_ENTRENAMIENTO[0]
SEGUNDOS_ENTRE_GENERACIONES = 0.7
ANCHO_PANEL = 320
ALTO_SUELO = 64
ALTO_CONTROLES = 56
ALTO_PANEL = ALTO_ENTORNO + ALTO_SUELO
TAMANO_VENTANA = (ANCHO_ENTORNO + ANCHO_PANEL, ALTO_PANEL + ALTO_CONTROLES)
PASOS_POR_FOTOGRAMA_PAJARO = 6

MODOS = {
    "manual": "Manual",
    "aleatoria": "RNA aleatoria",
    "optimizada": "RNA optimizada GA",
    "evolucion": "Evolución GA",
    "optimizada_pso": "RNA optimizada PSO",
    "evolucion_pso": "Evolución PSO",
}
MODOS_EVOLUTIVOS = {"evolucion": "generacion", "evolucion_pso": "iteracion"}
MODOS_PSO = ("optimizada_pso", "evolucion_pso")
TECLAS_MODOS = {
    pygame.K_1: "manual",
    pygame.K_2: "aleatoria",
    pygame.K_3: "optimizada",
    pygame.K_4: "evolucion",
    pygame.K_5: "optimizada_pso",
    pygame.K_6: "evolucion_pso",
}

COLOR_PANEL = (22, 32, 42)
COLOR_CONTROLES = (15, 23, 31)
COLOR_LINEA = (53, 72, 85)
COLOR_TEXTO = (242, 248, 249)
COLOR_SECUNDARIO = (204, 218, 225)
COLOR_ACTIVO = (121, 228, 207)
COLOR_PAUSA = (255, 220, 145)
COLOR_COLISION = (255, 167, 162)
COLOR_LIMITE = (183, 238, 159)


def cargar_imagen(ruta):
    """Carga un PNG de los recursos con su canal de transparencia."""
    try:
        return pygame.image.load(ruta).convert_alpha()
    except (OSError, pygame.error) as error:
        mensaje = f"No se pudo cargar la imagen {ruta.name}: {error}"
        raise ValueError(mensaje) from error


def escalar_por_ancho(imagen, ancho):
    """Escala con vecino más cercano y conserva la proporción del sprite."""
    alto = max(1, round(imagen.get_height() * ancho / imagen.get_width()))
    return pygame.transform.scale(imagen, (ancho, alto))


def preparar_pajaro(imagen):
    """Ajusta un fotograma a la caja del pájaro sin deformarlo."""
    lado_caja = 2 * SEMITAMANO_CAJA_PAJARO
    ancho, alto = imagen.get_size()
    escala = lado_caja / max(ancho, alto)
    tamano = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    return pygame.transform.scale(imagen, tamano)


def cargar_registros_evolucion(ruta_entrenamiento, tipo_ronda="generacion"):
    """Lee rondas consecutivas y valida sus vectores y métricas."""
    ruta = ruta_entrenamiento / f"mejores_individuos_por_{tipo_ronda}.json"
    etiqueta = "iteración" if tipo_ronda == "iteracion" else "generación"
    try:
        registros = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        mensaje = f"No se pudo cargar el historial evolutivo: {error}"
        raise ValueError(mensaje) from error
    if not isinstance(registros, list) or not registros:
        raise ValueError(f"El historial debe incluir la {etiqueta} 0.")

    evaluaciones_previas = 0
    for indice, registro in enumerate(registros):
        try:
            if (
                not isinstance(registro, dict)
                or type(registro.get(tipo_ronda)) is not int
                or registro[tipo_ronda] != indice
            ):
                raise ValueError("Se esperan rondas consecutivas desde cero.")
            vector = registro["vector_parametros"]
            if not isinstance(vector, list) or any(
                type(parametro) not in (int, float) for parametro in vector
            ):
                raise ValueError("El vector debe contener números reales.")
            PerceptronMulticapa(vector)
            for metrica in (
                "mejor_aptitud", "aptitud_promedio", "mejor_aptitud_historica"
            ):
                valor = registro[metrica]
                if type(valor) not in (int, float) or not math.isfinite(valor):
                    raise ValueError(f"Valor inválido para {metrica}.")
            evaluaciones = registro["evaluaciones_acumuladas"]
            if (
                type(evaluaciones) is not int
                or evaluaciones <= evaluaciones_previas
            ):
                raise ValueError("Las evaluaciones acumuladas deben aumentar.")
            evaluaciones_previas = evaluaciones
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            mensaje = f"Registro de {etiqueta} {indice}: {error}"
            raise ValueError(mensaje) from error
    return registros


class DemostracionVisual:
    """Coordina el teclado, las actualizaciones y el dibujo de la partida."""

    def __init__(
        self, modo="optimizada", semilla=None, ruta_entrenamiento=None,
        generacion_inicial=0, velocidad=1.0, *, ruta_pso=None,
        iteracion_inicial=0,
    ):
        if not math.isfinite(velocidad) or velocidad <= 0:
            raise ValueError("La velocidad debe ser finita y positiva.")
        self.entorno = EntornoFlappyBird()
        self.semilla_solicitada = semilla
        self.ruta_entrenamiento = ruta_entrenamiento
        self.ruta_pso = ruta_pso or RUTA_PSO
        self.generacion_inicial = generacion_inicial
        self.iteracion_inicial = iteracion_inicial
        self.velocidad = velocidad
        self.registros_evolucion = []
        self.historiales_evolutivos = {}
        self.reproduccion_automatica = False
        self.redes = {"manual": None}
        self.espacio_presionado = False
        self.mostrar_cajas = False
        self.seleccionar_modo(modo)

    def cargar_recursos(self):
        """Carga los seis PNG y prepara tamaños y orientación una sola vez."""
        imagenes = RUTA_RECURSOS / "imagenes"
        sprites = RUTA_RECURSOS / "sprites"
        fondo = cargar_imagen(imagenes / "fondo.png")
        tamano_tablero = (ANCHO_ENTORNO, ALTO_ENTORNO)
        self.fondo = pygame.transform.scale(fondo, tamano_tablero)
        suelo = cargar_imagen(imagenes / "suelo.png")
        ancho_suelo = max(1, round(
            suelo.get_width() * ALTO_SUELO / suelo.get_height()
        ))
        self.suelo = pygame.transform.scale(suelo, (ancho_suelo, ALTO_SUELO))
        tuberia = cargar_imagen(sprites / "tuberia.png")
        self.tuberia_inferior = escalar_por_ancho(tuberia, ANCHO_TUBERIA)
        self.tuberia_superior = pygame.transform.flip(
            self.tuberia_inferior, False, True
        )
        self.fotogramas_pajaro = []
        for numero in range(1, 4):
            ruta_fotograma = sprites / f"pajaro_fotograma_{numero}.png"
            fotograma = cargar_imagen(ruta_fotograma)
            self.fotogramas_pajaro.append(preparar_pajaro(fotograma))

    def seleccionar_modo(self, modo):
        """Carga la red al necesitarla y reinicia con la semilla vigente."""
        if modo not in MODOS:
            raise ValueError(f"Modo desconocido: {modo}.")
        evolutivo = modo in MODOS_EVOLUTIVOS
        if evolutivo:
            registros, inicio = self.preparar_reproduccion(modo)
        elif modo not in self.redes:
            if modo == "aleatoria":
                vector = generar_vector_aleatorio()
            else:
                vector = self.cargar_solucion_optimizada(modo)
            self.redes[modo] = PerceptronMulticapa(vector)
        self.modo = modo
        self.reproduccion_automatica = False
        self.semilla = self.semilla_solicitada
        if self.semilla is None:
            if evolutivo:
                self.semilla = SEMILLA_EVOLUCION
            else:
                self.semilla = SEMILLA_PREDETERMINADA
        if evolutivo:
            self.registros_evolucion = registros
            self.seleccionar_generacion(inicio)
        else:
            self.reiniciar_partida()

    def cargar_solucion_optimizada(self, modo):
        """Valida la procedencia y devuelve los parámetros de la RNA."""
        if modo in MODOS_PSO:
            ruta = self.ruta_pso
            metaheuristica = "PSO"
        else:
            ruta = self.ruta_entrenamiento or RUTA_ENTRENAMIENTO
            metaheuristica = "GA"
        try:
            solucion = cargar_solucion(
                ruta, metaheuristica_esperada=metaheuristica
            )
        except (OSError, ValueError, TypeError, OverflowError) as error:
            mensaje = f"No se pudo cargar la RNA de {metaheuristica}: {error}"
            raise ValueError(mensaje) from error
        return solucion["vector_parametros"]

    def preparar_reproduccion(self, modo):
        """Carga el historial de GA o PSO una vez y valida la ronda inicial."""
        if modo == "evolucion_pso":
            ruta, inicio = self.ruta_pso, self.iteracion_inicial
            etiqueta = "Iteración"
        else:
            ruta = self.ruta_entrenamiento or RUTA_EVOLUCION
            inicio, etiqueta = self.generacion_inicial, "Generación"
        if modo not in self.historiales_evolutivos:
            if modo == "evolucion_pso" and "optimizada_pso" not in self.redes:
                vector = self.cargar_solucion_optimizada(modo)
                self.redes["optimizada_pso"] = PerceptronMulticapa(vector)
            self.historiales_evolutivos[modo] = cargar_registros_evolucion(
                ruta, MODOS_EVOLUTIVOS[modo]
            )
        registros = self.historiales_evolutivos[modo]
        ultima = len(registros) - 1
        if not 0 <= inicio <= ultima:
            raise ValueError(f"{etiqueta} inicial fuera de 0 a {ultima}.")
        return registros, inicio

    def seleccionar_generacion(self, generacion):
        """Carga los pesos de la ronda y reinicia con la misma semilla."""
        self.generacion_actual = generacion
        vector = self.registros_evolucion[generacion]["vector_parametros"]
        if self.modo in self.redes:
            self.redes[self.modo].asignar_parametros(vector)
        else:
            self.redes[self.modo] = PerceptronMulticapa(vector)
        self.reiniciar_partida()

    def procesar_tecla_evolucion(self, tecla):
        """Navega por las generaciones o alterna la reproducción."""
        ultima = len(self.registros_evolucion) - 1
        generacion = self.generacion_actual
        if tecla == pygame.K_LEFT:
            generacion = max(0, generacion - 1)
        elif tecla == pygame.K_RIGHT:
            generacion = min(ultima, generacion + 1)
        elif tecla == pygame.K_HOME:
            generacion = 0
        elif tecla == pygame.K_END:
            generacion = ultima
        elif tecla == pygame.K_a:
            self.reproduccion_automatica = not self.reproduccion_automatica
            self.segundos_resultado = 0
            self.reiniciar_reloj()
        if generacion != self.generacion_actual:
            self.seleccionar_generacion(generacion)

    def reiniciar_partida(self):
        """Restaura el entorno y limpia los datos del último paso."""
        self.entorno.reiniciar(self.semilla)
        self.en_pausa = False
        self.esperando_inicio = self.modo == "manual"
        self.aleteos_pendientes = 0
        self.ultimas_entradas = None
        self.ultima_salida = None
        self.ultima_accion = None
        self.error_carga = ""
        self.segundos_resultado = 0
        self.reiniciar_reloj()

    def reiniciar_reloj(self):
        """Descarta el tiempo pendiente al cambiar de estado de la interfaz."""
        self.instante_anterior = perf_counter()
        self.pasos_acumulados = 0

    def procesar_evento(self, evento):
        """Procesa un evento y devuelve si la ventana debe seguir abierta."""
        if evento.type == pygame.QUIT:
            return False
        if evento.type == pygame.WINDOWFOCUSLOST:
            self.espacio_presionado = False
        if evento.type == pygame.KEYUP and evento.key == pygame.K_SPACE:
            self.espacio_presionado = False
        if evento.type != pygame.KEYDOWN:
            return True

        tecla = evento.key
        if tecla == pygame.K_ESCAPE:
            return False
        if tecla in TECLAS_MODOS:
            modo = TECLAS_MODOS[tecla]
            try:
                self.seleccionar_modo(modo)
            except ValueError as error:
                self.error_carga = (
                    "Historial evolutivo no disponible"
                    if modo in MODOS_EVOLUTIVOS
                    else "RNA optimizada no disponible"
                )
                print(error, file=sys.stderr)
        elif tecla == pygame.K_r:
            self.reiniciar_partida()
        elif tecla == pygame.K_p and (
            not self.entorno.partida_terminada or self.reproduccion_automatica
        ):
            self.en_pausa = not self.en_pausa
            self.aleteos_pendientes = 0
            self.reiniciar_reloj()
        elif tecla == pygame.K_F1:
            self.mostrar_cajas = not self.mostrar_cajas
        elif tecla == pygame.K_SPACE:
            self.registrar_pulsacion_espacio()
        elif self.modo in MODOS_EVOLUTIVOS:
            self.procesar_tecla_evolucion(tecla)
        return True

    def registrar_pulsacion_espacio(self):
        """Registra un aleteo por cada transición de tecla suelta a pulsada."""
        if self.espacio_presionado:
            return
        self.espacio_presionado = True
        if (
            self.modo != "manual" or self.en_pausa
            or self.entorno.partida_terminada
        ):
            return
        self.aleteos_pendientes += 1
        if self.esperando_inicio:
            self.esperando_inicio = False
            self.reiniciar_reloj()

    def determinar_accion(self):
        """Consume una pulsación manual o consulta la RNA seleccionada."""
        if self.modo == "manual":
            if self.aleteos_pendientes:
                self.aleteos_pendientes -= 1
                return 1
            return 0

        self.ultimas_entradas = self.entorno.obtener_estado()
        red = self.redes[self.modo]
        self.ultima_salida = red.propagar_hacia_adelante(self.ultimas_entradas)
        return int(self.ultima_salida >= 0.5)

    def simulacion_activa(self):
        """Indica si la interfaz puede ejecutar un paso lógico."""
        return not (
            self.en_pausa or self.esperando_inicio
            or self.entorno.partida_terminada
        )

    def actualizar_simulacion(self):
        """Entrega una acción al simulador y ejecuta exactamente un paso."""
        if self.simulacion_activa():
            self.ultima_accion = self.determinar_accion()
            self.entorno.ejecutar_paso(self.ultima_accion)

    def actualizar_por_tiempo(self):
        """Consume intervalos fijos de simulación independientes del dibujo."""
        instante = perf_counter()
        transcurrido = instante - self.instante_anterior
        self.instante_anterior = instante
        if self.entorno.partida_terminada:
            self.pasos_acumulados = 0
            if not self.en_pausa:
                self.avanzar_reproduccion(transcurrido)
            return
        if not self.simulacion_activa():
            self.pasos_acumulados = 0
            return
        velocidad = self.velocidad if self.modo in MODOS_EVOLUTIVOS else 1
        self.pasos_acumulados += transcurrido * PASOS_POR_SEGUNDO * velocidad
        while self.pasos_acumulados >= 1 and self.simulacion_activa():
            self.pasos_acumulados -= 1
            self.actualizar_simulacion()

    def avanzar_reproduccion(self, transcurrido):
        """Deja el resultado visible antes de pasar al siguiente individuo."""
        if not self.reproduccion_automatica:
            return
        siguiente = self.generacion_actual + 1
        if siguiente == len(self.registros_evolucion):
            self.reproduccion_automatica = False
            return
        self.segundos_resultado += transcurrido
        if self.segundos_resultado >= SEGUNDOS_ENTRE_GENERACIONES:
            self.seleccionar_generacion(siguiente)

    def calcular_aptitud(self):
        """Aplica la misma recompensa por tubería que la evaluación."""
        return (
            self.entorno.fotogramas_sobrevividos
            + RECOMPENSA_POR_TUBERIA * self.entorno.tuberias_superadas
        )

    def estado_partida(self):
        """Devuelve el texto y color de la condición actual del juego."""
        if self.entorno.partida_terminada:
            if self.entorno.vivo:
                return "Límite alcanzado", COLOR_LIMITE
            return "Colisión", COLOR_COLISION
        if self.en_pausa:
            return "En pausa", COLOR_PAUSA
        if self.esperando_inicio:
            return "Lista para iniciar", COLOR_SECUNDARIO
        return "En curso", COLOR_ACTIVO

    def dibujar_tuberias(self):
        """Ancla la boca de cada sprite al borde físico del hueco."""
        for tuberia in self.entorno.tuberias:
            horizontal = round(tuberia.posicion_horizontal)
            borde_superior = round(tuberia.centro_hueco - ALTURA_HUECO / 2)
            borde_inferior = borde_superior + ALTURA_HUECO
            alto_sprite = self.tuberia_superior.get_height()
            inicio_superior = borde_superior - alto_sprite
            self.area_juego.blit(
                self.tuberia_superior, (horizontal, inicio_superior)
            )
            self.area_juego.blit(
                self.tuberia_inferior, (horizontal, borde_inferior)
            )
            if self.mostrar_cajas:
                color = (255, 224, 102)
                pygame.draw.rect(self.area_juego, color, (
                    horizontal, 0, ANCHO_TUBERIA, borde_superior,
                ), 1)
                pygame.draw.rect(self.area_juego, color, (
                    horizontal, borde_inferior, ANCHO_TUBERIA,
                    ALTO_ENTORNO - borde_inferior,
                ), 1)

    def dibujar_pajaro(self):
        """Anima y centra el sprite en la posición que da el simulador."""
        fotograma = self.entorno.pasos_ejecutados // PASOS_POR_FOTOGRAMA_PAJARO
        indice = fotograma % len(self.fotogramas_pajaro)
        imagen = self.fotogramas_pajaro[indice]
        altura = round(self.entorno.altura_pajaro)
        centro = (POSICION_HORIZONTAL_PAJARO, altura)
        self.area_juego.blit(imagen, imagen.get_rect(center=centro))
        if self.mostrar_cajas:
            lado = 2 * SEMITAMANO_CAJA_PAJARO
            caja = pygame.Rect(0, 0, lado, lado)
            caja.center = centro
            pygame.draw.rect(self.area_juego, (255, 102, 137), caja, 1)

    def dibujar_suelo(self):
        """Repite el suelo decorativo por debajo del tablero."""
        ancho = self.suelo.get_width()
        pasos = self.entorno.pasos_ejecutados
        desplazamiento = round(pasos * VELOCIDAD_TUBERIAS)
        inicio = -(desplazamiento % ancho)
        recorte_previo = self.ventana.get_clip()
        self.ventana.set_clip((0, ALTO_ENTORNO, ANCHO_ENTORNO, ALTO_SUELO))
        for horizontal in range(inicio, ANCHO_ENTORNO, ancho):
            self.ventana.blit(self.suelo, (horizontal, ALTO_ENTORNO))
        self.ventana.set_clip(recorte_previo)

    def dibujar_texto(
        self, superficie, texto, posicion, fuente, color=COLOR_TEXTO,
    ):
        """Dibuja una etiqueta con la fuente ya preparada."""
        superficie.blit(fuente.render(texto, True, color), posicion)

    def dibujar_filas_panel(self, filas, inicio, separacion=22):
        """Alinea las etiquetas a la izquierda y los valores a la derecha."""
        for indice, (etiqueta, valor) in enumerate(filas):
            vertical = inicio + separacion * indice
            self.dibujar_texto(
                self.ventana, etiqueta, (ANCHO_ENTORNO + 24, vertical),
                self.fuente_normal, COLOR_SECUNDARIO,
            )
            texto = self.fuente_valor.render(str(valor), True, COLOR_TEXTO)
            margen_derecho = TAMANO_VENTANA[0] - 24
            posicion = texto.get_rect(topright=(margen_derecho, vertical))
            self.ventana.blit(texto, posicion)

    def dibujar_panel(self):
        """Presenta los contadores y las entradas del último paso neuronal."""
        margen = ANCHO_ENTORNO + 24
        self.dibujar_texto(
            self.ventana, "Modo de juego", (margen, 16),
            self.fuente_pequena, COLOR_SECUNDARIO,
        )
        fuente_titulo = (
            self.fuente_titulo_evolucion if self.modo in MODOS_EVOLUTIVOS
            else self.fuente_titulo
        )
        self.dibujar_texto(
            self.ventana, MODOS[self.modo], (margen, 36), fuente_titulo
        )
        estado, color = self.estado_partida()
        caja_estado = (margen, 78, 272, 30)
        pygame.draw.rect(
            self.ventana, COLOR_CONTROLES, caja_estado, border_radius=5
        )
        self.dibujar_texto(
            self.ventana, estado, (margen + 10, 84), self.fuente_valor, color
        )
        if self.modo in MODOS_EVOLUTIVOS:
            self.dibujar_panel_evolucion()
        else:
            self.dibujar_panel_partida()
        if self.error_carga:
            self.dibujar_texto(
                self.ventana, self.error_carga, (margen, 516),
                self.fuente_pequena, COLOR_COLISION,
            )

    def dibujar_panel_partida(self):
        """Muestra los contadores de los modos de partida libre."""
        margen = ANCHO_ENTORNO + 24
        self.dibujar_texto(
            self.ventana, "PARTIDA", (margen, 125), self.fuente_pequena,
            COLOR_ACTIVO,
        )
        segundos = self.entorno.fotogramas_sobrevividos / PASOS_POR_SEGUNDO
        self.dibujar_filas_panel((
            ("Semilla", self.semilla),
            ("Tuberías superadas", self.entorno.tuberias_superadas),
            ("Fotogramas sobrevividos", self.entorno.fotogramas_sobrevividos),
            ("Pasos ejecutados", self.entorno.pasos_ejecutados),
            ("Segundos simulados", f"{segundos:.2f}"),
            ("Aptitud acumulada", self.calcular_aptitud()),
        ), 149)
        if self.modo != "manual":
            self.dibujar_panel_neuronal()

    def dibujar_panel_evolucion(self):
        """Distingue las estadísticas de entrenamiento de la partida actual."""
        margen = ANCHO_ENTORNO + 24
        generacion = self.generacion_actual
        total = len(self.registros_evolucion)
        ultima = total - 1
        registro = self.registros_evolucion[generacion]
        if self.modo == "evolucion_pso":
            ronda = "ITERACIÓN"
            seccion = "ENTRENAMIENTO · REPRODUCE gBest"
            mejor_actual = "Mejor de la iteración"
            poblacion = "Promedio del enjambre"
            mejor_historica = "Mejor histórica global (gBest)"
        else:
            ronda = "GENERACIÓN"
            seccion = "ENTRENAMIENTO"
            mejor_actual = "Mejor de la generación"
            poblacion = "Promedio de la población"
            mejor_historica = "Mejor histórica"
        encabezado = f"{ronda} {generacion} / {ultima} · {total} registros"
        self.dibujar_texto(
            self.ventana, encabezado,
            (margen, 121), self.fuente_pequena, COLOR_ACTIVO,
        )
        progreso = generacion / ultima if ultima else 1
        pygame.draw.rect(self.ventana, COLOR_LINEA, (margen, 145, 272, 5))
        ancho_progreso = round(272 * progreso)
        if ancho_progreso:
            pygame.draw.rect(
                self.ventana, COLOR_ACTIVO, (margen, 145, ancho_progreso, 5)
            )
        self.dibujar_texto(
            self.ventana, seccion, (margen, 162),
            self.fuente_pequena, COLOR_ACTIVO,
        )
        promedio = registro["aptitud_promedio"]
        self.dibujar_filas_panel((
            (mejor_actual, f"{registro['mejor_aptitud']:.2f}"),
            (poblacion, f"{promedio:.2f}"),
            (mejor_historica, f"{registro['mejor_aptitud_historica']:.2f}"),
            ("Evaluaciones acumuladas", registro["evaluaciones_acumuladas"]),
        ), 181)
        self.dibujar_grafica_evolucion(margen, 270, 272, 45)
        self.dibujar_texto(
            self.ventana, "PARTIDA VISUAL", (margen, 331),
            self.fuente_pequena, COLOR_ACTIVO,
        )
        automatica = self.reproduccion_automatica
        seleccion = "Activada" if automatica else "Desactivada"
        if self.reproduccion_automatica and self.en_pausa:
            seleccion = "En pausa"
        segundos = self.entorno.fotogramas_sobrevividos / PASOS_POR_SEGUNDO
        self.dibujar_filas_panel((
            ("Semilla", self.semilla),
            ("Aptitud de esta partida", self.calcular_aptitud()),
            ("Tuberías superadas", self.entorno.tuberias_superadas),
            ("Fotogramas sobrevividos", self.entorno.fotogramas_sobrevividos),
            ("Pasos ejecutados", self.entorno.pasos_ejecutados),
            ("Segundos simulados", f"{segundos:.2f}"),
            ("Reproducción automática", seleccion),
            ("Velocidad de reproducción", f"{self.velocidad:g}×"),
        ), 354, separacion=20)

    def dibujar_grafica_evolucion(self, izquierda, arriba, ancho, alto):
        """Traza la aptitud de los vectores hasta la ronda seleccionada."""
        campo = (
            "mejor_aptitud_historica" if self.modo == "evolucion_pso"
            else "mejor_aptitud"
        )
        aptitudes = [registro[campo] for registro in self.registros_evolucion]
        maximo = max(1, max(aptitudes))
        ultima = max(1, len(aptitudes) - 1)
        pygame.draw.rect(
            self.ventana, COLOR_CONTROLES, (izquierda, arriba, ancho, alto)
        )
        puntos = []
        for generacion in range(self.generacion_actual + 1):
            horizontal = izquierda + round((ancho - 1) * generacion / ultima)
            escala = (alto - 8) * aptitudes[generacion] / maximo
            vertical = arriba + alto - 4 - round(escala)
            puntos.append((horizontal, vertical))
        if len(puntos) > 1:
            pygame.draw.lines(self.ventana, COLOR_ACTIVO, False, puntos, 2)
        pygame.draw.circle(self.ventana, COLOR_ACTIVO, puntos[-1], 3)

    def dibujar_panel_neuronal(self):
        """Muestra la arquitectura, la salida y la acción aplicada."""
        margen = ANCHO_ENTORNO + 24
        pygame.draw.line(
            self.ventana, COLOR_LINEA, (margen, 291), (margen + 272, 291)
        )
        arquitectura = "-".join(str(neuronas) for neuronas in ARQUITECTURA)
        self.dibujar_texto(
            self.ventana, f"RED NEURONAL  {arquitectura}", (margen, 306),
            self.fuente_pequena, COLOR_ACTIVO,
        )
        if self.modo == "optimizada":
            metodo = "Algoritmo genético"
        elif self.modo == "optimizada_pso":
            metodo = "Optimización por enjambre de partículas"
        else:
            metodo = "Inicialización aleatoria"
        self.dibujar_texto(
            self.ventana, metodo, (margen, 329),
            self.fuente_normal, COLOR_SECUNDARIO,
        )
        etiquetas = (
            "Altura normalizada", "Velocidad normalizada",
            "Distancia horizontal norm.", "Diferencia de altura norm.",
        )
        valores = ("—",) * len(etiquetas)
        salida, accion = "—", "—"
        if self.ultimas_entradas is not None:
            valores = tuple(f"{valor:+.4f}" for valor in self.ultimas_entradas)
            salida = f"{self.ultima_salida:.4f}"
            accion = "Aletear" if self.ultima_accion else "No aletear"
        self.dibujar_filas_panel(zip(etiquetas, valores), 356)
        filas = (("Salida RNA", salida), ("Acción", accion))
        self.dibujar_filas_panel(filas, 456)

    def dibujar_aviso(self):
        """Mantiene visible el resultado o la indicación de pausa o inicio."""
        if self.entorno.partida_terminada:
            if self.reproduccion_automatica and self.en_pausa:
                detalle = "P para continuar la reproducción"
            elif (
                self.reproduccion_automatica
                and self.generacion_actual < len(self.registros_evolucion) - 1
            ):
                detalle = "Avance automático a la siguiente ronda"
            else:
                detalle = "R para reiniciar · 1 a 6 para cambiar de modo"
        elif self.en_pausa:
            detalle = "P para reanudar"
        elif self.esperando_inicio:
            detalle = "Pulsa ESPACIO para empezar"
        else:
            return
        titulo, color = self.estado_partida()
        pygame.draw.rect(self.area_juego, COLOR_PANEL, (24, 28, 432, 76), 0, 8)
        self.dibujar_texto(
            self.area_juego, titulo, (40, 38), self.fuente_titulo, color
        )
        self.dibujar_texto(
            self.area_juego, detalle, (40, 72),
            self.fuente_normal, COLOR_SECUNDARIO,
        )

    def dibujar_entorno(self):
        """Dibuja la escena de 480 × 480 junto a la interfaz."""
        self.ventana.fill(COLOR_PANEL)
        self.area_juego.blit(self.fondo, (0, 0))
        self.dibujar_tuberias()
        self.dibujar_pajaro()
        self.dibujar_aviso()
        self.ventana.blit(self.area_juego, (0, 0))
        self.dibujar_suelo()
        self.dibujar_panel()
        self.dibujar_controles()

    def dibujar_controles(self):
        """Muestra los atajos comunes y los exclusivos del modo evolución."""
        pygame.draw.rect(self.ventana, COLOR_CONTROLES, (
            0, ALTO_PANEL, TAMANO_VENTANA[0], ALTO_CONTROLES,
        ))
        modos = (
            "1 Manual   2 RNA aleatoria   3 RNA GA   4 Evolución GA   "
            "5 RNA PSO   6 Evolución PSO"
        )
        if self.modo in MODOS_EVOLUTIVOS:
            ronda = (
                "Iteración" if self.modo == "evolucion_pso" else "Generación"
            )
            filas = (
                (modos, COLOR_ACTIVO),
                (
                    f"← → {ronda}   Inicio / Fin   A Reproducción automática",
                    COLOR_TEXTO,
                ),
                (
                    "R Reiniciar     P Pausa     F1 Cajas     ESC Salir",
                    COLOR_SECUNDARIO,
                ),
            )
            for indice, (texto, color) in enumerate(filas):
                self.dibujar_texto(
                    self.ventana, texto, (20, ALTO_PANEL + 2 + 17 * indice),
                    self.fuente_pequena, color,
                )
            return
        self.dibujar_texto(
            self.ventana, modos,
            (20, ALTO_PANEL + 8), self.fuente_valor, COLOR_ACTIVO,
        )
        self.dibujar_texto(
            self.ventana,
            "ESPACIO Aletear   R Reiniciar   P Pausa   F1 Cajas   ESC Salir",
            (20, ALTO_PANEL + 31), self.fuente_pequena, COLOR_SECUNDARIO,
        )

    def preparar_ventana(self):
        """Crea la ventana y prepara las superficies y fuentes de dibujo."""
        self.ventana = pygame.display.set_mode(TAMANO_VENTANA)
        pygame.display.set_caption("Flappy Bird IA · Demostración")
        pygame.key.set_repeat()
        tamano_tablero = (ANCHO_ENTORNO, ALTO_ENTORNO)
        self.area_juego = pygame.Surface(tamano_tablero).convert()
        self.fuente_titulo = pygame.font.SysFont("segoeui", 26, bold=True)
        self.fuente_titulo_evolucion = pygame.font.SysFont(
            "segoeui", 21, bold=True
        )
        self.fuente_valor = pygame.font.SysFont("segoeui", 16, bold=True)
        self.fuente_normal = pygame.font.SysFont("segoeui", 15)
        self.fuente_pequena = pygame.font.SysFont("segoeui", 14)
        self.cargar_recursos()

    def ejecutar(self):
        """Mantiene el bucle de eventos, actualización y presentación."""
        self.preparar_ventana()
        reloj = pygame.time.Clock()
        self.reiniciar_reloj()
        while True:
            for evento in pygame.event.get():
                if not self.procesar_evento(evento):
                    return
            self.actualizar_por_tiempo()
            self.dibujar_entorno()
            pygame.display.flip()
            reloj.tick(PASOS_POR_SEGUNDO)


def ejecutar_aplicacion():
    """Lee los argumentos y abre la aplicación visual."""
    analizador = argparse.ArgumentParser(
        description="Juega o compara las redes del proyecto en una ventana."
    )
    analizador.add_argument("--modo", choices=MODOS, default="optimizada")
    analizador.add_argument(
        "--semilla", type=int,
        help="Semilla del entorno (2001 en partida libre, 101 en evolución).",
    )
    analizador.add_argument(
        "--ruta-entrenamiento", type=Path,
        help="Carpeta de la solución o historial de GA.",
    )
    analizador.add_argument(
        "--ruta-pso", type=Path, help="Carpeta de resultados de PSO.",
    )
    analizador.add_argument(
        "--generacion-inicial", type=int, default=0,
        help="Generación inicial de la evolución de GA.",
    )
    analizador.add_argument(
        "--iteracion-inicial", type=int, default=0,
        help="Iteración inicial de la evolución de PSO.",
    )
    analizador.add_argument(
        "--velocidad", type=float, default=1.0,
        help="Multiplicador del ritmo de simulación en modo evolución.",
    )
    argumentos = analizador.parse_args()
    if argumentos.semilla is not None and argumentos.semilla < 0:
        analizador.error("La semilla del entorno debe ser no negativa.")
    try:
        demostracion = DemostracionVisual(
            argumentos.modo, argumentos.semilla, argumentos.ruta_entrenamiento,
            generacion_inicial=argumentos.generacion_inicial,
            velocidad=argumentos.velocidad,
            ruta_pso=argumentos.ruta_pso,
            iteracion_inicial=argumentos.iteracion_inicial,
        )
        pygame.display.init()
        pygame.font.init()
        demostracion.ejecutar()
    except (ValueError, pygame.error) as error:
        analizador.error(str(error))
    finally:
        pygame.quit()


if __name__ == "__main__":
    ejecutar_aplicacion()
