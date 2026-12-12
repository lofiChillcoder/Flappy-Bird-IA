"""Compara una RNA aleatoria y una optimizada en las semillas reservadas."""

import argparse
import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from demostracion_fase1 import SEMILLA_PARAMETROS
from funcion_aptitud import (
    SEMILLAS_ENTRENAMIENTO,
    SEMILLAS_PRUEBA,
    evaluar_solucion,
)
from red_neuronal import PerceptronMulticapa

RAIZ_PROYECTO = Path(__file__).resolve().parent
CARPETA_EVALUACION = RAIZ_PROYECTO / "resultados" / "evaluacion"
ARQUITECTURA = [4, 4, 1]
METRICAS_NUMERICAS = (
    "fotogramas_sobrevividos",
    "tuberias_superadas",
    "segundos_supervivencia",
    "aptitud",
)
COLUMNAS_PARTIDAS = (
    "configuracion",
    "semilla",
    "fotogramas_sobrevividos",
    "pasos_ejecutados",
    "tuberias_superadas",
    "segundos_supervivencia",
    "aptitud",
    "motivo_terminacion",
)
COLUMNAS_RESUMEN = (
    "configuracion",
    "metrica",
    "media",
    "desviacion_estandar",
)


def generar_vector_aleatorio():
    """Reproduce la inicialización de la demostración de la fase 1."""
    generador_aleatorio = np.random.default_rng(SEMILLA_PARAMETROS)
    return generador_aleatorio.uniform(
        -1, 1, PerceptronMulticapa.NUMERO_PARAMETROS
    )


def cargar_solucion(ruta_entrenamiento, *, metaheuristica_esperada=None):
    """Lee el JSON de entrenamiento y valida los parámetros con la RNA."""
    ruta_solucion = ruta_entrenamiento / "mejor_solucion.json"
    solucion = json.loads(ruta_solucion.read_text(encoding="utf-8"))
    if (
        not isinstance(solucion, dict)
        or solucion.get("arquitectura") != ARQUITECTURA
    ):
        raise ValueError("La arquitectura de la solución debe ser [4, 4, 1].")

    # Las corridas originales de GA son anteriores a la clave metaheuristica.
    if metaheuristica_esperada is not None:
        metaheuristica = solucion.get("metaheuristica", "GA")
        if metaheuristica != metaheuristica_esperada:
            mensaje = (
                f"La solución debe corresponder a {metaheuristica_esperada}."
            )
            raise ValueError(mensaje)

    vector = solucion.get("vector_parametros")
    if not isinstance(vector, list) or any(
        type(parametro) not in (int, float) for parametro in vector
    ):
        raise ValueError("Los parámetros deben ser números reales.")
    PerceptronMulticapa(vector)

    semillas = solucion.get("semillas_entrenamiento")
    if not isinstance(semillas, list) or not semillas or any(
        type(semilla) is not int or semilla < 0 for semilla in semillas
    ):
        raise ValueError("El JSON debe declarar semillas de entrenamiento.")
    return solucion


def validar_semillas(semillas_prueba, semillas_entrenamiento_json):
    """Comprueba que las diez semillas de prueba sean distintas e inéditas."""
    conjunto_prueba = set(semillas_prueba)
    if len(semillas_prueba) != 10 or len(conjunto_prueba) != 10:
        raise ValueError("Se requieren diez semillas de prueba distintas.")
    conjunto_entrenamiento = set(SEMILLAS_ENTRENAMIENTO).union(
        semillas_entrenamiento_json
    )
    if conjunto_prueba & conjunto_entrenamiento:
        raise ValueError("Las semillas de prueba se cruzan con entrenamiento.")


def resumir_partidas(partidas):
    """Calcula medias, desviaciones poblacionales y partidas completadas."""
    estadisticas = {}
    for metrica in METRICAS_NUMERICAS:
        valores = [partida[metrica] for partida in partidas]
        estadisticas[metrica] = {
            "media": float(np.mean(valores)),
            "desviacion_estandar": float(np.std(valores, ddof=0)),
        }

    completadas = sum(
        partida["motivo_terminacion"] == "limite" for partida in partidas
    )
    return {
        "estadisticas": estadisticas,
        "partidas_realizadas": len(partidas),
        "partidas_completadas": completadas,
        "porcentaje_completadas": 100 * completadas / len(partidas),
    }


def evaluar_en_semillas_reservadas(vector, configuracion):
    """Ejecuta una sola configuración y etiqueta las partidas obtenidas."""
    _, partidas = evaluar_solucion(vector, SEMILLAS_PRUEBA)
    semillas_evaluadas = tuple(partida["semilla"] for partida in partidas)
    if semillas_evaluadas != SEMILLAS_PRUEBA:
        raise ValueError("Las partidas deben usar las semillas previstas.")
    metricas = [
        {"configuracion": configuracion, **partida} for partida in partidas
    ]
    return metricas, resumir_partidas(partidas)


def identificar_entrenamiento(ruta):
    """Devuelve una ruta portable para corridas dentro del proyecto."""
    if ruta.is_relative_to(RAIZ_PROYECTO):
        ruta = ruta.relative_to(RAIZ_PROYECTO)
    return ruta.as_posix()


def evaluar_configuraciones(ruta_entrenamiento):
    """Evalúa ambas redes una vez en el mismo conjunto de prueba."""
    ruta_entrenamiento = ruta_entrenamiento.resolve()
    solucion = cargar_solucion(ruta_entrenamiento)
    semillas_entrenamiento = solucion["semillas_entrenamiento"]
    validar_semillas(SEMILLAS_PRUEBA, semillas_entrenamiento)
    vector_aleatorio = generar_vector_aleatorio()
    vectores = {
        "aleatoria": vector_aleatorio,
        "optimizada": solucion["vector_parametros"],
    }
    metricas = []
    configuraciones = {}
    for configuracion, vector in vectores.items():
        partidas, estadisticas = evaluar_en_semillas_reservadas(
            vector, configuracion
        )
        configuraciones[configuracion] = estadisticas
        metricas.extend(partidas)

    resumen = {
        "ruta_entrenamiento": identificar_entrenamiento(ruta_entrenamiento),
        "arquitectura": solucion["arquitectura"],
        "semilla_parametros_aleatorios": SEMILLA_PARAMETROS,
        "vector_parametros_aleatorios": vector_aleatorio.tolist(),
        "semillas_entrenamiento": semillas_entrenamiento,
        "semillas_prueba": SEMILLAS_PRUEBA,
        "partidas_realizadas": len(metricas),
        "desviacion_estandar": {"convencion": "poblacional", "ddof": 0},
        "configuraciones": configuraciones,
    }
    return metricas, resumen


def evaluar_generalizacion_pso(ruta_pso):
    """Evalúa la solución de PSO 42 en diez partidas reservadas."""
    ruta_pso = ruta_pso.resolve()
    solucion = cargar_solucion(ruta_pso, metaheuristica_esperada="PSO")
    semilla_algoritmo = solucion.get("semilla_algoritmo")
    if type(semilla_algoritmo) is not int or semilla_algoritmo != 42:
        raise ValueError("Se requiere la corrida de PSO con semilla 42.")
    semillas_entrenamiento = solucion["semillas_entrenamiento"]
    validar_semillas(SEMILLAS_PRUEBA, semillas_entrenamiento)
    configuracion = "optimizada_pso"
    metricas, estadisticas = evaluar_en_semillas_reservadas(
        solucion["vector_parametros"], configuracion
    )
    return metricas, {
        "ruta_entrenamiento": identificar_entrenamiento(ruta_pso),
        "metaheuristica": "PSO",
        "arquitectura": solucion["arquitectura"],
        "semilla_algoritmo": semilla_algoritmo,
        "semillas_entrenamiento": semillas_entrenamiento,
        "semillas_prueba": SEMILLAS_PRUEBA,
        "partidas_realizadas": len(metricas),
        "partidas_referencia_repetidas": 0,
        "desviacion_estandar": {"convencion": "poblacional", "ddof": 0},
        "configuraciones": {configuracion: estadisticas},
    }


def guardar_evaluacion(metricas, resumen):
    """Guarda las partidas y su resumen con precisión completa."""
    identificador = Path(resumen["ruta_entrenamiento"]).name
    if resumen.get("metaheuristica") == "PSO":
        identificador = f"pso_{identificador}"
    carpeta = CARPETA_EVALUACION / f"{identificador}_{uuid4().hex[:12]}"
    carpeta.mkdir(parents=True)

    with (carpeta / "metricas_por_partida.csv").open(
        "x", newline="", encoding="utf-8"
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_PARTIDAS)
        escritor.writeheader()
        escritor.writerows(metricas)

    with (carpeta / "resumen_evaluacion.csv").open(
        "x", newline="", encoding="utf-8"
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_RESUMEN)
        escritor.writeheader()
        for configuracion, datos in resumen["configuraciones"].items():
            for metrica, estadisticas in datos["estadisticas"].items():
                escritor.writerow({
                    "configuracion": configuracion,
                    "metrica": metrica,
                    **estadisticas,
                })

    with (carpeta / "resumen_evaluacion.json").open(
        "x", encoding="utf-8"
    ) as archivo:
        json.dump(
            resumen, archivo, ensure_ascii=False, indent=2, allow_nan=False
        )
        archivo.write("\n")
    return carpeta


def mostrar_evaluacion(metricas, resumen):
    """Muestra el detalle y las estadísticas con redondeo de presentación."""
    print(
        f"{'Configuración':<15} {'Semilla':>7} {'Fotogramas':>10} "
        f"{'Pasos':>6} {'Tuberías':>8} {'Segundos sim.':>13} "
        f"{'Aptitud':>8}  Terminación"
    )
    for partida in metricas:
        print(
            f"{partida['configuracion']:<15} {partida['semilla']:>7} "
            f"{partida['fotogramas_sobrevividos']:>10} "
            f"{partida['pasos_ejecutados']:>6} "
            f"{partida['tuberias_superadas']:>8} "
            f"{partida['segundos_supervivencia']:>13.4f} "
            f"{partida['aptitud']:>8}  {partida['motivo_terminacion']}"
        )
    print(
        f"\n{'Configuración':<15} {'Métrica':<25} "
        f"{'Media':>12} {'Desv. poblacional':>18}"
    )
    for configuracion, datos in resumen["configuraciones"].items():
        for metrica, estadisticas in datos["estadisticas"].items():
            print(
                f"{configuracion:<15} {metrica:<25} "
                f"{estadisticas['media']:>12.4f} "
                f"{estadisticas['desviacion_estandar']:>18.4f}"
            )
    print("\nPartidas que alcanzaron el límite de pasos")
    for configuracion, datos in resumen["configuraciones"].items():
        print(
            f"{configuracion}: {datos['partidas_completadas']}/"
            f"{datos['partidas_realizadas']} "
            f"({datos['porcentaje_completadas']:.1f} %)"
        )


def ejecutar_evaluacion():
    """Lee los argumentos y evalúa el experimento indicado."""
    analizador = argparse.ArgumentParser(
        description="Evalúa redes en las diez semillas reservadas."
    )
    rutas = analizador.add_mutually_exclusive_group(required=True)
    rutas.add_argument(
        "--ruta-entrenamiento", type=Path,
        help="Carpeta del experimento que contiene mejor_solucion.json.",
    )
    rutas.add_argument(
        "--ruta-pso", type=Path,
        help="Carpeta de la solución de PSO, semilla 42.",
    )
    argumentos = analizador.parse_args()
    try:
        if argumentos.ruta_pso is not None:
            metricas, resumen = evaluar_generalizacion_pso(argumentos.ruta_pso)
        else:
            metricas, resumen = evaluar_configuraciones(
                argumentos.ruta_entrenamiento
            )
        carpeta = guardar_evaluacion(metricas, resumen)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        analizador.error(str(error))
    mostrar_evaluacion(metricas, resumen)
    print(f"\nResultados guardados en {carpeta.relative_to(RAIZ_PROYECTO)}")


if __name__ == "__main__":
    ejecutar_evaluacion()
