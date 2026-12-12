"""Ejecuta el entrenamiento y guarda las evidencias de cada corrida."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from algoritmo_genetico import (
    GENERACIONES_PREDETERMINADAS,
    SEMILLA_PREDETERMINADA,
    AlgoritmoGenetico,
)
from funcion_aptitud import SEMILLAS_ENTRENAMIENTO, evaluar_solucion
from red_neuronal import PerceptronMulticapa

CARPETA_ENTRENAMIENTO = (
    Path(__file__).resolve().parent / "resultados" / "entrenamiento"
)
COLUMNAS_HISTORIAL = (
    "generacion",
    "mejor_aptitud",
    "aptitud_promedio",
    "mejor_aptitud_historica",
    "evaluaciones_acumuladas",
)


def mostrar_generacion(registro):
    """Muestra el progreso después de evaluar una población completa."""
    print(
        f"Generación {registro['generacion']:2d} | "
        f"Mejor {registro['mejor_aptitud']:.2f} | "
        f"Promedio {registro['aptitud_promedio']:.2f} | "
        f"Histórica {registro['mejor_aptitud_historica']:.2f} | "
        f"Evaluaciones {registro['evaluaciones_acumuladas']}",
        flush=True,
    )


def guardar_resultados(algoritmo, resultado, segundos_optimizacion):
    """Guarda el historial, la solución y el resumen en una carpeta propia."""
    CARPETA_ENTRENAMIENTO.mkdir(parents=True, exist_ok=True)
    prefijo = (
        f"semilla_{algoritmo.semilla}_generaciones_{algoritmo.generaciones}_"
    )
    carpeta = Path(mkdtemp(prefix=prefijo, dir=CARPETA_ENTRENAMIENTO))

    historial = resultado["historial"]
    with (carpeta / "historial_generaciones.csv").open(
        "x", encoding="utf-8", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_HISTORIAL)
        escritor.writeheader()
        escritor.writerows(historial)

    ruta_generaciones = carpeta / "mejores_individuos_por_generacion.json"
    registros_guardables = [
        {
            **registro,
            "vector_parametros": registro["vector_parametros"].tolist(),
        }
        for registro in resultado["mejores_individuos_por_generacion"]
    ]
    with ruta_generaciones.open("x", encoding="utf-8") as archivo:
        json.dump(registros_guardables, archivo, indent=2, allow_nan=False)
        archivo.write("\n")

    mejor_solucion = {
        "arquitectura": [4, 4, 1],
        "vector_parametros": resultado["mejor_vector"].tolist(),
        "orden_parametros": {
            "0:16": "Pesos de entrada a capa oculta, una fila por neurona",
            "16:20": "Sesgos de la capa oculta",
            "20:24": "Pesos de capa oculta a salida",
            "24": "Sesgo de salida",
        },
        "mejor_aptitud": historial[-1]["mejor_aptitud_historica"],
        "generacion_descubrimiento": resultado["generacion_descubrimiento"],
        "semilla_algoritmo": algoritmo.semilla,
        "semillas_entrenamiento": SEMILLAS_ENTRENAMIENTO,
    }
    ruta_solucion = carpeta / "mejor_solucion.json"
    with ruta_solucion.open("x", encoding="utf-8") as archivo:
        json.dump(
            mejor_solucion, archivo, ensure_ascii=False, indent=2,
            allow_nan=False,
        )
        archivo.write("\n")

    # La comprobación usa el vector leído del archivo y queda fuera del tiempo
    # y del presupuesto de optimización.
    solucion_guardada = json.loads(ruta_solucion.read_text(encoding="utf-8"))
    vector_guardado = solucion_guardada["vector_parametros"]
    PerceptronMulticapa(vector_guardado)
    aptitud_verificada, partidas_verificacion = evaluar_solucion(
        vector_guardado, SEMILLAS_ENTRENAMIENTO
    )
    if (
        aptitud_verificada != mejor_solucion["mejor_aptitud"]
        or partidas_verificacion != resultado["metricas_mejor_solucion"]
    ):
        raise RuntimeError("La solución guardada no reproduce sus métricas.")

    resumen = {
        "hiperparametros": {
            "tamano_poblacion": algoritmo.tamano_poblacion,
            "generaciones_evolutivas": algoritmo.generaciones,
            "numero_parametros": algoritmo.numero_parametros,
            "tamano_torneo": algoritmo.tamano_torneo,
            "probabilidad_cruzamiento": algoritmo.probabilidad_cruzamiento,
            "probabilidad_mutacion_por_gen": algoritmo.probabilidad_mutacion,
            "media_mutacion": 0,
            "desviacion_mutacion": algoritmo.desviacion_mutacion,
            "cantidad_elites": 1,
            "intervalo_inicial": [-1, 1],
            "semilla_algoritmo": algoritmo.semilla,
            "semillas_entrenamiento": SEMILLAS_ENTRENAMIENTO,
        },
        "mejor_aptitud_inicial": historial[0]["mejor_aptitud"],
        "aptitud_promedio_inicial": historial[0]["aptitud_promedio"],
        "mejor_aptitud_final": historial[-1]["mejor_aptitud"],
        "aptitud_promedio_final": historial[-1]["aptitud_promedio"],
        "segundos_optimizacion": segundos_optimizacion,
        "evaluaciones_totales": resultado["evaluaciones_totales"],
        "partidas_totales": resultado["partidas_totales"],
        "metricas_mejor_solucion": resultado["metricas_mejor_solucion"],
        "primer_limite_en_todas_las_semillas": (
            resultado["primer_limite_en_todas_las_semillas"]
        ),
        "evaluaciones_verificacion": 1,
        "partidas_verificacion": len(partidas_verificacion),
        "aptitud_verificada": aptitud_verificada,
    }
    with (carpeta / "resumen_entrenamiento.json").open(
        "x", encoding="utf-8"
    ) as archivo:
        json.dump(
            resumen, archivo, ensure_ascii=False, indent=2, allow_nan=False
        )
        archivo.write("\n")
    return carpeta


def entrenar():
    """Lee argumentos, ejecuta la optimización y presenta los resultados."""
    analizador = argparse.ArgumentParser(
        description="Entrena la RNA de Flappy Bird con un algoritmo genético."
    )
    analizador.add_argument(
        "--generaciones", type=int, default=GENERACIONES_PREDETERMINADAS,
        help="Rondas evolutivas después de evaluar la población inicial.",
    )
    analizador.add_argument(
        "--semilla", type=int, default=SEMILLA_PREDETERMINADA,
        help="Semilla del generador del algoritmo genético.",
    )
    argumentos = analizador.parse_args()
    try:
        algoritmo = AlgoritmoGenetico(
            generaciones=argumentos.generaciones, semilla=argumentos.semilla
        )
    except ValueError as error:
        analizador.error(str(error))

    inicio = perf_counter()
    resultado = algoritmo.ejecutar(mostrar_generacion)
    segundos_optimizacion = perf_counter() - inicio
    carpeta = guardar_resultados(algoritmo, resultado, segundos_optimizacion)

    primer_limite = resultado["primer_limite_en_todas_las_semillas"]
    if primer_limite is not None:
        print(
            "Primer individuo al límite en las tres semillas en la generación "
            f"{primer_limite['generacion']}, evaluación "
            f"{primer_limite['evaluaciones_acumuladas']}."
        )
    print(f"Tiempo real de optimización: {segundos_optimizacion:.3f} s.")
    ruta_relativa = carpeta.relative_to(CARPETA_ENTRENAMIENTO.parent.parent)
    print(f"Resultados: {ruta_relativa}")


if __name__ == "__main__":
    entrenar()
