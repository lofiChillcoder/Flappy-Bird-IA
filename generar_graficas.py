"""Genera gráficas de una evaluación y su entrenamiento desde CSV y JSON."""

import argparse
import csv
import json
import math
from pathlib import Path
from uuid import uuid4

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ_PROYECTO = Path(__file__).resolve().parent
CARPETA_GRAFICAS = RAIZ_PROYECTO / "resultados" / "graficas"
CONFIGURACIONES = {
    "aleatoria": ("RNA aleatoria", "#365C8D"),
    "optimizada": ("RNA optimizada", "#AF5D06"),
}
CONFIGURACIONES_CON_PSO = {
    "aleatoria": CONFIGURACIONES["aleatoria"],
    "optimizada": ("RNA optimizada GA", CONFIGURACIONES["optimizada"][1]),
    "optimizada_pso": ("RNA optimizada PSO", "#15766A"),
}
ETIQUETAS_METRICAS = {
    "fotogramas_sobrevividos": ("Fotogramas sobrevividos", "Fotogramas"),
    "tuberias_superadas": ("Tuberías superadas", "Tuberías"),
    "segundos_supervivencia": ("Supervivencia", "Segundos simulados"),
    "aptitud": ("Aptitud", "Puntos"),
}


def leer_historial(ruta_entrenamiento):
    """Lee las tres series de aptitud con sus generaciones originales."""
    with (ruta_entrenamiento / "historial_generaciones.csv").open(
        encoding="utf-8", newline=""
    ) as archivo:
        historial = list(csv.DictReader(archivo))
    generaciones = [int(fila["generacion"]) for fila in historial]
    if not generaciones or generaciones != list(range(len(historial))):
        raise ValueError("Se requieren generaciones consecutivas desde cero.")

    series = {}
    for columna in (
        "mejor_aptitud", "mejor_aptitud_historica", "aptitud_promedio"
    ):
        valores = [float(fila[columna]) for fila in historial]
        if not all(math.isfinite(valor) for valor in valores):
            raise ValueError(f"Valores inválidos en el historial: {columna}.")
        series[columna] = valores
    return generaciones, series


def leer_estadisticas(ruta_evaluacion):
    """Lee las medias y desviaciones poblacionales de las cuatro métricas."""
    estadisticas = {}
    with (ruta_evaluacion / "resumen_evaluacion.csv").open(
        encoding="utf-8", newline=""
    ) as archivo:
        for fila in csv.DictReader(archivo):
            clave = (fila["configuracion"], fila["metrica"])
            media = float(fila["media"])
            desviacion = float(fila["desviacion_estandar"])
            if clave in estadisticas or not (
                math.isfinite(media) and math.isfinite(desviacion)
                and desviacion >= 0
            ):
                raise ValueError("El resumen contiene estadísticas inválidas.")
            estadisticas[clave] = media, desviacion

    claves_esperadas = {
        (configuracion, metrica) for configuracion in CONFIGURACIONES
        for metrica in ETIQUETAS_METRICAS
    }
    if set(estadisticas) != claves_esperadas:
        raise ValueError("El resumen debe cubrir ambas RNA y cuatro métricas.")
    return estadisticas


def leer_aptitudes_por_semilla(
    ruta_evaluacion, semillas, configuraciones=CONFIGURACIONES,
):
    """Lee una aptitud por combinación de semilla y configuración."""
    aptitudes = {}
    with (ruta_evaluacion / "metricas_por_partida.csv").open(
        encoding="utf-8", newline=""
    ) as archivo:
        for fila in csv.DictReader(archivo):
            clave = (fila["configuracion"], int(fila["semilla"]))
            aptitud = float(fila["aptitud"])
            if clave in aptitudes or not math.isfinite(aptitud):
                raise ValueError("Partidas inválidas o repetidas en el CSV.")
            aptitudes[clave] = aptitud

    claves_esperadas = {
        (configuracion, semilla) for configuracion in configuraciones
        for semilla in semillas
    }
    if set(aptitudes) != claves_esperadas:
        raise ValueError("Faltan semillas o configuraciones en las partidas.")
    return aptitudes


def preparar_eje(eje, titulo, etiqueta_vertical):
    """Aplica el estilo común de las figuras."""
    eje.set_title(titulo, loc="left", fontweight="bold", pad=10)
    eje.set_ylabel(etiqueta_vertical)
    eje.set_axisbelow(True)
    eje.grid(axis="y", color="#E1E6EC", linewidth=0.7)
    eje.spines[["top", "right"]].set_visible(False)


def guardar_figura(figura, ruta):
    """Exporta una figura sobre fondo blanco y la cierra."""
    try:
        figura.savefig(ruta, dpi=300, facecolor="white")
    finally:
        plt.close(figura)


def graficar_historial(carpeta, generaciones, series, descubrimiento):
    """Genera las tres figuras de evolución del algoritmo genético."""
    mejor = series["mejor_aptitud"]
    historica = series["mejor_aptitud_historica"]
    promedio = series["aptitud_promedio"]
    color_mejor = "#254D73"
    color_promedio = "#567766"

    figura, eje = plt.subplots(figsize=(8, 4.3), layout="constrained")
    preparar_eje(eje, "Mejor aptitud durante el entrenamiento", "Aptitud")
    eje.set_xlabel("Generación")
    eje.plot(
        generaciones, historica, color=color_mejor, linewidth=2.8,
        label="Mejor aptitud histórica",
    )
    eje.plot(
        generaciones, mejor, color="#D68933", linestyle="--", linewidth=1.6,
        label="Mejor aptitud de la generación",
    )
    eje.legend(loc="upper left", frameon=False)
    guardar_figura(figura, carpeta / "mejor_aptitud.png")

    figura, eje = plt.subplots(figsize=(8, 4.3), layout="constrained")
    preparar_eje(eje, "Aptitud promedio de la población", "Aptitud")
    eje.set_xlabel("Generación")
    eje.plot(
        generaciones, promedio, color=color_promedio, linewidth=1.7,
        marker="o", markersize=3,
    )
    guardar_figura(figura, carpeta / "aptitud_promedio.png")

    figura, eje = plt.subplots(figsize=(8, 4.5), layout="constrained")
    preparar_eje(eje, "Convergencia del algoritmo genético", "Aptitud")
    eje.set_xlabel("Generación")
    eje.plot(
        generaciones, historica, color=color_mejor, linewidth=2.2,
        label="Mejor aptitud histórica",
    )
    eje.plot(
        generaciones, promedio, color=color_promedio, linewidth=1.7,
        label="Aptitud promedio",
    )
    maximo = historica[descubrimiento]
    eje.scatter(descubrimiento, maximo, s=30, color=color_mejor, zorder=3)
    eje.annotate(
        f"Máximo hallado en generación {descubrimiento}",
        (descubrimiento, maximo), xytext=(0, -18), textcoords="offset points",
        ha="center", va="top", color=color_mejor, fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5},
        annotation_clip=False,
    )
    eje.legend(loc="upper left", frameon=False)
    guardar_figura(figura, carpeta / "convergencia_algoritmo_genetico.png")


def graficar_comparacion(carpeta, estadisticas):
    """Compara las medias con barras de una desviación estándar poblacional."""
    figura, ejes = plt.subplots(
        2, 2, figsize=(8.5, 6), layout="constrained"
    )
    figura.suptitle(
        "Desempeño antes y después del entrenamiento",
        fontsize=15, fontweight="bold",
    )
    nombres, colores = zip(*CONFIGURACIONES.values())
    for eje, (metrica, etiquetas) in zip(
        ejes.flat, ETIQUETAS_METRICAS.items()
    ):
        medias, desviaciones = zip(*(
            estadisticas[(configuracion, metrica)]
            for configuracion in CONFIGURACIONES
        ))
        titulo, unidad = etiquetas
        preparar_eje(eje, titulo, unidad)
        barras = eje.bar(
            nombres, medias, yerr=desviaciones, color=colores, width=0.52,
            capsize=4, error_kw={"ecolor": "#25272B", "elinewidth": 1},
        )
        eje.margins(y=0.18)
        eje.bar_label(
            barras, labels=[f"{media:.2f}" for media in medias],
            padding=5, fontsize=9,
        )
    guardar_figura(figura, carpeta / "comparacion_antes_despues.png")


def graficar_aptitud_por_semilla(
    carpeta, semillas, aptitudes, configuraciones=CONFIGURACIONES,
    nombre_archivo="aptitud_por_semilla.png",
):
    """Muestra la aptitud de cada configuración mediante barras agrupadas."""
    figura, eje = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    preparar_eje(eje, "Aptitud en las semillas de prueba", "Aptitud")
    eje.set_xlabel("Semilla de prueba")
    posiciones = np.arange(len(semillas))
    cantidad = len(configuraciones)
    ancho = 0.68 / cantidad
    for indice, (configuracion, (nombre, color)) in enumerate(
        configuraciones.items()
    ):
        valores = [aptitudes[(configuracion, semilla)] for semilla in semillas]
        eje.bar(
            posiciones + (indice - (cantidad - 1) / 2) * ancho, valores,
            width=ancho, color=color, label=nombre,
        )
    eje.set_xticks(posiciones, semillas)
    eje.margins(y=0.14)
    eje.legend(loc="upper left", frameon=False, ncols=cantidad)
    guardar_figura(figura, carpeta / nombre_archivo)


def generar_grafica_generalizacion_pso(
    ruta_evaluacion_ga, ruta_evaluacion_pso,
):
    """Combina las evidencias por semilla sin ejecutar partidas nuevas."""
    ruta_resumen_ga = ruta_evaluacion_ga / "resumen_evaluacion.json"
    ruta_resumen_pso = ruta_evaluacion_pso / "resumen_evaluacion.json"
    resumen_ga = json.loads(ruta_resumen_ga.read_text(encoding="utf-8"))
    resumen_pso = json.loads(ruta_resumen_pso.read_text(encoding="utf-8"))
    if resumen_pso.get("metaheuristica") != "PSO":
        raise ValueError("La evaluación complementaria debe proceder de PSO.")
    semillas = resumen_ga["semillas_prueba"]
    if (
        len(semillas) != 10 or len(set(semillas)) != 10
        or semillas != resumen_pso["semillas_prueba"]
    ):
        raise ValueError("Se requieren las mismas diez semillas únicas.")
    aptitudes = leer_aptitudes_por_semilla(ruta_evaluacion_ga, semillas)
    aptitudes.update(leer_aptitudes_por_semilla(
        ruta_evaluacion_pso, semillas, ("optimizada_pso",)
    ))
    identificador = ruta_evaluacion_pso.name
    carpeta = CARPETA_GRAFICAS / f"{identificador}_{uuid4().hex[:12]}"
    carpeta.mkdir(parents=True)
    graficar_aptitud_por_semilla(
        carpeta, semillas, aptitudes, CONFIGURACIONES_CON_PSO,
        "generalizacion_aleatoria_ga_pso.png",
    )
    return carpeta


def generar_graficas(ruta_entrenamiento, ruta_evaluacion):
    """Valida la procedencia y genera las cinco imágenes de una evaluación."""
    ruta_entrenamiento = ruta_entrenamiento.resolve()
    ruta_evaluacion = ruta_evaluacion.resolve()
    ruta_resumen = ruta_evaluacion / "resumen_evaluacion.json"
    resumen = json.loads(ruta_resumen.read_text(encoding="utf-8"))
    ruta_registrada = RAIZ_PROYECTO / resumen["ruta_entrenamiento"]
    if ruta_registrada.resolve() != ruta_entrenamiento:
        raise ValueError("La evaluación pertenece a otro entrenamiento.")
    semillas = resumen["semillas_prueba"]
    if len(semillas) != 10 or len(set(semillas)) != 10:
        raise ValueError("El resumen debe indicar diez semillas distintas.")

    generaciones, series = leer_historial(ruta_entrenamiento)
    ruta_solucion = ruta_entrenamiento / "mejor_solucion.json"
    solucion = json.loads(ruta_solucion.read_text(encoding="utf-8"))
    descubrimiento = solucion["generacion_descubrimiento"]
    historica = series["mejor_aptitud_historica"]
    if (
        type(descubrimiento) is not int
        or descubrimiento != historica.index(max(historica))
        or solucion["mejor_aptitud"] != historica[descubrimiento]
    ):
        raise ValueError("El máximo guardado debe coincidir con el historial.")
    estadisticas = leer_estadisticas(ruta_evaluacion)
    aptitudes = leer_aptitudes_por_semilla(ruta_evaluacion, semillas)

    carpeta = CARPETA_GRAFICAS / f"{ruta_evaluacion.name}_{uuid4().hex[:12]}"
    carpeta.mkdir(parents=True)
    graficar_historial(carpeta, generaciones, series, descubrimiento)
    graficar_comparacion(carpeta, estadisticas)
    graficar_aptitud_por_semilla(carpeta, semillas, aptitudes)
    return carpeta


def ejecutar_graficas():
    """Lee las dos rutas requeridas y muestra el destino de las gráficas."""
    analizador = argparse.ArgumentParser(
        description="Genera gráficas de un entrenamiento y su evaluación."
    )
    analizador.add_argument("--ruta-entrenamiento", type=Path)
    analizador.add_argument("--ruta-evaluacion", required=True, type=Path)
    analizador.add_argument("--ruta-evaluacion-pso", type=Path)
    argumentos = analizador.parse_args()
    if argumentos.ruta_evaluacion_pso is None:
        if argumentos.ruta_entrenamiento is None:
            analizador.error("Indica --ruta-entrenamiento para graficar GA.")
    elif argumentos.ruta_entrenamiento is not None:
        analizador.error("Indica ambas evaluaciones para comparar GA y PSO.")
    try:
        if argumentos.ruta_evaluacion_pso is None:
            carpeta = generar_graficas(
                argumentos.ruta_entrenamiento, argumentos.ruta_evaluacion
            )
        else:
            carpeta = generar_grafica_generalizacion_pso(
                argumentos.ruta_evaluacion, argumentos.ruta_evaluacion_pso
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        analizador.error(str(error))
    print(f"Gráficas guardadas en {carpeta.relative_to(RAIZ_PROYECTO)}")


if __name__ == "__main__":
    ejecutar_graficas()
