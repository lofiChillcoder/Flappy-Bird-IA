"""Genera las figuras de GA y PSO desde los resultados guardados."""

import csv
import json

import numpy as np

from generar_graficas import guardar_figura, plt, preparar_eje

COLORES_ALGORITMOS = {"GA": "#365C8D", "PSO": "#AF5D06"}


def leer_csv(ruta):
    """Lee la tabla guardada con sus encabezados originales."""
    with ruta.open(encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def graficar_convergencia(carpeta, filas):
    """Dibuja la media histórica y su dispersión según las evaluaciones."""
    figura, eje = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    preparar_eje(eje, "Convergencia promedio de GA y PSO", "Aptitud histórica")
    eje.set_xlabel("Evaluaciones acumuladas de la función objetivo")
    for algoritmo, color in COLORES_ALGORITMOS.items():
        datos = [fila for fila in filas if fila["algoritmo"] == algoritmo]
        puntos = [int(fila["evaluaciones_acumuladas"]) for fila in datos]
        medias = np.array([float(fila["media"]) for fila in datos])
        desviaciones = np.array([
            float(fila["desviacion_estandar"]) for fila in datos
        ])
        estilo = "-" if algoritmo == "GA" else "--"
        eje.plot(
            puntos, medias, color=color, label=algoritmo,
            linewidth=2, linestyle=estilo,
        )
        eje.fill_between(
            puntos, medias - desviaciones, medias + desviaciones,
            color=color, alpha=0.16, linewidth=0,
        )
    eje.set_xticks(puntos[::5])
    eje.legend(
        loc="upper left", frameon=False, title="Media ± 1 DE poblacional"
    )
    guardar_figura(figura, carpeta / "convergencia_promedio_ga_pso.png")


def graficar_finales(carpeta, semillas, ejecuciones, resumen):
    """Compara los mejores finales por semilla y mediante sus medias."""
    posiciones = np.arange(len(semillas))
    figura, eje = plt.subplots(figsize=(8, 4.5), layout="constrained")
    preparar_eje(eje, "Mejor aptitud final por ejecución", "Aptitud")
    for indice, (algoritmo, color) in enumerate(COLORES_ALGORITMOS.items()):
        campo = "mejor_aptitud_historica_final"
        finales = [float(ejecuciones[algoritmo, semilla][campo])
                   for semilla in semillas]
        eje.bar(
            posiciones + (indice - 0.5) * 0.34, finales,
            width=0.34, color=color, label=algoritmo,
        )
    eje.set_xticks(posiciones, semillas)
    eje.set_xlabel("Semilla del optimizador")
    eje.margins(y=0.20)
    eje.legend(loc="upper left", ncols=2, frameon=False)
    guardar_figura(figura, carpeta / "aptitud_final_por_ejecucion.png")

    figura, eje = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    preparar_eje(eje, "Media de las mejores aptitudes finales", "Aptitud")
    nombres = tuple(COLORES_ALGORITMOS)
    estadisticas = [
        resumen[algoritmo]["mejores_aptitudes_finales"]
        for algoritmo in nombres
    ]
    medias = [datos["media"] for datos in estadisticas]
    barras = eje.bar(
        nombres, medias, width=0.42, color=tuple(COLORES_ALGORITMOS.values()),
        yerr=[datos["desviacion_estandar"] for datos in estadisticas],
        capsize=5,
    )
    eje.margins(y=0.15)
    eje.set_xlabel("Barras de error: una desviación estándar poblacional")
    eje.bar_label(barras, fmt="%.2f", padding=4)
    guardar_figura(figura, carpeta / "comparacion_aptitud_final.png")


def graficar_umbral(carpeta, semillas, umbrales, presupuesto, ejecuciones):
    """Muestra éxitos como puntos y fallos en una franja categórica."""
    figura, ejes = plt.subplots(
        len(umbrales), 1, figsize=(8.5, 6.4), sharex=True,
        layout="constrained",
    )
    posiciones = np.arange(len(semillas))
    altura_franja = presupuesto * 0.055
    for eje, umbral in zip(ejes, umbrales, strict=True):
        preparar_eje(eje, f"Umbral de {umbral} puntos", "Evaluaciones")
        eje.axhspan(-altura_franja, 0, color="#F2F3F5", zorder=0)
        eje.set_ylim(-altura_franja, presupuesto * 1.17)
        niveles = np.linspace(0, presupuesto, 6, dtype=int)[1:]
        eje.set_yticks([0, *niveles], ["No alcanzó", *niveles])
        colores = COLORES_ALGORITMOS.items()
        campo = f"evaluacion_umbral_{umbral}"
        for indice, (algoritmo, color) in enumerate(colores):
            desplazamiento = (indice - 0.5) * 0.29
            exitos_x = []
            exitos_y = []
            fallos_x = []
            for posicion, semilla in zip(posiciones, semillas):
                valor = ejecuciones[algoritmo, semilla][campo]
                if valor:
                    exitos_x.append(posicion + desplazamiento)
                    exitos_y.append(int(valor))
                else:
                    fallos_x.append(posicion + desplazamiento)
            eje.scatter(exitos_x, exitos_y, color=color, label=algoritmo, s=42)
            eje.scatter(
                fallos_x, np.zeros(len(fallos_x)), color=color,
                marker="x", s=48, linewidths=1.7,
            )
    ejes[0].legend(loc="upper left", frameon=False, ncols=2)
    ejes[-1].set_xticks(posiciones, semillas)
    ejes[-1].set_xlabel("Semilla del optimizador")
    guardar_figura(figura, carpeta / "evaluaciones_hasta_umbral.png")


def graficar_tiempos(carpeta, semillas, ejecuciones, resumen):
    """Presenta los tiempos individuales y la media de cada algoritmo."""
    figura, eje = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    preparar_eje(eje, "Tiempo real de optimización", "Segundos")
    posiciones = np.arange(len(semillas))
    for indice, (algoritmo, color) in enumerate(COLORES_ALGORITMOS.items()):
        tiempos = [
            float(ejecuciones[algoritmo, semilla]["segundos_optimizacion"])
            for semilla in semillas
        ]
        eje.bar(
            posiciones + (indice - 0.5) * 0.34, tiempos,
            width=0.34, color=color, alpha=0.78, label=algoritmo,
        )
        media = resumen[algoritmo]["segundos_optimizacion"]["media"]
        eje.axhline(
            media, linestyle="--", color=color, linewidth=1.6,
            label=f"Media {algoritmo} ({media:.2f} s)",
        )
    eje.set_xticks(posiciones, semillas)
    eje.set_xlabel("Semilla del optimizador")
    eje.margins(y=0.24)
    eje.legend(loc="upper left", frameon=False, ncols=2)
    guardar_figura(figura, carpeta / "comparacion_tiempo.png")


def graficar_exitos(carpeta, umbrales, resumen):
    """Compara el porcentaje y el número de corridas exitosas."""
    figura, eje = plt.subplots(figsize=(7, 4.6), layout="constrained")
    preparar_eje(eje, "Tasa de éxito por umbral", "Ejecuciones exitosas (%)")
    posiciones = np.arange(len(umbrales))
    for indice, (algoritmo, color) in enumerate(COLORES_ALGORITMOS.items()):
        datos = resumen[algoritmo]
        valores = [datos["umbrales"][str(umbral)] for umbral in umbrales]
        barras = eje.bar(
            posiciones + (indice - 0.5) * 0.34,
            [valor["porcentaje_exito"] for valor in valores],
            width=0.34, color=color, label=algoritmo,
        )
        etiquetas = [
            f"{valor['ejecuciones_exitosas']}/{datos['ejecuciones']}"
            for valor in valores
        ]
        eje.bar_label(barras, labels=etiquetas, padding=5)
    eje.set_xticks(posiciones, [str(umbral) for umbral in umbrales])
    eje.set_xlabel("Umbral de aptitud")
    eje.set_yticks([0, 20, 40, 60, 80, 100])
    eje.set_ylim(0, 124)
    eje.legend(loc="upper left", frameon=False, ncols=2)
    guardar_figura(figura, carpeta / "tasa_exito.png")


def generar_graficas_comparativas(carpeta):
    """Lee el protocolo y los resultados, y exporta seis PNG a 300 dpi."""
    ruta_configuracion = carpeta / "configuracion_experimental.json"
    configuracion = json.loads(ruta_configuracion.read_text(encoding="utf-8"))
    resumen = json.loads(
        (carpeta / "resumen_comparacion.json").read_text(encoding="utf-8")
    )["algoritmos"]
    filas = leer_csv(carpeta / "resultados_por_ejecucion.csv")
    ejecuciones = {
        (fila["algoritmo"], int(fila["semilla"])): fila for fila in filas
    }
    semillas = configuracion["semillas_ejecuciones"]
    umbrales = configuracion["umbrales_aptitud"]
    presupuesto = configuracion["evaluaciones_por_ejecucion"]
    convergencia = leer_csv(carpeta / "convergencia_promedio.csv")
    graficar_convergencia(carpeta, convergencia)
    graficar_finales(carpeta, semillas, ejecuciones, resumen)
    graficar_umbral(carpeta, semillas, umbrales, presupuesto, ejecuciones)
    graficar_tiempos(carpeta, semillas, ejecuciones, resumen)
    graficar_exitos(carpeta, umbrales, resumen)
