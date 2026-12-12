"""Ejecuta el protocolo emparejado de comparación de GA y PSO."""

import csv
import json
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

import numpy as np

from algoritmo_genetico import AlgoritmoGenetico
from enjambre_particulas import EnjambreParticulas
from evaluar_agente import ARQUITECTURA, cargar_solucion
from funcion_aptitud import SEMILLAS_ENTRENAMIENTO, evaluar_solucion
from red_neuronal import PerceptronMulticapa
from registro_optimizacion import UMBRALES_APTITUD

CARPETA_COMPARACION = (
    Path(__file__).resolve().parent / "resultados" / "comparacion"
)
SEMILLAS_EJECUCIONES = (42, 43, 44, 45, 46)
TAMANO_POBLACION = 30
RONDAS_EVOLUTIVAS = 30
CAMPOS_HISTORIAL = (
    "mejor_aptitud", "aptitud_promedio", "mejor_aptitud_historica",
    "evaluaciones_acumuladas",
)


def crear_algoritmos(semilla):
    """Crea instancias independientes bajo el mismo presupuesto."""
    return {
        "GA": AlgoritmoGenetico(
            tamano_poblacion=TAMANO_POBLACION,
            generaciones=RONDAS_EVOLUTIVAS, semilla=semilla,
        ),
        "PSO": EnjambreParticulas(
            tamano_enjambre=TAMANO_POBLACION,
            iteraciones=RONDAS_EVOLUTIVAS, semilla=semilla,
        ),
    }


def escribir_csv(ruta, filas, columnas):
    """Escribe un archivo nuevo y representa None con una celda vacía."""
    with ruta.open("x", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def escribir_json(ruta, datos):
    """Escribe los valores originales de cada registro sin redondearlos."""
    with ruta.open("x", encoding="utf-8") as archivo:
        json.dump(
            datos, archivo, ensure_ascii=False, indent=2, allow_nan=False
        )
        archivo.write("\n")


def guardar_configuracion(carpeta, presupuesto):
    """Registra el protocolo y el orden de las diez corridas."""
    algoritmos = crear_algoritmos(SEMILLAS_EJECUCIONES[0])
    genetico = algoritmos["GA"]
    enjambre = algoritmos["PSO"]
    orden = [
        {"semilla": semilla, "algoritmos": list(orden_del_par(indice))}
        for indice, semilla in enumerate(SEMILLAS_EJECUCIONES)
    ]
    escribir_json(carpeta / "configuracion_experimental.json", {
        "arquitectura": ARQUITECTURA,
        "numero_parametros": PerceptronMulticapa.NUMERO_PARAMETROS,
        "semillas_entrenamiento": SEMILLAS_ENTRENAMIENTO,
        "semillas_ejecuciones": SEMILLAS_EJECUCIONES,
        "tamano_poblacion_o_enjambre": TAMANO_POBLACION,
        "rondas_evolutivas": RONDAS_EVOLUTIVAS,
        "evaluaciones_por_ejecucion": presupuesto,
        "partidas_por_evaluacion": len(SEMILLAS_ENTRENAMIENTO),
        "umbrales_aptitud": UMBRALES_APTITUD,
        "orden_ejecucion_secuencial": orden,
        "intervalo_posiciones_iniciales": [-1, 1],
        "hiperparametros_ga": {
            "tamano_torneo": genetico.tamano_torneo,
            "probabilidad_cruzamiento": genetico.probabilidad_cruzamiento,
            "probabilidad_mutacion": genetico.probabilidad_mutacion,
            "desviacion_mutacion": genetico.desviacion_mutacion,
            "cantidad_elites": 1,
        },
        "hiperparametros_pso": {
            "inercia": enjambre.inercia,
            "coeficiente_cognitivo": enjambre.coeficiente_cognitivo,
            "coeficiente_social": enjambre.coeficiente_social,
            "intervalo_velocidades_iniciales": [-0.1, 0.1],
        },
        "medicion_tiempo": "perf_counter durante ejecutar()",
        "sistema": platform.platform(),
        "version_python": platform.python_version(),
        "version_numpy": np.__version__,
    })


def orden_del_par(indice):
    """Alterna la metaheurística que se ejecuta primero en cada par."""
    return ("GA", "PSO") if indice % 2 == 0 else ("PSO", "GA")


def guardar_ejecucion(carpeta, nombre, semilla, resultado, segundos):
    """Guarda los datos de una corrida y verifica su solución desde el JSON."""
    ronda = "generacion" if nombre == "GA" else "iteracion"
    plural = "generaciones" if nombre == "GA" else "iteraciones"
    clave_vectores = f"mejores_individuos_por_{ronda}"
    destino = carpeta / nombre / f"semilla_{semilla}"
    destino.mkdir(parents=True)
    historial = resultado["historial"]
    escribir_csv(
        destino / f"historial_{plural}.csv", historial,
        (ronda, *CAMPOS_HISTORIAL),
    )
    escribir_json(destino / f"{clave_vectores}.json", [
        {
            **registro,
            "vector_parametros": registro["vector_parametros"].tolist(),
        }
        for registro in resultado[clave_vectores]
    ])

    solucion = {
        "arquitectura": ARQUITECTURA,
        "vector_parametros": resultado["mejor_vector"].tolist(),
        "orden_parametros": {
            "0:16": "Pesos de entrada a capa oculta, una fila por neurona",
            "16:20": "Sesgos de la capa oculta",
            "20:24": "Pesos de capa oculta a salida",
            "24": "Sesgo de salida",
        },
        "mejor_aptitud": historial[-1]["mejor_aptitud_historica"],
        f"{ronda}_descubrimiento": resultado[f"{ronda}_descubrimiento"],
        "semilla_algoritmo": semilla,
        "semillas_entrenamiento": SEMILLAS_ENTRENAMIENTO,
        "metaheuristica": nombre,
    }
    ruta_solucion = destino / "mejor_solucion.json"
    escribir_json(ruta_solucion, solucion)
    solucion_guardada = cargar_solucion(destino)
    aptitud_verificada, partidas_verificacion = evaluar_solucion(
        solucion_guardada["vector_parametros"], SEMILLAS_ENTRENAMIENTO
    )
    if (
        aptitud_verificada != solucion["mejor_aptitud"]
        or partidas_verificacion != resultado["metricas_mejor_solucion"]
    ):
        raise RuntimeError(f"No se reproduce {nombre}, semilla {semilla}.")

    umbrales = resultado["evaluaciones_hasta_umbral"]
    fila = {
        "algoritmo": nombre,
        "semilla": semilla,
        "mejor_aptitud_inicial": historial[0]["mejor_aptitud"],
        "aptitud_promedio_inicial": historial[0]["aptitud_promedio"],
        "mejor_aptitud_historica_final": solucion["mejor_aptitud"],
        "aptitud_promedio_final": historial[-1]["aptitud_promedio"],
        "tipo_ronda": ronda,
        "ronda_descubrimiento": resultado[f"{ronda}_descubrimiento"],
        "evaluaciones_totales": resultado["evaluaciones_totales"],
        "partidas_totales": resultado["partidas_totales"],
        "segundos_optimizacion": segundos,
        "evaluacion_umbral_1000": umbrales[1000],
        "evaluacion_umbral_12900": umbrales[12900],
        "alcanzo_maximo": umbrales[12900] is not None,
        "evaluaciones_verificacion": 1,
        "partidas_verificacion": len(partidas_verificacion),
        "ruta_mejor_solucion": ruta_solucion.relative_to(carpeta).as_posix(),
    }
    resumen = {
        **fila,
        "evaluacion_descubrimiento": resultado.get(
            "evaluacion_descubrimiento"
        ),
        "primer_limite_en_todas_las_semillas": (
            resultado["primer_limite_en_todas_las_semillas"]
        ),
        "mejor_vector": solucion_guardada["vector_parametros"],
        "aptitud_verificada": aptitud_verificada,
        "metricas_mejor_solucion": resultado["metricas_mejor_solucion"],
    }
    escribir_json(destino / "resumen_ejecucion.json", resumen)
    return fila


def resumir_valores(valores):
    """Devuelve estadísticas poblacionales o valores ausentes."""
    if not valores:
        return {"media": None, "desviacion_estandar": None}
    return {
        "media": float(np.mean(valores)),
        "desviacion_estandar": float(np.std(valores, ddof=0)),
    }


def resumir_algoritmo(filas):
    """Agrega finales, tiempos y evaluaciones de los éxitos por umbral."""
    finales = [fila["mejor_aptitud_historica_final"] for fila in filas]
    umbrales = {}
    for umbral in UMBRALES_APTITUD:
        campo = f"evaluacion_umbral_{umbral}"
        exitos = [fila[campo] for fila in filas if fila[campo] is not None]
        umbrales[str(umbral)] = {
            "ejecuciones_exitosas": len(exitos),
            "porcentaje_exito": 100 * len(exitos) / len(filas),
            **resumir_valores(exitos),
        }
    return {
        "ejecuciones": len(filas),
        "mejor_aptitud": max(finales),
        "mejores_aptitudes_finales": resumir_valores(finales),
        "aptitudes_promedio_finales": resumir_valores([
            fila["aptitud_promedio_final"] for fila in filas
        ]),
        "segundos_optimizacion": resumir_valores([
            fila["segundos_optimizacion"] for fila in filas
        ]),
        "umbrales": umbrales,
    }


def resumir_convergencia(nombre, historiales):
    """Calcula media y dispersión para cada presupuesto acumulado."""
    return [
        {
            "algoritmo": nombre,
            "evaluaciones_acumuladas": registros[0]["evaluaciones_acumuladas"],
            **resumir_valores([
                registro["mejor_aptitud_historica"] for registro in registros
            ]),
        }
        for registros in zip(*historiales, strict=True)
    ]


def guardar_comparacion(carpeta, filas, historiales):
    """Consolida las diez corridas en archivos de consulta y graficación."""
    escribir_csv(
        carpeta / "resultados_por_ejecucion.csv", filas, tuple(filas[0])
    )
    estadisticas = {}
    convergencia = []
    resumen_csv = []
    for nombre in ("GA", "PSO"):
        resumen = resumir_algoritmo([
            fila for fila in filas if fila["algoritmo"] == nombre
        ])
        estadisticas[nombre] = resumen
        convergencia.extend(resumir_convergencia(nombre, historiales[nombre]))
        resumen_csv.append({
            "algoritmo": nombre, "metrica": "mejor_aptitud",
            "valor": resumen["mejor_aptitud"],
        })
        for metrica in (
            "mejores_aptitudes_finales", "aptitudes_promedio_finales",
            "segundos_optimizacion",
        ):
            resumen_csv.append({
                "algoritmo": nombre, "metrica": metrica, **resumen[metrica],
            })
        for umbral, datos in resumen["umbrales"].items():
            resumen_csv.append({
                "algoritmo": nombre, "metrica": "evaluaciones_hasta_umbral",
                "umbral": umbral, **datos,
            })
    escribir_csv(
        carpeta / "resumen_comparacion.csv", resumen_csv,
        ("algoritmo", "metrica", "umbral", "valor", "media",
         "desviacion_estandar", "ejecuciones_exitosas", "porcentaje_exito"),
    )
    escribir_csv(
        carpeta / "convergencia_promedio.csv", convergencia,
        ("algoritmo", "evaluaciones_acumuladas", "media",
         "desviacion_estandar"),
    )
    escribir_json(carpeta / "resumen_comparacion.json", {
        "desviacion_estandar": {"convencion": "poblacional", "ddof": 0},
        "algoritmos": estadisticas,
        "totales": {
            campo: sum(fila[campo] for fila in filas)
            for campo in (
                "evaluaciones_totales", "partidas_totales",
                "evaluaciones_verificacion", "partidas_verificacion",
            )
        },
    })


def ejecutar_comparacion():
    """Ejecuta cinco pares secuenciales y guarda la comparación completa."""
    carpeta = CARPETA_COMPARACION / f"ga_pso_{uuid4().hex[:12]}"
    carpeta.mkdir(parents=True)
    print(f"Resultados: {carpeta}", flush=True)
    presupuesto = TAMANO_POBLACION * (RONDAS_EVOLUTIVAS + 1)
    puntos = list(range(TAMANO_POBLACION, presupuesto + 1, TAMANO_POBLACION))
    guardar_configuracion(carpeta, presupuesto)
    filas = []
    historiales = {"GA": [], "PSO": []}
    for indice, semilla in enumerate(SEMILLAS_EJECUCIONES):
        algoritmos = crear_algoritmos(semilla)
        # Ambos métodos ejecutar() reinician el generador antes de optimizar.
        poblacion = algoritmos["GA"].inicializar_poblacion()
        posiciones, _ = algoritmos["PSO"].inicializar_enjambre()
        if not np.array_equal(poblacion, posiciones):
            raise RuntimeError(f"Inicio desigual con semilla {semilla}.")
        for nombre in orden_del_par(indice):
            print(f"Inicia {nombre}, semilla {semilla}.", flush=True)
            inicio = perf_counter()
            resultado = algoritmos[nombre].ejecutar()
            segundos = perf_counter() - inicio
            historial = resultado["historial"]
            partidas_esperadas = presupuesto * len(SEMILLAS_ENTRENAMIENTO)
            evaluaciones = [
                fila["evaluaciones_acumuladas"] for fila in historial
            ]
            if (
                resultado["evaluaciones_totales"] != presupuesto
                or resultado["partidas_totales"] != partidas_esperadas
                or evaluaciones != puntos
            ):
                raise RuntimeError(f"Presupuesto inválido: {nombre} {semilla}")
            print(
                f"Finaliza {nombre}, semilla {semilla}, "
                f"aptitud {historial[-1]['mejor_aptitud_historica']:.2f}, "
                f"{segundos:.3f} s.", flush=True,
            )
            filas.append(guardar_ejecucion(
                carpeta, nombre, semilla, resultado, segundos
            ))
            historiales[nombre].append(historial)
    guardar_comparacion(carpeta, filas, historiales)
    return carpeta


if __name__ == "__main__":
    ruta_comparacion = ejecutar_comparacion()
    from graficar_comparacion import generar_graficas_comparativas

    generar_graficas_comparativas(ruta_comparacion)
    print(f"Comparación y gráficas guardadas en {ruta_comparacion}.")
