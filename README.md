# Flappy Bird IA

## Fase 1 · Simulación y red neuronal

Simulación por pasos, red neuronal 4-4-1 y evaluación de una red inicializada al
azar. La fase 1 usa Python 3.14 y NumPy.

### Ejecución en PowerShell

Desde la raíz del proyecto, usa el intérprete del entorno virtual `.venv`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
.\.venv\Scripts\python.exe demostracion_fase1.py
```

La demostración imprime las métricas de cada una de las tres partidas y la
aptitud promedio. Usa la semilla 42 para inicializar los 25 parámetros con una
distribución uniforme en `[-1, 1]`. El intervalo describe la inicialización.

### Archivos

| Archivo | Responsabilidad |
| --- | --- |
| `entorno_flappy_bird.py` | Simula movimiento, tuberías, colisiones, puntuación y terminación. Expone `reiniciar`, `obtener_estado` y `ejecutar_paso`. |
| `red_neuronal.py` | Desempaqueta los parámetros y calcula la salida de la RNA por propagación hacia adelante. |
| `funcion_aptitud.py` | Traduce las salidas a acciones y devuelve `(aptitud_promedio, metricas_partidas)` para las semillas recibidas. |
| `demostracion_fase1.py` | Genera un vector reproducible y muestra su desempeño en consola. |
| `pruebas/test_fase1.py` | Contiene nueve pruebas `unittest`, incluido un controlador manual de diagnóstico para verificar la jugabilidad. |

### Entorno y entradas de la red

| Parámetro | Valor |
| --- | --- |
| Ancho y alto del entorno | 480 × 480 |
| Posición horizontal del pájaro | 90 |
| Semitamaño de la caja de colisión | 12 |
| Gravedad por paso | 0.45 |
| Velocidad de aleteo antes de aplicar gravedad | −6.5 |
| Velocidad máxima de caída | 8.5 |
| Velocidad y ancho de las tuberías | 3.5 y 60 |
| Alto del hueco y separación entre bordes delanteros | 180 y 220 |
| Posición inicial de la primera tubería | 300 |
| Intervalo uniforme del centro del hueco | `[140, 340)` |
| Pasos por segundo simulado y límite por partida | 60 y 5000 |

Las tuberías se desplazan a la izquierda. La coordenada vertical crece hacia
abajo y el aleteo fija la velocidad vertical antes de aplicar la gravedad. La
caja de colisión de 24 × 24 permite verificar el contacto con los límites del
entorno y con los obstáculos mediante comparaciones de sus bordes. Una tubería
puntúa una vez que su borde trasero queda por completo a la izquierda de la
caja del pájaro, siempre que ese paso se complete sin colisión.

La red recibe estas cuatro entradas en orden. Cada división usa una escala
fija para expresar altura, velocidad y distancias con magnitudes comparables.

| Entrada | Significado |
| --- | --- |
| `altura_pajaro / 480` | Posición vertical del pájaro. |
| `velocidad_vertical / 8.5` | Velocidad vertical con signo. |
| `(posicion_horizontal_tuberia - 90) / 480` | Distancia horizontal con signo al borde delantero de la tubería objetivo. |
| `(altura_pajaro - centro_hueco) / 480` | Diferencia de altura respecto al centro del hueco. |

La tubería permanece como objetivo hasta superarla por completo. Por eso la
distancia horizontal puede ser negativa mientras el pájaro aún cruza el hueco.

### Propagación y aptitud

El vector almacena 25 parámetros en orden fijo. Cada fila de la matriz de
pesos de entrada corresponde a una neurona oculta.

| Índices desde cero | Parámetros |
| --- | --- |
| 0–15 | Pesos de entrada a la capa oculta en una matriz de 4 × 4. |
| 16–19 | Sesgos de las cuatro neuronas ocultas. |
| 20–23 | Pesos de la capa oculta a la salida. |
| 24 | Sesgo de salida. |

Las cuatro neuronas ocultas usan tangente hiperbólica para combinar las
entradas de forma no lineal. La neurona de salida aplica una sigmoide a su suma
ponderada con sesgo, limitada a `[-60, 60]` para evitar desbordamientos al
calcular la exponencial. Con salida mayor o igual que `0.5`, el agente aletea.
La red copia el vector recibido y conserva sus parámetros durante la partida.

La aptitud por partida es `D + 100 × O`, donde `D` representa los fotogramas
sobrevividos y `O` las tuberías superadas. Cada tubería aporta el equivalente a
100 fotogramas para recompensar explícitamente el avance. El contador
`pasos_ejecutados` incluye el posible paso fatal y aplica el límite de la
partida. `fotogramas_sobrevividos` aumenta únicamente en pasos sin colisión.
`segundos_supervivencia` divide este último contador entre 60 y expresa tiempo
simulado. `motivo_terminacion` registra `colision` o `limite`.

Cada reinicio crea un generador independiente para reproducir la secuencia de
tuberías de la semilla indicada. Las tres semillas de entrenamiento (`101`,
`202`, `303`) permiten comparar candidatos en los mismos escenarios. Las
semillas `2001` a `2010` están reservadas para la evaluación final. El
controlador manual solo se ejecuta en las pruebas con semillas de entrenamiento
y sirve para comprobar que el entorno permite completar los 5000 pasos.

### Recursos gráficos previstos

Las carpetas contienen `.gitkeep` para poder versionarlas. Estos son los
nombres previstos para los archivos de la demostración visual.

- `recursos/imagenes/`: `fondo.png`, `suelo.png`.
- `recursos/sprites/`: `pajaro_alas_arriba.png`, `pajaro_alas_centro.png`,
  `pajaro_alas_abajo.png`, `tuberia_superior.png`, `tuberia_inferior.png`.

## Fase 2 · Algoritmo genético

Cada individuo contiene los 25 pesos y sesgos de una RNA. El algoritmo
inicializa una población aleatoria y la evalúa con `evaluar_solucion` en las
semillas 101, 202 y 303. La aptitud de cada individuo es el promedio de
`D + 100 × O` de sus tres partidas.

Para crear la siguiente población, se copia el mejor individuo. Cada
descendiente toma dos padres seleccionados en torneos independientes. Dentro
de cada torneo, se sortean índices distintos y gana el de mayor aptitud.
Si ocurre cruzamiento, un único `alfa` uniforme en `[0, 1]` mezcla todos los
genes según `hijo = alfa × primer_padre + (1 − alfa) × segundo_padre`.
Cuando se omite el cruzamiento se copia el primer padre. Después, se sortea
por separado la mutación de cada gen del descendiente. Los genes mutados
reciben ruido gaussiano. El intervalo `[-1, 1]` solo se aplica al inicializar
la población. La mutación puede llevar los parámetros fuera de ese intervalo.

| Parámetro | Valor predeterminado | Motivo |
| --- | --- | --- |
| Población | 30 individuos | Permite comparar candidatos en cada ronda con un presupuesto fijo. |
| Generaciones evolutivas | 30 | Cumple el mínimo de la actividad. El argumento `--generaciones` permite configurar 50. |
| Genes por individuo | 25 | Se reutiliza `PerceptronMulticapa.NUMERO_PARAMETROS`. |
| Tamaño del torneo | 3 | Favorece a individuos aptos dentro de muestras pequeñas de la población. |
| Probabilidad de cruzamiento | 0.8 | Combina padres en la mayoría de los descendientes. |
| Probabilidad de mutación por gen | 0.1 | Perturba en promedio 2.5 genes por descendiente. |
| Ruido de mutación | Media 0, desviación 0.3 | Introduce cambios en ambas direcciones en la escala de los parámetros iniciales. |
| Elitismo | Un individuo | Conserva exactamente el mejor vector actual al formar la nueva población. |
| Semilla del algoritmo | 42 | Hace reproducibles las decisiones del algoritmo con un generador independiente del entorno. |

### Ejecución en PowerShell

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
.\.venv\Scripts\python.exe entrenar_agente.py --generaciones 30 --semilla 42
```

La generación 0 corresponde a la población inicial. Las generaciones 1 a 30
son rondas evolutivas completas. Cada ronda vuelve a evaluar los 30
individuos, incluido el élite, para un total de `31 × 30 = 930` evaluaciones
y `930 × 3 = 2790` partidas de optimización. La corrida siempre completa
las rondas solicitadas.

### Archivos generados

Cada corrida crea una subcarpeta única
`resultados/entrenamiento/semilla_<semilla>_generaciones_<cantidad>_<sufijo>/`.

| Archivo | Contenido |
| --- | --- |
| `historial_generaciones.csv` | Un registro por población evaluada, con su mejor aptitud, promedio, mejor histórica y evaluaciones acumuladas. Una corrida de 30 rondas tiene 31 registros más el encabezado. |
| `mejor_solucion.json` | Arquitectura, vector, orden de los parámetros, aptitud, generación de descubrimiento y semillas. El campo `vector_parametros` se puede pasar a `PerceptronMulticapa`. |
| `resumen_entrenamiento.json` | Configuración, mejores aptitudes y promedios inicial y final, tiempo real medido con `perf_counter`, presupuesto de optimización, métricas originales por semilla y primer caso en que un individuo alcanza el límite en las tres partidas. |

Al guardar la solución, el programa carga el vector desde el JSON y comprueba
que reproduce las métricas. Esa evaluación adicional de tres partidas se
registra por separado y queda fuera del tiempo y presupuesto de optimización.

La mejor aptitud histórica solo sube cuando aparece una mejora estricta.
En caso de empate se conserva la primera generación donde se encontró el
valor. El promedio de la población puede bajar aunque el élite se conserve.
Con tuberías equiespaciadas y velocidad horizontal fija, las redes que llegan
al paso 5000 en las tres semillas superan 79 tuberías en cada una. En ese
punto todas obtienen 12 900 de aptitud y el historial deja de distinguir su
desempeño. Las diez semillas reservadas se mantienen para la fase de evaluación.

## Fase 3 · Evaluación y gráficas

El entrenamiento eligió el vector optimizado usando las semillas 101, 202 y
303. Esta evaluación mide dos redes con parámetros fijos en diez escenarios
inéditos, del 2001 al 2010. La RNA aleatoria conserva el mismo vector de la
demostración de la fase 1, generado con semilla 42. La optimizada se carga
desde `mejor_solucion.json`. Ambas usan las mismas diez semillas, la misma
física y el límite de 5000 pasos.

### Ejecución en PowerShell

La corrida principal es `semilla_42_generaciones_30_ewwwvbhx`. Después de
ejecutar la evaluación, usa la ruta que imprime el programa como
`--ruta-evaluacion`. El ejemplo de graficación usa la evaluación guardada
para esta fase.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
$rutaEntrenamiento = "resultados/entrenamiento/semilla_42_generaciones_30_ewwwvbhx"
.\.venv\Scripts\python.exe evaluar_agente.py --ruta-entrenamiento "$rutaEntrenamiento"
$rutaEvaluacion = "resultados/evaluacion/semilla_42_generaciones_30_ewwwvbhx_f98513f9c4c1"
.\.venv\Scripts\python.exe generar_graficas.py --ruta-entrenamiento "$rutaEntrenamiento" --ruta-evaluacion "$rutaEvaluacion"
```

### Archivos y lectura de resultados

Cada evaluación genera una subcarpeta única en `resultados/evaluacion/`
vinculada a su entrenamiento. `metricas_por_partida.csv` tiene 20 filas de
datos, una por combinación de configuración y semilla.
`resumen_evaluacion.csv` tiene ocho filas, una por configuración y métrica.
`resumen_evaluacion.json` registra el origen de la solución, la arquitectura,
el vector aleatorio, las semillas, las estadísticas y los conteos y
porcentajes de partidas completadas. Una partida se considera completada
cuando su motivo de terminación es `limite`.

Para cada configuración, la media suma los diez valores y divide entre diez.
La desviación estándar poblacional es la raíz cuadrada del promedio de los
cuadrados de las diferencias respecto a la media. Se calcula con
`np.std(valores, ddof=0)` y describe la dispersión entre las partidas
observadas. Los segundos de supervivencia son tiempo simulado.

`generar_graficas.py` verifica que las rutas correspondan al mismo
experimento. Lee los archivos guardados y crea una subcarpeta única en
`resultados/graficas/`. Las cinco figuras se exportan en PNG de 300 dpi
con el backend Agg.

| Gráfica | Cómo interpretarla |
| --- | --- |
| `mejor_aptitud.png` | Muestra el mejor de cada generación y el mejor histórico desde la generación 0. Las curvas se superponen en esta corrida porque el elitismo conserva al mejor individuo y su aptitud se reproduce. |
| `aptitud_promedio.png` | Muestra el promedio de cada población, incluidas las fluctuaciones entre generaciones. |
| `convergencia_algoritmo_genetico.png` | Compara el mejor histórico con el promedio y marca la generación de descubrimiento guardada en el JSON de entrenamiento. |
| `comparacion_antes_despues.png` | Compara las medias en cuatro paneles con escalas independientes. Las barras de error representan una desviación estándar poblacional. |
| `aptitud_por_semilla.png` | Compara las aptitudes de ambas redes en cada una de las diez semillas de prueba. |

En la evaluación principal, la RNA aleatoria completó 0 de 10 partidas y la
optimizada completó las 10 con 12 900 puntos en cada una. Esto aporta evidencia
de generalización en los diez escenarios evaluados. El límite de 5000 pasos
impide medir diferencias de supervivencia por encima de ese horizonte.
El alcance del resultado se limita a una RNA aleatoria, una RNA optimizada y
estas diez semillas. Las mediciones son idénticas dentro de cada
configuración. En los segundos simulados, los archivos conservan el residuo
de punto flotante de NumPy en la desviación estándar. El desempeño en otros
escenarios queda por medir.
