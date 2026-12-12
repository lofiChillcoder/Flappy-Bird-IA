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

## Fase 4 · Demostración visual

Usa el entorno virtual `.venv` del proyecto con `pygame-ce`, que se importa
como `pygame`. Para preparar un entorno nuevo, instala las dependencias
existentes con `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

### Ejecución en PowerShell

```powershell
.\.venv\Scripts\python.exe demostracion_visual.py
.\.venv\Scripts\python.exe demostracion_visual.py --modo manual --semilla 2001
.\.venv\Scripts\python.exe demostracion_visual.py --modo aleatoria --semilla 2001
.\.venv\Scripts\python.exe demostracion_visual.py --modo optimizada --semilla 2001 --ruta-entrenamiento "resultados/entrenamiento/semilla_42_generaciones_30_ewwwvbhx"
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
```

La demostración abre por defecto la RNA optimizada de la corrida principal
con la semilla de entorno 2001. El modo manual funciona sin el JSON. La RNA
aleatoria usa la inicialización reproducible de semilla 42 de las fases
anteriores. Los recursos se resuelven desde la ubicación de
`demostracion_visual.py`. Las rutas de entrenamiento con espacios se
pueden pasar entre comillas.

### Controles

| Tecla | Acción |
| --- | --- |
| 1 | Cambia a control manual. El primer aleteo inicia la partida. |
| 2 | Cambia a la RNA aleatoria. |
| 3 | Cambia a la RNA optimizada. |
| ESPACIO | Aletea una vez por pulsación en modo manual. |
| R | Reinicia el modo actual. |
| P | Pausa o reanuda la partida. |
| F1 | Muestra u oculta las cajas de colisión. |
| ESC | Cierra la aplicación. |

El reinicio y el cambio entre los tres modos de partida libre conservan la
semilla seleccionada. La partida permanece en pantalla cuando termina.
El panel distingue una colisión del límite alcanzado.

### Recursos gráficos

| Carpeta | Archivos |
| --- | --- |
| `recursos/imagenes/` | `fondo.png`, `suelo.png` |
| `recursos/sprites/` | `tuberia.png`, `pajaro_fotograma_1.png`, `pajaro_fotograma_2.png`, `pajaro_fotograma_3.png` |

Los seis PNG son los recursos originales renombrados. El sprite de tubería
se escala a 60 píxeles de ancho y se voltea en memoria para obtener la
orientación superior. Los tres fotogramas del pájaro se escalan
proporcionalmente dentro de su caja de 24 × 24. La procedencia, autoría y
licencia de los PNG quedan pendientes. El repositorio local y los
metadatos de los archivos carecen de una atribución o licencia verificable.
La usuaria debe proporcionar la procedencia de los recursos.

### Simulación y métricas

La ventana de 800 × 600 contiene un tablero físico de 480 × 480, una franja
decorativa de suelo, el panel de información y los controles. El reloj
acumula tiempo para ejecutar 60 pasos lógicos por segundo. Cada paso pasa
una acción a `EntornoFlappyBird`. El dibujo usa el estado del entorno y la
pausa descarta el tiempo acumulado para que el juego no avance al reanudar.

El panel registra la semilla, las tuberías, los fotogramas sobrevividos y
los pasos ejecutados, incluido el posible paso fatal. Los segundos
simulados resultan de dividir los fotogramas sobrevividos entre 60.
La aptitud suma 100 puntos por cada tubería superada a esos fotogramas.
En los modos de RNA aleatoria y optimizada, las cuatro entradas, la salida y
la acción mostradas son las usadas en el último paso ejecutado. El panel
redondea para mostrar los valores. El cálculo conserva la precisión de la red.

Con la semilla 2001, la actualización visual reproduce los 37 fotogramas
y 38 pasos de la RNA aleatoria, y los 5000 pasos y 79 tuberías de la
optimizada. El horizonte de 5000 pasos sigue limitando la comparación
de agentes que completan la partida. La suite usa el controlador dummy de
SDL para que las comprobaciones automatizadas no abran ventanas.

## Fase 4.1 · Evolución del aprendizaje

Cada entrenamiento nuevo guarda `mejores_individuos_por_generacion.json`
junto al CSV habitual. Contiene el vector real del mejor individuo y las
métricas de cada generación, incluida la generación 0. Cada vector se copia
antes de construir la población siguiente.

```powershell
.\.venv\Scripts\python.exe entrenar_agente.py --generaciones 30 --semilla 42
$rutaEvolucion = "resultados/entrenamiento/semilla_42_generaciones_30_dcpbfdsv"
.\.venv\Scripts\python.exe demostracion_visual.py --modo evolucion --ruta-entrenamiento "$rutaEvolucion" --generacion-inicial 0 --velocidad 8
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
```

Para reproducir otra corrida, usa la carpeta nueva que imprime el
entrenamiento. Con 30 generaciones evolutivas, deben existir 31 registros.
La ejecución `semilla_42_generaciones_30_dcpbfdsv` reprodujo byte por byte
el historial CSV y la mejor solución de `semilla_42_generaciones_30_ewwwvbhx`.

### Controles de evolución

| Tecla | Acción |
| --- | --- |
| 4 | Entra al modo Evolución del aprendizaje. |
| ← / → | Selecciona la generación anterior o siguiente. |
| Inicio / Fin | Selecciona la generación 0 o la última. |
| A | Activa o desactiva la reproducción automática. |

Con la reproducción automática activada, cada partida termina, su resultado
queda visible durante 0.7 segundos y después comienza la siguiente.
La reproducción se detiene en la última generación. `P` pausa tanto la
partida como el avance automático. `R` reinicia la generación visible,
`F1` alterna las cajas y `ESC` cierra la ventana.

Cada cambio de generación reinicia el mismo entorno con la misma semilla.
Evolución usa por defecto la semilla de entrenamiento 101. Los modos de
partida libre mantienen su semilla predeterminada 2001. Si se indica
`--semilla`, se usa ese valor en todos los modos. Al omitir
`--ruta-entrenamiento`, evolución usa la corrida reproducida y el modo
optimizado conserva la corrida principal. Las ejecuciones antiguas sin
archivo generacional siguen siendo válidas para los tres modos anteriores.
`--velocidad` afecta únicamente a evolución. Al aumentarla, el programa
ejecuta más pasos por segundo real y calcula una acción de la RNA para cada
paso. El límite y el tiempo simulado de la partida conservan su significado.

### Cómo interpretar la reproducción

El entrenamiento busca los pesos y sesgos. La ventana carga el vector
guardado de la generación seleccionada y lo mantiene fijo durante la
partida. En cada paso la RNA usa esos parámetros para transformar las
entradas del entorno en una acción.

El promedio de la población resume la aptitud de todos los individuos,
cada uno evaluado en las tres semillas de entrenamiento. La mejor aptitud
de generación usa solo al individuo ganador y también promedia sus tres
partidas. La aptitud de la partida visual corresponde al individuo mostrado
en un solo escenario. Puede diferir de su aptitud de entrenamiento.

La barra indica la posición dentro del historial. La gráfica traza la
mejor aptitud hasta la generación seleccionada. El elitismo permite mantener
el mejor vector si sus descendientes no lo superan, así que pueden aparecer
varias generaciones con el mismo máximo. En la corrida reproducida, el
mejor valor llegó a 12 900 en la generación 17 y se mantuvo hasta la 30.

## Fase 5 · Enjambre de partículas y comparación

En PSO, la posición de cada partícula es un vector de 25 pesos y sesgos.
La velocidad representa el cambio de ese vector en una iteración. La
partícula guarda una copia de su mejor posición personal y el enjambre
guarda una copia de la mejor posición global. Ambas memorias se actualizan
solo cuando la aptitud mejora estrictamente. Así, los empates conservan la
primera solución encontrada.

Para cada dimensión se aplica la ecuación siguiente con dos sorteos
uniformes e independientes en [0, 1].

```text
velocidad_nueva = 0.7 × velocidad
                + 1.5 × r1 × (mejor_posicion_personal − posicion)
                + 1.5 × r2 × (mejor_posicion_global − posicion)
posicion_nueva = posicion + velocidad_nueva
```

La inercia conserva parte del movimiento previo. El término cognitivo
atrae hacia la mejor experiencia propia y el social hacia la mejor
experiencia del grupo. Los coeficientes siguen los valores sugeridos por
la especificación y se fijaron antes del experimento. Todas las partículas
usan la misma memoria global de la iteración anterior. Primero se generan
las posiciones uniformes en [−1, 1] y después las velocidades uniformes en
[−0.1, 0.1]. Esos intervalos aplican a la inicialización. Durante la búsqueda
las posiciones y velocidades pueden excederlos, con validación de finitud.

### Protocolo experimental

Se realizan cinco corridas nuevas por algoritmo, emparejadas por semilla
del optimizador (42, 43, 44, 45 y 46). Dentro de cada par, GA y PSO parten
de la misma matriz de vectores iniciales. El programa comprueba esa
igualdad antes de cronometrar. Las corridas son secuenciales y alternan
cuál algoritmo se ejecuta primero en cada par.

Los dos algoritmos evalúan 30 candidatos al inicio y 30 en cada una de
las 30 rondas evolutivas. El GA reevalúa a su élite. Cada candidato se
evalúa en las mismas tres semillas de entrenamiento (101, 202 y 303).
Eso da 930 evaluaciones y 2790 partidas por corrida, o 9300 evaluaciones y
27 900 partidas en total. Al guardar cada mejor solución, se comprueba
su aptitud con una evaluación adicional de tres partidas. Esas
verificaciones quedan fuera del presupuesto y del cronómetro.

El tiempo de optimización se mide con `perf_counter` e incluye
inicialización, evaluación y búsqueda. El programa imprime el progreso
entre corridas. La escritura de resultados y la graficación se hacen
fuera de la región medida.

### Comandos y archivos

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
.\.venv\Scripts\python.exe comparar_metaheuristicas.py
```

Cada comparación crea una carpeta única en `resultados/comparacion/`.
`configuracion_experimental.json` guarda el protocolo. Las subcarpetas
`GA/semilla_<n>/` y `PSO/semilla_<n>/` contienen el historial, el
resumen, la mejor solución y los vectores guardados por ronda. El archivo
generacional de GA guarda el mejor individuo de cada población. El
archivo de PSO guarda la mejor posición global disponible en cada
iteración, incluida la inicial.

`resultados_por_ejecucion.csv` reúne las métricas individuales y enlaza
los JSON de las soluciones. `resumen_comparacion.csv` y
`resumen_comparacion.json` reúnen las estadísticas de las cinco corridas
por algoritmo. `convergencia_promedio.csv` reúne las medias y desviaciones
en los 31 puntos de evaluación, desde 30 hasta 930.

### Lectura de las métricas y figuras

El umbral 1000 mide un avance inicial y 12 900 es el máximo del simulador.
Se registra la primera evaluación individual que alcanza cada umbral.
Un umbral sin alcanzar se guarda como celda vacía en CSV y como `null`
en JSON. Las medias de evaluaciones hasta un umbral usan únicamente las
corridas exitosas e indican su cantidad. La desviación estándar es
poblacional (`ddof=0`). Describe estas cinco corridas por algoritmo o el
subconjunto exitoso en las métricas de umbral.

| Gráfica | Lectura |
| --- | --- |
| `convergencia_promedio_ga_pso.png` | Media de la mejor aptitud histórica frente a evaluaciones, con bandas de una desviación estándar. |
| `aptitud_final_por_ejecucion.png` | Mejor aptitud histórica final de cada algoritmo para cada semilla emparejada. |
| `comparacion_aptitud_final.png` | Media de los mejores finales con una desviación estándar. |
| `evaluaciones_hasta_umbral.png` | Evaluación exacta de cada éxito. La franja «No alcanzó» identifica los fallos. |
| `comparacion_tiempo.png` | Tiempo real por corrida y media de cada algoritmo. |
| `tasa_exito.png` | Porcentaje y cantidad de corridas que alcanzaron cada umbral. |

La media de las aptitudes promedio finales describe la población completa
en la última ronda. La media de los mejores finales resume el mejor
individuo histórico de cada corrida. El techo de 12 900 limita la
comparación cuando varias soluciones completan el entorno. Los resultados
son descriptivos de las cinco semillas de optimización y las tres de
entrenamiento. La evaluación complementaria de PSO se documenta en la fase 5.1.

En `resultados/comparacion/ga_pso_9f39ea002cc3/`, ambas metaheurísticas
alcanzaron 12 900 en cinco de cinco corridas. PSO lo alcanzó en 251
evaluaciones de media y GA en 418. GA obtuvo el mayor promedio de la
población final (4996.94 frente a 3924.68). Las bandas de la gráfica
representan media ± desviación estándar y pueden extenderse fuera del
rango de aptitudes observables.

## Fase 5.1 · Demostración y generalización de PSO

La ventana mantiene el tablero de 480 × 480 y los seis PNG originales.
Las rutas de GA y PSO son independientes. La demostración usa por defecto
la solución de PSO de la semilla de optimización 42 en
`resultados/comparacion/ga_pso_9f39ea002cc3/PSO/semilla_42/`. Se eligió
esa semilla porque coincide con la del experimento principal de GA.

### Seis modos en PowerShell

```powershell
.\.venv\Scripts\python.exe demostracion_visual.py --modo manual
.\.venv\Scripts\python.exe demostracion_visual.py --modo aleatoria
.\.venv\Scripts\python.exe demostracion_visual.py --modo optimizada
.\.venv\Scripts\python.exe demostracion_visual.py --modo evolucion
.\.venv\Scripts\python.exe demostracion_visual.py --modo optimizada_pso
.\.venv\Scripts\python.exe demostracion_visual.py --modo evolucion_pso --iteracion-inicial 9 --velocidad 8
```

Las teclas `1` a `6` seleccionan esos modos en el mismo orden.
`--ruta-entrenamiento` selecciona la carpeta de GA y `--ruta-pso` la
carpeta de PSO. Las RNA optimizadas usan por defecto la semilla de
entorno 2001. Las dos reproducciones evolutivas usan la semilla 101.
`--semilla` cambia el escenario para la sesión. Las flechas,
`Inicio`, `Fin` y `A` permiten recorrer o reproducir el historial.
`R` reinicia, `P` pausa y `ESC` cierra la ventana.
`--velocidad` acelera ambas reproducciones conservando una decisión
neuronal por paso simulado.

En GA, cada generación reproduce el mejor individuo de esa población.
En PSO, cada iteración reproduce **gBest**, la mejor posición neuronal
histórica, tomada de `mejores_individuos_por_iteracion.json`. En la
iteración 9, la mejor partícula actual obtuvo 4073.33 y gBest conservó
12 900. El panel muestra ambos valores y la gráfica sigue la aptitud de
gBest. La posición de una partícula representa los 25 pesos y sesgos
de la RNA. El pájaro se mueve según el simulador.

### Evaluación complementaria

```powershell
$rutaPso = "resultados/comparacion/ga_pso_9f39ea002cc3/PSO/semilla_42"
.\.venv\Scripts\python.exe evaluar_agente.py --ruta-pso "$rutaPso"
$evaluacionGa = "resultados/evaluacion/semilla_42_generaciones_30_ewwwvbhx_f98513f9c4c1"
$evaluacionPso = "resultados/evaluacion/pso_semilla_42_ef2cee7be874"
.\.venv\Scripts\python.exe generar_graficas.py --ruta-evaluacion "$evaluacionGa" --ruta-evaluacion-pso "$evaluacionPso"
.\.venv\Scripts\python.exe -m unittest discover -s pruebas -v
```

Para graficar una evaluación nueva, sustituye `$evaluacionPso` por la ruta
impresa por el evaluador. La evaluación complementaria ejecutó diez
partidas de PSO. En cada semilla de 2001 a 2010 obtuvo **5000 fotogramas,
5000 pasos, 79 tuberías y 12 900 puntos**. Completó diez de diez
partidas, igual que GA en la evaluación original. La RNA aleatoria
obtuvo 37 puntos y completó cero de diez. Se reutilizaron esas veinte
partidas archivadas.

Los CSV y el JSON de PSO quedaron en
`resultados/evaluacion/pso_semilla_42_ef2cee7be874/`. El PNG de 300 dpi
`generalizacion_aleatoria_ga_pso.png` quedó en
`resultados/graficas/pso_semilla_42_ef2cee7be874_4303d4ae0414/`.
El empate entre las redes optimizadas se observa en esas diez semillas
y bajo el límite de 5000 pasos.
