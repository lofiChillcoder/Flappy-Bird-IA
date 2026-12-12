# Instrucciones del proyecto Flappy-Bird-IA

## Objetivo y alcance

Proyecto universitario de neuroevolución. Un agente juega Flappy Bird con una RNA de tipo perceptrón multicapa; sus pesos y sesgos se optimizan con un algoritmo genético (GA) propio, sin retropropagación. PSO es opcional. Entrega: 13 de diciembre de 2026.

Fuente de requisitos: `Requisitos de la actividad/Especificacion_Neuroevolucion.pdf` (10 páginas). Si el PDF no es legible con tus herramientas, consulta `Especificacion_Neuroevolucion.md` de la misma carpeta y declara la limitación. Los documentos del profesor se conservan intactos. No inventes requisitos, resultados, referencias ni gráficas.

## Forma de trabajo

- Implementa únicamente la fase que la usuaria autorice de forma explícita. No avances a la siguiente fase ni crees módulos vacíos para ella.
- Antes de escribir, revisa el árbol, `git status --short`, las instrucciones existentes y las dependencias. No reviertas ni borres cambios ajenos. Si hay un conflicto real, explica el conflicto antes de tocar el archivo.
- Trabaja en el repositorio local abierto. No hagas commits, pushes, cambios de rama, publicaciones ni modificaciones remotas sin autorización específica.
- Usa Python 3, NumPy y, en su fase correspondiente, Matplotlib. Pygame (o pygame-ce ya instalado, que se importa como `pygame`) es exclusivo de la demostración visual. El entrenamiento, las evaluaciones y sus importaciones transitivas nunca deben importar pygame.
- Prohibido usar backpropagation, neat-python, DEAP, PyGAD, pyswarms, scipy.optimize o cualquier optimizador externo. Los operadores del GA y de PSO se implementan a mano con Python y NumPy.
- Favorece código sencillo, responsabilidades separadas, funciones pequeñas y nombres claros. Evita abstracciones, frameworks, lambdas innecesarias, clases de utilidad genéricas, patrones de diseño sin necesidad y optimizaciones prematuras. NumPy se usa para cálculos matemáticos y generación aleatoria.
- Todos los nombres propios del proyecto, comentarios, docstrings, mensajes, encabezados CSV y claves JSON estarán en español. Identificadores ASCII, sin acentos ni ñ; prosa en español correcto. Clases PascalCase, funciones y variables snake_case, constantes MAYUSCULAS_CON_GUIONES_BAJOS. Conserva nombres exigidos por herramientas o bibliotecas: `__init__`, `__name__`, `test_`, `unittest`, `np`, `README.md`, `requirements.txt`, `AGENTS.md`, etc. Usa nombres descriptivos, no abreviaturas ambiguas.
- No añadas dependencias innecesarias ni cambies las versiones ya funcionales sin motivo. No reemplaces `requirements.txt` por un listado incompleto; revisa las dependencias existentes y conserva NumPy, Matplotlib y pygame/pygame-ce si ya están configurados. No instales globalmente. Usa el intérprete del proyecto.
- Ejecuta pruebas reales y reporta comandos, resultados exactos y fallos. No confundas tiempos simulados con tiempos de cómputo ni uses ejemplos ilustrativos como resultados experimentales. Si no puedes ejecutar una prueba, dilo.
- Al concluir cada fase: archivos y responsabilidad, cómo ejecutar, decisiones justificadas en 1–2 frases, tres preguntas de defensa con respuestas, limitaciones y resultados observados. Detente y espera confirmación de la siguiente fase.

## Arquitectura prevista (no crear anticipadamente)

- Fase 1: `entorno_flappy_bird.py`, `red_neuronal.py`, `funcion_aptitud.py`, `demostracion_fase1.py`, `pruebas/test_fase1.py`, documentación y ajustes necesarios de configuración.
- Fase 2: `algoritmo_genetico.py`, `entrenar_agente.py`.
- Fase 3: `evaluar_agente.py`, `generar_graficas.py`.
- Fase 4: `demostracion_visual.py` y recursos graficos en `recursos/imagenes/` y `recursos/sprites/`.
- Fase 5 opcional: `enjambre_particulas.py`, `comparar_metaheuristicas.py`.
- Fase 6: reporte y evidencias.
- Crear `resultados/entrenamiento/`, `resultados/evaluacion/`, `resultados/graficas/` y `resultados/comparacion/` solo cuando se necesiten. Mantener módulos planos en la raíz y pruebas en `pruebas/`.

## Recursos visuales

Preparar desde la fase 1 las carpetas `recursos/imagenes/` y `recursos/sprites/`, con `.gitkeep` si están vacías para que Git pueda versionarlas. Conservar cualquier recurso existente; no descargar, generar ni simular imágenes durante la fase 1. Nombres previstos para la fase 4: `recursos/imagenes/fondo.png`, `recursos/imagenes/suelo.png`, `recursos/sprites/pajaro_alas_arriba.png`, `recursos/sprites/pajaro_alas_centro.png`, `recursos/sprites/pajaro_alas_abajo.png`, `recursos/sprites/tuberia_superior.png`, `recursos/sprites/tuberia_inferior.png`. Los nombres son convenciones previstas, no archivos ya disponibles. En la fase 4 usar rutas relativas al archivo Python con `pathlib`, conservar la atribución y licencia de recursos externos y ajustar el dibujo a las dimensiones del entorno, sin modificar la física ni hacer que el entrenamiento dependa de las imágenes. No importar pygame fuera de la demostración visual.

## Contrato de la fase 1

### Entorno

`EntornoFlappyBird` con `reiniciar(semilla)`, `obtener_estado()`, `ejecutar_paso(accion)`; equivalentes en español a reset/get_state/step. Reiniciar devuelve estado inicial; ejecutar_paso devuelve un booleano de terminación. `Tuberia` representa posición horizontal, centro del hueco y si fue superada.

Preservar física acordada: ancho 480, alto 480, 60 pasos por segundo simulados, posición horizontal del pájaro 90, semitamaño de caja de colisión 12, gravedad 0.45, velocidad de aleteo -6.5 (antes de gravedad), velocidad máxima de caída 8.5, velocidad de tuberías 3.5, ancho de tubería 60, altura del hueco 180, separación entre bordes delanteros 220, primera tubería en x=300, centro del hueco uniforme en [140,340), máximo 5000 pasos. Usar `np.random.default_rng(semilla)` independiente en cada reinicio. La coordenada vertical crece hacia abajo. El aleteo fija la velocidad, no acumula impulsos. Detectar colisión con techo, suelo y tuberías mediante caja de colisión. Contar una tubería una única vez tras superar su borde trasero completamente; no puntuar en un paso de colisión. Distinguir `pasos_ejecutados` (incluye paso fatal) de `fotogramas_sobrevividos` (no incluye paso fatal). Mantener siempre una próxima tubería disponible al consultar estado. No avanzar una partida terminada.

Entradas, en orden: altura_pajaro/480, velocidad_vertical/8.5, (posicion_horizontal_tuberia-90)/480, (altura_pajaro-centro_hueco)/480. La distancia horizontal conserva su signo y la tubería objetivo sigue siendo la misma hasta que se supera completamente.

### Red neuronal

`PerceptronMulticapa`, `NUMERO_PARAMETROS = 25`, constructor que recibe `vector_parametros`, `asignar_parametros(vector_parametros)`, `propagar_hacia_adelante(entradas)`. Arquitectura 4-4-1 con tanh y sigmoide. Orden fijo (índices base cero): 0:16 pesos entrada-oculta, matriz 4x4 con una fila por neurona oculta; 16:20 sesgos ocultos; 20:24 pesos de salida; 24 sesgo de salida. Validar forma y valores finitos de parámetros; copiar arreglo para evitar aliasing. Validar cuatro entradas. Limitar suma ponderada de salida a [-60,60] antes de la exponencial. Salida >= 0.5 significa aletear (1); en otro caso no aletear (0). La red no cambia sus parámetros durante la partida. Inicialización externa uniforme en [-1,1]; este rango no implica recorte obligatorio durante la optimización.

### Función objetivo

`evaluar_solucion(vector_parametros, semillas)` devuelve `(aptitud_promedio, metricas_partidas)`. Evaluar la misma red en cada semilla, reiniciando el entorno. Maximizar D+100*O, D = fotogramas sobrevividos, O = tuberías superadas; calcular promedio de las tres partidas de entrenamiento. Semillas de entrenamiento `(101, 202, 303)`; semillas de prueba reservadas `tuple(range(2001, 2011))`. No ejecutar semillas de prueba durante el desarrollo o ajuste del agente. Cada registro incluye `semilla`, `fotogramas_sobrevividos`, `pasos_ejecutados`, `tuberias_superadas`, `segundos_supervivencia`, `aptitud`, `motivo_terminacion` (colision o limite). Segundos = fotogramas/60. Rechazar conjunto de semillas vacío. Justificar 100 como recompensa equivalente a 100 fotogramas por cada obstáculo superado.

### Pruebas y demostración

Usar unittest de la biblioteca estándar. Conservar la cobertura de nueve pruebas del código revisado: reproducibilidad con semilla, escenarios distintos y conjuntos disjuntos, desempaquetado y cálculo de red, techo/suelo, colisión/puntuación, límite de pasos, jugabilidad completa con controlador diagnóstico, reinicio y acción inválida, RNA aleatoria reproducible y aptitud consistente. La regla manual `int(estado[3] + 0.08 * estado[1] >= 0.01)` solo se usa en pruebas de diagnóstico, nunca para controlar el agente que se entrenará. El diagnóstico usa únicamente semillas de entrenamiento. Separar la demostración de las pruebas: `demostracion_fase1.py` inicializa 25 parámetros con semilla 42 en [-1,1] y muestra las métricas reales por partida y su promedio. No usar gráficos aún.

## Contratos de fases futuras (solo al autorizar)

- GA: población 30, al menos 30 generaciones (50 si es viable), selección por torneo k=3, cruce aritmético H=alfa*P1+(1-alfa)*P2 con probabilidad 0.8, mutación por gen con probabilidad 0.1 y ruido gaussiano sigma=0.3, elitismo del mejor. Generador aleatorio propio; registrar semilla, mejor aptitud, promedio e histórica por generación, tiempo real y mejor vector en JSON; historial CSV. Mantener fijo el entorno y las semillas.
- Evaluación antes/después: una misma RNA aleatoria reproducible y la mejor RNA en las mismas diez semillas reservadas. Informar métricas individuales, media, desviación estándar (documentar convención), CSV y gráficas. Graficar mejor de generación, mejor histórica y promedio; comparar antes/después. Si no mejora, diagnosticar normalización, información de entradas, jugabilidad, saturación por máximo de pasos, sin alterar resultados ni dificultad de una corrida.
- Demostración visual: cargar vector aleatorio o JSON de mejor solución; reutilizar entorno y red sin duplicar física. Pygame solo en esta fase.
- PSO opcional: 30 partículas, omega=0.7, c1=c2=1.5, posiciones iniciales [-1,1], velocidades [-0.1,0.1]. Actualizar velocidad y posición según ecuaciones del PDF, r1 y r2 uniformes [0,1]. Comparar 5 corridas independientes de cada algoritmo con mismas condiciones y presupuesto de evaluaciones (objetivo: 930 por corrida, inicialización más 30 rondas de 30 evaluaciones, si se reevalúa élite; acordar conteo explícito antes de implementar). Una evaluación candidata comprende las tres partidas. Informar mejor aptitud, aptitud final promedio, desviación estándar, evaluaciones hasta un umbral definido previamente y tiempo real. Graficar convergencia promedio frente a evaluaciones, no generaciones.
- Reporte: seguir las secciones del PDF; no inventar bibliografía. Declarar uso de IA generativa y cómo se verificó y comprendió el código.
