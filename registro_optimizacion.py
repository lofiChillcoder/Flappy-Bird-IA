"""Registra el primer alcance de los umbrales del experimento."""

UMBRALES_APTITUD = (1000, 12900)


def registrar_umbrales(aptitud, evaluacion, evaluaciones_hasta_umbral):
    """Conserva el índice de la primera evaluación que alcanza cada umbral."""
    for umbral, primera_evaluacion in evaluaciones_hasta_umbral.items():
        if primera_evaluacion is None and aptitud >= umbral:
            evaluaciones_hasta_umbral[umbral] = evaluacion
