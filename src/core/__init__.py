"""
Módulo principal que contiene la lógica core de los algoritmos, función de costo, CSP, clasificación y agrupamiento.
"""
from src.core.cost_function import calcular_costo, calcular_fitness
from src.core.neighborhood import generar_vecino, swap, replace, invert
from src.core.csp import (
    evaluar_csp,
    mostrar_reporte_csp_individual,
    mostrar_tabla_resumen_csp,
    CSPEvaluationResult,
    CSPViolation,
)
from src.core.linear_discriminant import (
    DiscriminanteLineal1D,
    ejecutar_modulo_discriminante_lineal,
    calcular_atributo_discriminante,
)
from src.core.kmeans import (
    KMeansPoint,
    KMeansIterationRecord,
    KMeansResult,
    cargar_datos_kmeans,
    generar_dataset_kmeans,
    inicializar_centroides,
    distancia_euclidiana_2d,
    ejecutar_kmeans_2d,
    mostrar_resumen_final_kmeans,
    ejecutar_modulo_kmeans,
)

__all__ = [
    "calcular_costo",
    "calcular_fitness",
    "generar_vecino",
    "swap",
    "replace",
    "invert",
    "evaluar_csp",
    "mostrar_reporte_csp_individual",
    "mostrar_tabla_resumen_csp",
    "CSPEvaluationResult",
    "CSPViolation",
    "DiscriminanteLineal1D",
    "ejecutar_modulo_discriminante_lineal",
    "calcular_atributo_discriminante",
    "KMeansPoint",
    "KMeansIterationRecord",
    "KMeansResult",
    "cargar_datos_kmeans",
    "generar_dataset_kmeans",
    "inicializar_centroides",
    "distancia_euclidiana_2d",
    "ejecutar_kmeans_2d",
    "mostrar_resumen_final_kmeans",
    "ejecutar_modulo_kmeans",
]
