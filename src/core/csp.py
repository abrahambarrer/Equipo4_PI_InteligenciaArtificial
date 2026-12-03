"""
Módulo 10: Problema de Satisfacción de Restricciones (CSP).

Modela la secuencia de anuncios (Slate) como un CSP:
  * Variables (X): K slots de la sesión publicitaria [S_1, S_2, ..., S_K].
  * Dominios (D): Catálogo de anuncios disponibles A = {a_0, a_1, ..., a_99}.
  * Restricciones (C):
      - Unaria: Duración máxima del primer slot (Hook inicial <= 20.0s).
      - Binaria: No repetición de categoría en slots consecutivos (categoria(S_i) != categoria(S_{i+1})).
      - Global 1: Presupuesto máximo de duración total acumulada de la sesión (<= 240.0s).
      - Global 2: Diversidad absoluta de anuncios (AllDifferent: sin IDs duplicados).

Proporciona la función de verificación de factibilidad y visualización en consola
para evaluar las soluciones de Hill Climbing, Simulated Annealing y Algoritmo Genético.
"""

from dataclasses import dataclass, field
from tabulate import tabulate

from src.models.slate import Slate
from src.models.ad import Ad
from src import config


@dataclass
class CSPViolation:
    """Representa una violación puntual a una restricción del CSP."""
    tipo: str               # 'UNARIA', 'BINARIA', 'GLOBAL'
    nombre: str             # Nombre descriptivo de la regla
    descripcion: str        # Detalle de por qué se incumple
    slots_afectados: list[int] = field(default_factory=list)


@dataclass
class CSPEvaluationResult:
    """Resultado consolidado de la verificación de factibilidad de un Slate."""
    es_factible: bool
    total_restricciones: int
    restricciones_cumplidas: int
    restricciones_violadas: int
    violaciones: list[CSPViolation] = field(default_factory=list)
    resumen_metricas: dict = field(default_factory=dict)


def verificar_restriccion_unaria(
    slate: Slate,
    max_duracion_slot1: float = config.CSP_MAX_DURACION_SLOT1,
) -> list[CSPViolation]:
    """
    Verifica la restricción unaria sobre la primera variable (S_1):
      Regla: El primer anuncio debe ser corto (duracion <= max_duracion_slot1).
      Justificación: Hook inicial para evitar el rebote temprano (bounce rate).
    """
    violaciones = []
    if len(slate) == 0:
        return violaciones

    ad_slot1 = slate[0]
    if ad_slot1.duracion > max_duracion_slot1:
        violaciones.append(
            CSPViolation(
                tipo="UNARIA",
                nombre="Hook Inicial Corto (Slot 1)",
                descripcion=(
                    f"El anuncio en Slot 1 ('{ad_slot1.titulo}', ID:{ad_slot1.id}) "
                    f"dura {ad_slot1.duracion:.1f}s, superando el límite unario de {max_duracion_slot1:.1f}s."
                ),
                slots_afectados=[1],
            )
        )
    return violaciones


def verificar_restricciones_binarias(slate: Slate) -> list[CSPViolation]:
    """
    Verifica las restricciones binarias sobre pares de variables contiguas:
      Regla: categoria(S_i) != categoria(S_{i+1}) para todo i en [0, K-2].
      Justificación: Evitar ad fatigue inmediata y ceguera temática contigua.
    """
    violaciones = []
    k = len(slate)
    for i in range(k - 1):
        ad_actual = slate[i]
        ad_sig = slate[i + 1]
        if ad_actual.categoria == ad_sig.categoria:
            violaciones.append(
                CSPViolation(
                    tipo="BINARIA",
                    nombre=f"No Repetición Contigua de Categoría (Slots {i + 1} - {i + 2})",
                    descripcion=(
                        f"Los slots consecutivos {i + 1} y {i + 2} repiten la categoría "
                        f"'{ad_actual.categoria}' ([ID:{ad_actual.id}] y [ID:{ad_sig.id}])."
                    ),
                    slots_afectados=[i + 1, i + 2],
                )
            )
    return violaciones


def verificar_restricciones_globales(
    slate: Slate,
    max_duracion_total: float = config.CSP_MAX_DURACION_TOTAL,
    exigir_alldifferent: bool = config.CSP_EXIGIR_ALLDIFFERENT,
) -> list[CSPViolation]:
    """
    Verifica las restricciones globales que afectan a la totalidad del Slate:
      1. Presupuesto de duración total: sum(duracion(S_i)) <= max_duracion_total.
      2. AllDifferent: No repetir ningún anuncio (ID único en la secuencia).
    """
    violaciones = []
    k = len(slate)

    # 1. Presupuesto de tiempo total acumulado
    duracion_total = sum(ad.duracion for ad in slate.anuncios)
    if duracion_total > max_duracion_total:
        violaciones.append(
            CSPViolation(
                tipo="GLOBAL",
                nombre="Presupuesto de Tiempo Total de la Sesión",
                descripcion=(
                    f"La duración acumulada es {duracion_total:.1f}s ({duracion_total / 60:.2f} min), "
                    f"excediendo el límite global permitido de {max_duracion_total:.1f}s ({max_duracion_total / 60:.2f} min)."
                ),
                slots_afectados=list(range(1, k + 1)),
            )
        )

    # 2. AllDifferent (IDs únicos)
    if exigir_alldifferent:
        vistos = {}
        for idx, ad in enumerate(slate.anuncios):
            if ad.id in vistos:
                pos_previa = vistos[ad.id]
                violaciones.append(
                    CSPViolation(
                        tipo="GLOBAL",
                        nombre=f"AllDifferent: Anuncio Duplicado (ID {ad.id})",
                        descripcion=(
                            f"El anuncio [ID:{ad.id}] '{ad.titulo}' aparece repetido "
                            f"en el Slot {pos_previa + 1} y en el Slot {idx + 1}."
                        ),
                        slots_afectados=[pos_previa + 1, idx + 1],
                    )
                )
            else:
                vistos[ad.id] = idx

    return violaciones


def evaluar_csp(
    slate: Slate,
    max_duracion_slot1: float = config.CSP_MAX_DURACION_SLOT1,
    max_duracion_total: float = config.CSP_MAX_DURACION_TOTAL,
    exigir_alldifferent: bool = config.CSP_EXIGIR_ALLDIFFERENT,
) -> CSPEvaluationResult:
    """
    Función principal que verifica si una solución cumple TODAS las restricciones
    del CSP e indica cuáles incumple.
    """
    k = len(slate)
    # Contabilizar número formal de restricciones individuales:
    # 1 unaria (Slot 1) + (K - 1) binarias contiguas + 1 global de presupuesto + (1 global AllDifferent)
    num_unarias = 1
    num_binarias = max(0, k - 1)
    num_globales = 1 + (1 if exigir_alldifferent else 0)
    total_restricciones = num_unarias + num_binarias + num_globales

    violaciones: list[CSPViolation] = []
    violaciones.extend(verificar_restriccion_unaria(slate, max_duracion_slot1))
    violaciones.extend(verificar_restricciones_binarias(slate))
    violaciones.extend(verificar_restricciones_globales(slate, max_duracion_total, exigir_alldifferent))

    restricciones_violadas = len(violaciones)
    restricciones_cumplidas = max(0, total_restricciones - restricciones_violadas)
    es_factible = (restricciones_violadas == 0)

    duracion_total = sum(ad.duracion for ad in slate.anuncios)
    ids_unicos = len(set(ad.id for ad in slate.anuncios))

    resumen_metricas = {
        "k_slots": k,
        "duracion_slot1": slate[0].duracion if k > 0 else 0.0,
        "duracion_total": duracion_total,
        "ids_unicos": ids_unicos,
        "duplicados": k - ids_unicos,
    }

    return CSPEvaluationResult(
        es_factible=es_factible,
        total_restricciones=total_restricciones,
        restricciones_cumplidas=restricciones_cumplidas,
        restricciones_violadas=restricciones_violadas,
        violaciones=violaciones,
        resumen_metricas=resumen_metricas,
    )


def mostrar_reporte_csp_individual(
    nombre_solucion: str,
    slate: Slate,
    resultado: CSPEvaluationResult,
) -> None:
    """Imprime el diagnóstico detallado de factibilidad para una solución en particular."""
    print("\n" + "-" * 75)
    print(f"  DIAGNÓSTICO CSP: {nombre_solucion.upper()}")
    print("-" * 75)

    estado_str = "FACTIBLE (CUMPLE TODAS LAS RESTRICCIONES)" if resultado.es_factible else "NO FACTIBLE (TIENE RESTRICCIONES VIOLADAS)"
    simbolo = "[OK]" if resultado.es_factible else "[X]"

    print(f"  Estado de Factibilidad: {simbolo} {estado_str}")
    print(f"  Restricciones evaluadas: {resultado.total_restricciones} | Cumplidas: {resultado.restricciones_cumplidas} | Violadas: {resultado.restricciones_violadas}")
    print(f"  Duración acumulada: {resultado.resumen_metricas['duracion_total']:.1f}s / {config.CSP_MAX_DURACION_TOTAL:.1f}s máx")
    print(f"  Duración Slot 1:    {resultado.resumen_metricas['duracion_slot1']:.1f}s / {config.CSP_MAX_DURACION_SLOT1:.1f}s máx")
    print(f"  Anuncios únicos:    {resultado.resumen_metricas['ids_unicos']} de {resultado.resumen_metricas['k_slots']}")

    if not resultado.es_factible:
        print("\n  [!] Lista de Restricciones Incumplidas:")
        for idx, viol in enumerate(resultado.violaciones, 1):
            slots_str = ", ".join(str(s) for s in viol.slots_afectados)
            print(f"    {idx}. [{viol.tipo}] {viol.nombre} (Slots: {slots_str}):")
            print(f"       -> {viol.descripcion}")
    else:
        print("\n  [i] Esta solución satisface todas las restricciones operativas del negocio.")


def mostrar_tabla_resumen_csp(
    soluciones: dict[str, tuple[Slate, CSPEvaluationResult]],
) -> None:
    """
    Imprime una tabla comparativa de factibilidad entre las soluciones
    de Hill Climbing, Simulated Annealing y Algoritmo Genético.
    """
    filas = []
    for nombre, (slate, res) in soluciones.items():
        duracion_tot = sum(ad.duracion for ad in slate.anuncios)
        slot1_dur = slate[0].duracion if len(slate) > 0 else 0.0
        estado = "SI (FACTIBLE)" if res.es_factible else "NO (INFACTIBLE)"
        
        # Conteo por tipo de violación
        unarias_viol = sum(1 for v in res.violaciones if v.tipo == "UNARIA")
        binarias_viol = sum(1 for v in res.violaciones if v.tipo == "BINARIA")
        globales_viol = sum(1 for v in res.violaciones if v.tipo == "GLOBAL")
        
        detalle_viol = f"U:{unarias_viol} | B:{binarias_viol} | G:{globales_viol}" if res.violaciones else "Ninguna"

        filas.append([
            nombre,
            estado,
            f"{res.restricciones_cumplidas}/{res.total_restricciones}",
            f"{slot1_dur:.1f}s (max {config.CSP_MAX_DURACION_SLOT1:.0f}s)",
            f"{duracion_tot:.1f}s (max {config.CSP_MAX_DURACION_TOTAL:.0f}s)",
            detalle_viol,
        ])

    encabezados = [
        "Algoritmo / Solución",
        "¿Es Factible?",
        "Cumplimiento",
        "Slot 1 (Unaria)",
        "Duración Total (Global)",
        "Violaciones (U/B/G)",
    ]

    print("\n" + "=" * 80)
    print("      TABLA COMPARATIVA DE FACTIBILIDAD CSP (MÓDULO 10)")
    print("=" * 80)
    print(tabulate(filas, headers=encabezados, tablefmt="fancy_grid"))
