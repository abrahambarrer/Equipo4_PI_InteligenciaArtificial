"""
Utilidades de visualización y comparación global definitiva.

Proporciona funciones para generar tablas comparativas en consola,
análisis explicativo de los algoritmos y gráficas de convergencia
(Hill Climbing vs Simulated Annealing vs Algoritmo Genético)
usando matplotlib y tabulate.
"""

from collections import Counter
import os
import matplotlib
# Configuracion para guardar PNGs
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tabulate import tabulate

from src.algorithms.hill_climbing import HCResult
from src.algorithms.simulated_annealing import SAResult
from src.algorithms.genetic_algorithm import GAResult
from src.models.slate import Slate


def calcular_porcentaje_mejora(costo_referencia: float, costo_nuevo: float) -> float:
    """
    Calcula el porcentaje de mejora de una solución sobre la de referencia.
    
    Fórmula:
        % Mejora = (Costo_Ref - Costo_Nuevo) / |Costo_Ref| * 100%
    
    Dado que Costo = -Fitness, un costo más negativo es mejor.
    Si Costo_Nuevo es más negativo (mayor fitness), la diferencia
    Costo_Ref - Costo_Nuevo > 0, resultando en un porcentaje positivo.
    """
    if abs(costo_referencia) < 1e-9:
        return 0.0
    return ((costo_referencia - costo_nuevo) / abs(costo_referencia)) * 100.0


def contar_categorias(slate: Slate) -> dict[str, int]:
    """Retorna un conteo de categorías presentes en un slate."""
    return dict(Counter(ad.categoria for ad in slate.anuncios))


def formatear_distribucion_categorias(slate: Slate) -> str:
    """Genera una cadena resumen con la distribución de categorías en el slate."""
    conteos = contar_categorias(slate)
    return ", ".join(f"{cat}: {cant}" for cat, cant in sorted(conteos.items()))


def mostrar_tabla_comparativa(
    hc_result: HCResult,
    sa_result: SAResult,
    costo_inicial: float,
    fitness_inicial: float,
    ga_result: GAResult | None = None,
) -> None:
    """
    Imprimir tabla comparativa exhaustiva en consola entre
    los tres enfoques sobre el mismo escenario:
      1. Hill Climbing (Óptimo local de referencia).
      2. Simulated Annealing (Búsqueda estocástica con temperatura).
      3. Algoritmo Genético (Mejor resultado global tras G generaciones de evolución).
    """
    pct_mejora_sa = calcular_porcentaje_mejora(hc_result.costo_final, sa_result.costo_final)

    if ga_result is not None:
        pct_mejora_ga = calcular_porcentaje_mejora(hc_result.costo_final, ga_result.costo_final)
        pct_ga_vs_sa = calcular_porcentaje_mejora(sa_result.costo_final, ga_result.costo_final)

        filas = [
            ["Costo inicial (S_0)", f"{costo_inicial:.4f}", f"{costo_inicial:.4f}", f"{costo_inicial:.4f}"],
            ["Costo final alcanzado", f"{hc_result.costo_final:.4f}", f"{sa_result.costo_final:.4f}", f"{ga_result.costo_final:.4f}"],
            ["Fitness inicial (retención)", f"{fitness_inicial:.2f} s ({fitness_inicial / 60:.2f} m)", f"{fitness_inicial:.2f} s ({fitness_inicial / 60:.2f} m)", f"{fitness_inicial:.2f} s ({fitness_inicial / 60:.2f} m)"],
            ["Fitness final (retención)", f"{hc_result.fitness_final:.2f} s ({hc_result.fitness_final / 60:.2f} m)", f"{sa_result.fitness_final:.2f} s ({sa_result.fitness_final / 60:.2f} m)", f"{ga_result.fitness_final:.2f} s ({ga_result.fitness_final / 60:.2f} m)"],
            ["Pasos / Generaciones", f"{hc_result.iteraciones_totales} iters", f"{sa_result.iteraciones_totales} iters", f"{ga_result.generaciones_totales} generaciones"],
            ["Evaluaciones función costo", f"{hc_result.evaluaciones_costo}", f"{sa_result.evaluaciones_costo}", f"{ga_result.evaluaciones_costo}"],
            ["Mecanismo de optimización", "Gradiente estricto (Greedy)", "Recocido / Boltzmann P=exp(-Delta_C/T)", "Población, Cruce OX y Mutación"],
            ["Población activa", "1 individuo (Trayectoria)", "1 individuo (Trayectoria)", f"{ga_result.poblacion_tamano} individuos (Poblacional)"],
            ["Exploración estocástica", "0 (Rechazo estricto)", f"{sa_result.peores_aceptadas} peores aceptadas", f"{ga_result.cruces_totales} cruces, {ga_result.mutaciones_totales} mutaciones"],
            ["Punto de convergencia / hallazgo", f"Iteración {hc_result.iteracion_estancamiento} (Óptimo local)", "Enfriamiento hasta T_min", f"Generación {ga_result.generacion_mejor_hallazgo} de {ga_result.generaciones_totales}"],
            ["Categorías en slate óptimo", f"{len(contar_categorias(hc_result.mejor_slate))}", f"{len(contar_categorias(sa_result.mejor_slate))}", f"{len(contar_categorias(ga_result.mejor_slate))}"],
            ["% Mejora respecto a Hill Climbing", "Base (Referencia)", f"{'+' if pct_mejora_sa >= 0 else ''}{pct_mejora_sa:.2f} %", f"{'+' if pct_mejora_ga >= 0 else ''}{pct_mejora_ga:.2f} %"],
            ["% Mejora AG respecto a SA", "N/A", "N/A", f"{'+' if pct_ga_vs_sa >= 0 else ''}{pct_ga_vs_sa:.2f} %"],
        ]

        headers = [
            "Métrica / Indicador",
            "Hill Climbing (Módulo 2)",
            "Simulated Annealing (Módulo 3)",
            "Algoritmo Genético (Módulo 8)",
        ]
        titulo = "MÓDULO 9: TABLA COMPARATIVA DEFINITIVA (HC vs SA vs AG)"

    else:
        filas = [
            ["Costo inicial (S_0)", f"{costo_inicial:.4f}", f"{costo_inicial:.4f}"],
            ["Costo final alcanzado", f"{hc_result.costo_final:.4f}", f"{sa_result.costo_final:.4f}"],
            ["Fitness inicial (retención)", f"{fitness_inicial:.2f} s ({fitness_inicial / 60:.2f} min)", f"{fitness_inicial:.2f} s ({fitness_inicial / 60:.2f} min)"],
            ["Fitness final (retención)", f"{hc_result.fitness_final:.2f} s ({hc_result.fitness_final / 60:.2f} min)", f"{sa_result.fitness_final:.2f} s ({sa_result.fitness_final / 60:.2f} min)"],
            ["Iteraciones totales", f"{hc_result.iteraciones_totales}", f"{sa_result.iteraciones_totales}"],
            ["Evaluaciones función de costo", f"{hc_result.evaluaciones_costo}", f"{sa_result.evaluaciones_costo}"],
            ["Movimientos aceptados", f"{hc_result.movimientos_aceptados}", "N/A (Criterio térmico)"],
            ["Peores soluciones aceptadas", "0 (Rechazo estricto)", f"{sa_result.peores_aceptadas} (Escapes de bache)"],
            ["Punto de estancamiento", f"Iteración {hc_result.iteracion_estancamiento} (Óptimo local)", "No aplica (Exploración global)"],
            ["Categorías representadas", f"{len(contar_categorias(hc_result.mejor_slate))}", f"{len(contar_categorias(sa_result.mejor_slate))}"],
            ["% Mejora SA sobre HC", "Base", f"{'+' if pct_mejora_sa >= 0 else ''}{pct_mejora_sa:.2f} %"],
        ]

        headers = [
            "Métrica / Indicador",
            "Hill Climbing (Módulo 2)",
            "Simulated Annealing (Módulo 3)",
        ]
        titulo = "MÓDULO 4: TABLA COMPARATIVA EXPERIMENTAL (HC vs SA)"

    print("\n" + "=" * 90)
    print(f"        {titulo}")
    print("=" * 90)
    print(tabulate(filas, headers=headers, tablefmt="grid", stralign="left"))
    print("=" * 90)


def mostrar_composicion_slates(
    hc_result: HCResult,
    sa_result: SAResult,
    ga_result: GAResult | None = None,
) -> None:
    """
    Imprimir en formato tabular la secuencia de anuncios seleccionada por cada enfoque,
    permitiendo contrastar la diversidad temática y la mitigación de fatiga.
    """
    print("\n" + "=" * 90)
    print("        COMPOSICIÓN DE LA PARRILLA (SLATE) FINAL: COMPARATIVA MULTIALGORITMO")
    print("=" * 90)

    filas = []
    slates = [hc_result.mejor_slate, sa_result.mejor_slate]
    if ga_result is not None:
        slates.append(ga_result.mejor_slate)

    k = max(len(s) for s in slates)

    for i in range(k):
        ad_hc = hc_result.mejor_slate[i] if i < len(hc_result.mejor_slate) else None
        ad_sa = sa_result.mejor_slate[i] if i < len(sa_result.mejor_slate) else None

        info_hc = (
            f"[ID:{ad_hc.id:>2}] {ad_hc.categoria:<12} | {ad_hc.duracion:.0f}s"
            if ad_hc else "--"
        )
        info_sa = (
            f"[ID:{ad_sa.id:>2}] {ad_sa.categoria:<12} | {ad_sa.duracion:.0f}s"
            if ad_sa else "--"
        )

        fila = [f"Slot {i + 1}", info_hc, info_sa]

        if ga_result is not None:
            ad_ga = ga_result.mejor_slate[i] if i < len(ga_result.mejor_slate) else None
            info_ga = (
                f"[ID:{ad_ga.id:>2}] {ad_ga.categoria:<12} | {ad_ga.duracion:.0f}s"
                if ad_ga else "--"
            )
            fila.append(info_ga)

        filas.append(fila)

    headers = ["Ranura (Slot)", "Hill Climbing", "Simulated Annealing"]
    if ga_result is not None:
        headers.append("Algoritmo Genético")

    print(tabulate(filas, headers=headers, tablefmt="grid", stralign="left"))

    print("\nDistribución de Categorías en el Slate Ganador:")
    print(f"  * Hill Climbing:       {formatear_distribucion_categorias(hc_result.mejor_slate)}")
    print(f"  * Simulated Annealing: {formatear_distribucion_categorias(sa_result.mejor_slate)}")
    if ga_result is not None:
        print(f"  * Algoritmo Genético:  {formatear_distribucion_categorias(ga_result.mejor_slate)}")
    print("=" * 90)


def mostrar_explicacion_diferencia(
    hc_result: HCResult,
    sa_result: SAResult,
    ga_result: GAResult | None = None,
) -> None:
    """
    Imprime una explicación analítica detallada de por qué ocurrió la diferencia
    entre los enfoques basándose en la topología de la función de fatiga,
    la combinatoria de anuncios y la teoría de algoritmos evolutivos.
    """
    pct_mejora_sa = calcular_porcentaje_mejora(hc_result.costo_final, sa_result.costo_final)
    ganancia_sa = sa_result.fitness_final - hc_result.fitness_final

    print("\n" + "=" * 90)
    print("     ANÁLISIS TEÓRICO Y JUSTIFICACIÓN DEL RENDIMIENTO COMPARATIVO")
    print("=" * 90)
    print(f"""
1. NATURALEZA DEL ESTANCAMIENTO EN HILL CLIMBING (BÚSQUEDA LOCAL):
   * Hill Climbing opera bajo una regla de transición estrictamente codiciosa (greedy):
     acepta un nuevo estado S' si y solo si Costo(S') < Costo(S).
   * En la iteración {hc_result.iteracion_estancamiento}, el algoritmo evaluó una vecindad completa
     sin hallar una mejora directa, quedando atrapado en una meseta o cima local.
   * Aceptó únicamente {hc_result.movimientos_aceptados} movimientos de mejora antes de que la penalización
     por fatiga publicitaria (gamma_fatiga) creara un valle de costo que ninguna mutación simple
     (swap o replace) pudo franquear sin empeorar temporalmente la retención.

2. MECANISMO DE ESCAPE EN SIMULATED ANNEALING (BÚSQUEDA ESTOCÁSTICA DE TRAYECTORIA):
   * Simulated Annealing implementó el criterio estocástico de Boltzmann:
     P(Aceptar) = exp(-Delta_C / T).
   * Durante su régimen de enfriamiento, aceptó {sa_result.peores_aceptadas} soluciones temporalmente
     subóptimas (peores).
   * Estos movimientos transitorios permitieron alterar simultáneamente la alternancia de categorías
     y escapar de los óptimos locales donde HC quedó varado.
   * Conforme la temperatura T descendió hacia T_min, el algoritmo transitó suavemente hacia
     una búsqueda local de afinamiento fino (explotación).
   * Ganancia neta de Simulated Annealing sobre HC: +{ganancia_sa:.2f} segundos ({'+' if pct_mejora_sa >= 0 else ''}{pct_mejora_sa:.2f}%).
""")

    if ga_result is not None:
        pct_mejora_ga = calcular_porcentaje_mejora(hc_result.costo_final, ga_result.costo_final)
        ganancia_ga = ga_result.fitness_final - hc_result.fitness_final
        diff_ga_sa = ga_result.fitness_final - sa_result.fitness_final

        print(f"""3. ALGORITMO GENÉTICO (METAHEURÍSTICA POBLACIONAL):
   * A diferencia de HC y SA (que operan sobre un único individuo en trayectoria secuencial),
     el Algoritmo Genético mantiene una POBLACIÓN de {ga_result.poblacion_tamano} slates simultáneos.
   * Exploración Paralela y Bloques de Construcción (Building Blocks):
     Mediante el cruce (Crossover) recombina secuencias prometedoras de diferentes padres,
     combinando afinidades altas de distintas categorías sin violar la restricción de ranuras.
   * Supervivencia del Más Apto: La selección por torneo ejerció una presión selectiva constante,
     mientras que la mutación estocástica ({ga_result.mutaciones_totales} mutaciones aplicadas)
     garantizó diversidad genética continuada, impidiendo la convergencia prematura.
   * Reemplazo Generacional: En cada una de las {ga_result.generaciones_totales} generaciones,
     los peores individuos fueron reemplazados por descendientes de mayor aptitud.
   * Ganancia neta del Algoritmo Genético sobre HC: +{ganancia_ga:.2f} segundos ({'+' if pct_mejora_ga >= 0 else ''}{pct_mejora_ga:.2f}%).
   * Comparativa AG vs SA: {'+' if diff_ga_sa >= 0 else ''}{diff_ga_sa:.2f} segundos de diferencia en retención.
""")

    print("=" * 90)


def graficar_convergencia(
    hc_historial: list[float],
    sa_historial: list[float],
    ga_historial: list[float] | None = None,
    tipo: str = "ambos",
    guardar: bool = True,
    filepath: str = "convergencia_global_definitiva.png",
    iter_estancamiento_hc: int | None = None,
) -> str:
    """
    Genera y guarda una gráfica comparativa de convergencia de alta resolución
    que contrasta los métodos ejecutados (Hill Climbing vs Simulated Annealing vs Algoritmo Genético).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    # ---------------- Gráfico 1: Curva de Costo (Minimización) ----------------
    ax1.plot(hc_historial, label="Hill Climbing (Local Greedy)", color="#E63946", linewidth=2.0, alpha=0.9)
    ax1.plot(sa_historial, label="Simulated Annealing (Boltzmann)", color="#1D3557", linewidth=1.8, alpha=0.85)

    if ga_historial is not None:
        ax1.plot(ga_historial, label="Algoritmo Genético (Evolutivo)", color="#2A9D8F", linewidth=2.2, alpha=0.95)

    if iter_estancamiento_hc is not None and iter_estancamiento_hc < len(hc_historial):
        costo_estancado = hc_historial[iter_estancamiento_hc]
        ax1.scatter([iter_estancamiento_hc], [costo_estancado], color="#D62828", s=80, zorder=5)
        ax1.annotate(
            f"Estancamiento HC\n(Iter {iter_estancamiento_hc})",
            xy=(iter_estancamiento_hc, costo_estancado),
            xytext=(iter_estancamiento_hc + max(20, int(len(sa_historial) * 0.05)), costo_estancado + 8),
            arrowprops=dict(facecolor="#D62828", shrink=0.08, width=1.5, headwidth=6),
            fontsize=9,
            fontweight="bold",
            color="#D62828"
        )

    ax1.set_title("Evolución de la Función de Costo (Costo = -Fitness)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Iteración / Generación / Evaluación", fontsize=10)
    ax1.set_ylabel("Costo (Menor es mejor)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.9)

    # ---------------- Gráfico 2: Curva de Retención (Fitness en Segundos) ----------------
    hc_fitness = [-c for c in hc_historial]
    sa_fitness = [-c for c in sa_historial]

    ax2.plot(hc_fitness, label="Hill Climbing", color="#E63946", linewidth=2.0, alpha=0.9)
    ax2.plot(sa_fitness, label="Simulated Annealing", color="#1D3557", linewidth=1.8, alpha=0.85)

    final_hc = hc_fitness[-1]
    final_sa = sa_fitness[-1]
    ax2.axhline(final_hc, color="#E63946", linestyle=":", alpha=0.7, label=f"Óptimo HC: {final_hc:.1f}s")
    ax2.axhline(final_sa, color="#1D3557", linestyle=":", alpha=0.7, label=f"Óptimo SA: {final_sa:.1f}s")

    if ga_historial is not None:
        ga_fitness = [-c for c in ga_historial]
        ax2.plot(ga_fitness, label="Algoritmo Genético", color="#2A9D8F", linewidth=2.2, alpha=0.95)
        final_ga = ga_fitness[-1]
        ax2.axhline(final_ga, color="#2A9D8F", linestyle=":", alpha=0.7, label=f"Óptimo AG: {final_ga:.1f}s")

    ax2.set_title("Tiempo de Visualización Retenido (Fitness en Segundos)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Iteración / Generación / Evaluación", fontsize=10)
    ax2.set_ylabel("Segundos de Atención Retenida", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.9)

    titulo_sup = "Comparativa Global: Búsqueda Local vs Estocástica vs Algoritmo Genético" if ga_historial else "Comparativa de Convergencia: Hill Climbing vs Simulated Annealing"
    plt.suptitle(titulo_sup, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    ruta_absoluta = os.path.abspath(filepath)
    if guardar:
        plt.savefig(filepath, bbox_inches="tight")
        print(f"\n[+] Gráfica de convergencia generada exitosamente en:\n    {ruta_absoluta}")

    plt.close(fig)
    return ruta_absoluta
