"""
Punto de Entrada Principal — Sistema Inteligente de Optimización de Anuncios Digitales.

Orquesta los módulos del proyecto:
  Módulo 1: Carga de parámetros, catálogo, usuario e inicialización de S_0.
  Módulo 2: Búsqueda Local (Hill Climbing).
  Módulo 3: Búsqueda Estocástica (Simulated Annealing).
  Módulos 5-8: Algoritmo Genético / Evolutivo.
  Módulo 9: Comparación Global Definitiva.
  Módulo 10: Satisfacción de Restricciones (CSP).
  Módulo 11: Clasificación con Discriminante Lineal (1D).
  Módulo 12: Agrupamiento No Supervisado con K-Medias (2D).
"""

import os
import sys

# Asegurar que la raíz del proyecto esté en sys.path para ejecución directa (python src/main.py)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Configurar stdout en utf-8 si la plataforma lo soporta
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src import config
from src.algorithms.hill_climbing import run_hill_climbing
from src.algorithms.simulated_annealing import run_simulated_annealing
from src.algorithms.genetic_algorithm import run_genetic_algorithm
from src.core.cost_function import calcular_costo, calcular_fitness
from src.core.csp import (
    evaluar_csp,
    mostrar_reporte_csp_individual,
    mostrar_tabla_resumen_csp,
)
from src.core.linear_discriminant import ejecutar_modulo_discriminante_lineal
from src.core.kmeans import ejecutar_modulo_kmeans
from src.utils.data_generator import (
    generar_catalogo,
    generar_perfil_usuario,
    guardar_catalogo_csv,
    guardar_perfil_json,
)
from src.utils.data_loader import (
    cargar_catalogo,
    cargar_perfil_usuario,
    generar_slate_inicial,
)
from src.utils.visualizer import (
    graficar_convergencia,
    mostrar_composicion_slates,
    mostrar_explicacion_diferencia,
    mostrar_tabla_comparativa,
)


def crear_sesion() -> dict:
    """Inicializa la estructura del estado de sesión."""
    return {
        "catalogo": None,
        "user": None,
        "slate_inicial": None,
        "costo_inicial": None,
        "fitness_inicial": None,
        "inicializado": False,
        "hc_result": None,
        "sa_result": None,
        "ga_result": None,
        "kmeans_result": None,
    }


def mostrar_encabezado_menu() -> None:
    """Muestra el menú principal con el formato profesional requerido."""
    print("\n" + "=" * 55)
    print("       SISTEMA INTELIGENTE DE OPTIMIZACIÓN")
    print("Caso de Estudio: Recomendación de Anuncios Digitales")
    print("=" * 55)
    print("1. Cargar parámetros e inicializar escenario")
    print("2. Ejecutar algoritmo: Hill Climbing (Búsqueda Local)")
    print("3. Ejecutar algoritmo: Simulated Annealing (Estocástico)")
    print("4. Ejecutar algoritmo: Algoritmo Genético (Evolutivo)")
    print("5. Ver comparación global (Módulo 9)")
    print("6. Módulo 10: Satisfacción de Restricciones (CSP)")
    print("7. Módulo 11: Clasificación con Discriminante Lineal")
    print("8. Módulo 12: Agrupamiento con K-medias")
    print("9. Salir")
    print("=" * 55)


def modulo_1_inicializar(session: dict) -> None:
    """
    Módulo 1: Carga parámetros, genera datos sintéticos si es necesario,
    crea la solución inicial S_0 compartida y presenta el problema.
    """
    print("\n" + "#" * 75)
    print("  MÓDULO 1: INICIALIZACIÓN DEL ESCENARIO DE OPTIMIZACIÓN")
    print("#" * 75)

    # 1. Contexto del mundo real
    print("""
[1] CONTEXTO DEL PROBLEMA:
    En plataformas modernas de redes sociales (TikTok, Instagram Reels, Shorts),
    el consumo de contenido es rápido y continuo. Insertar anuncios sin una
    estrategia adecuada provoca 'Ad Fatigue' (fatiga publicitaria) y abandono
    inmediato (churn) de la sesión.

[2] OBJETIVO DE OPTIMIZACIÓN:
    Diseñar una secuencia ordenada de K = 8 ranuras (slots) publicitarias a partir
    de un catálogo de 100 anuncios, maximizando el tiempo total de visualización retenido.

[3] MODELADO MATEMÁTICO DE LA FUNCIÓN DE COSTO:
    * Para cada ranura i:
        T_i(S) = Duracion(a_i) * Afinidad(u, a_i) * gamma_fatiga(S, i) * delta_posicion(i)
    * Donde:
        - Afinidad(u, a_i) in [0, 1] es la similitud coseno entre intereses y tags.
        - delta_posicion(i) = 1 / sqrt(i + 1) representa el desgaste natural de la sesión.
        - gamma_fatiga(S, i) penaliza severamente repeticiones cercanas de igual categoría.
    * Función Objetivo: Maximizar Fitness F(S) = Sum(T_i(S)) (segundos de retención).
    * Función de Costo: Minimizar Costo(S) = -F(S). (Menor costo = mayor atención).
""")

    # 2. Comprobar / generar archivos de datos
    csv_path = os.path.join(PROJECT_ROOT, "data", "ads_catalog.csv")
    json_path = os.path.join(PROJECT_ROOT, "data", "user_profile.json")

    if not os.path.exists(csv_path) or not os.path.exists(json_path):
        print(f"[*] Generando catálogo sintético y perfil de usuario con seed={config.RANDOM_SEED}...")
        catalogo_gen = generar_catalogo(
            num_anuncios=config.NUM_ADS_CATALOG,
            seed=config.RANDOM_SEED
        )
        user_gen = generar_perfil_usuario(seed=config.RANDOM_SEED)
        guardar_catalogo_csv(catalogo_gen, csv_path)
        guardar_perfil_json(user_gen, json_path)
        print("    Archivos 'data/ads_catalog.csv' y 'data/user_profile.json' creados con éxito.")

    # 3. Cargar datos
    catalogo = cargar_catalogo(csv_path)
    user = cargar_perfil_usuario(json_path)

    # 4. Generar estado inicial S_0 idéntico para los algoritmos
    slate_inicial = generar_slate_inicial(
        catalogo=catalogo,
        k=config.K_SLOTS,
        seed=config.RANDOM_SEED
    )
    costo_ini = calcular_costo(slate_inicial, user, config.FATIGUE_LAMBDA)
    fitness_ini = calcular_fitness(slate_inicial, user, config.FATIGUE_LAMBDA)

    # 5. Guardar en sesión
    session["catalogo"] = catalogo
    session["user"] = user
    session["slate_inicial"] = slate_inicial
    session["costo_inicial"] = costo_ini
    session["fitness_inicial"] = fitness_ini
    session["inicializado"] = True
    session["hc_result"] = None
    session["sa_result"] = None
    session["ga_result"] = None

    # 6. Mostrar resumen
    print("-" * 75)
    print(f"  Usuario objetivo: {user.nombre} (ID: {user.id})")
    print(f"  Catálogo cargado: {len(catalogo)} anuncios disponibles de {len(config.CATEGORIES)} categorías.")
    print(f"  Slots de la sesión: K = {config.K_SLOTS}")
    print("  Solución inicial S_0 generada con éxito:")
    print(f"    * Costo inicial:   {costo_ini:.4f}")
    print(f"    * Fitness inicial: {fitness_ini:.2f} segundos ({fitness_ini / 60:.2f} min) de retención estimada.")
    print("-" * 75)
    print("  Detalle de slots en S_0:")
    for i, ad in enumerate(slate_inicial.anuncios):
        print(f"    Slot {i + 1}: [ID:{ad.id:>2d}] {ad.categoria:<14} | {ad.titulo:<22} | Dur: {ad.duracion:4.1f}s")
    print("-" * 75)
    print("[OK] Escenario inicializado correctamente. S_0 queda listo para competir.")


def modulo_2_hill_climbing(session: dict) -> None:
    """
    Módulo 2: Ejecuta Hill Climbing desde la solución inicial S_0.
    """
    if not session["inicializado"]:
        print("\n[!] ALERTA: Primero debe inicializar el escenario (Opción 1).")
        return

    print("\n" + "#" * 75)
    print("  MÓDULO 2: BÚSQUEDA LOCAL -- HILL CLIMBING")
    print("#" * 75)

    s0_copia = session["slate_inicial"].copy()

    hc_result = run_hill_climbing(
        slate_inicial=s0_copia,
        catalogo=session["catalogo"],
        user=session["user"],
        lambda_fatiga=config.FATIGUE_LAMBDA,
        max_iters=config.HC_MAX_ITERS,
        max_stagnant=config.HC_MAX_STAGNANT_ITERS,
        operadores=config.NEIGHBOR_OPERATORS,
        seed=config.RANDOM_SEED,
        verbose=True,
    )

    session["hc_result"] = hc_result
    print("\n[OK] Ejecución de Hill Climbing finalizada y registrada en sesión.")


def modulo_3_simulated_annealing(session: dict) -> None:
    """
    Módulo 3: Ejecuta Simulated Annealing desde la misma solución inicial S_0.
    """
    if not session["inicializado"]:
        print("\n[!] ALERTA: Primero debe inicializar el escenario (Opción 1).")
        return

    print("\n" + "#" * 75)
    print("  MÓDULO 3: BÚSQUEDA ESTOCÁSTICA -- SIMULATED ANNEALING")
    print("#" * 75)

    s0_copia = session["slate_inicial"].copy()

    sa_result = run_simulated_annealing(
        slate_inicial=s0_copia,
        catalogo=session["catalogo"],
        user=session["user"],
        lambda_fatiga=config.FATIGUE_LAMBDA,
        t_inicial=config.SA_TEMP_INITIAL,
        alpha=config.SA_ALPHA,
        t_min=config.SA_TEMP_MIN,
        iters_por_temp=config.SA_ITERATIONS_PER_TEMP,
        operadores=config.SA_NEIGHBOR_OPERATORS,
        seed=config.RANDOM_SEED,
        verbose=True,
    )

    session["sa_result"] = sa_result
    print("\n[OK] Ejecución de Simulated Annealing finalizada y registrada en sesión.")


def modulo_ga_evolutivo(session: dict) -> None:
    """
    Módulos 5, 6, 7 y 8: Ejecuta el Algoritmo Genético (Algoritmo Evolutivo).
    """
    if not session["inicializado"]:
        print("\n[!] ALERTA: Primero debe inicializar el escenario (Opción 1).")
        return

    print("\n" + "#" * 75)
    print("  MÓDULOS 5-8: ALGORITMO GENÉTICO (ALGORITMO EVOLUTIVO)")
    print("#" * 75)

    s0_copia = session["slate_inicial"].copy()

    ga_result = run_genetic_algorithm(
        catalogo=session["catalogo"],
        user=session["user"],
        slate_inicial=s0_copia,
        tamano_poblacion=config.GA_POPULATION_SIZE,
        generaciones=config.GA_GENERATIONS,
        prob_cruce=config.GA_CROSSOVER_RATE,
        prob_mutacion=config.GA_MUTATION_RATE,
        k_torneo=config.GA_TOURNAMENT_SIZE,
        elitismo=config.GA_ELITISM_COUNT,
        metodo_seleccion=config.GA_SELECTION_METHOD,
        lambda_fatiga=config.FATIGUE_LAMBDA,
        seed=config.RANDOM_SEED,
        verbose=True,
    )

    session["ga_result"] = ga_result
    print("\n[OK] Ejecución del Algoritmo Genético finalizada y registrada en sesión.")


def modulo_comparacion_global(session: dict) -> None:
    """
    Módulo 9: Comparación Global Definitiva.
    Muestra los resultados de los tres enfoques sobre el mismo escenario:
      1. Hill Climbing (Óptimo local de referencia).
      2. Simulated Annealing (Búsqueda estocástica con temperatura).
      3. Algoritmo Genético (Mejor resultado global tras G generaciones de evolución).
    """
    if not session["inicializado"]:
        print("\n[!] ALERTA: Debe inicializar los parámetros y el escenario primero (Opción 1).")
        return

    hc = session.get("hc_result")
    sa = session.get("sa_result")
    ga = session.get("ga_result")

    # Validación de ejecución
    ejecutados = sum(x is not None for x in [hc, sa, ga])
    if ejecutados == 0:
        print("\n" + "!" * 75)
        print("  [!] ERROR: Ningún algoritmo se ha ejecutado aún en la sesión actual.")
        print("      Por favor, ejecute:")
        print("        - Opción 2: Hill Climbing")
        print("        - Opción 3: Simulated Annealing")
        print("        - Opción 4: Algoritmo Genético")
        print("      antes de solicitar la comparación definitiva.")
        print("!" * 75)
        return

    if hc is None or sa is None:
        print("\n" + "!" * 75)
        print("  [!] ALERTA: Para una comparación válida se requiere al menos")
        print("      Hill Climbing (Opción 2) y Simulated Annealing (Opción 3).")
        if hc is None:
            print("      -> Falta ejecutar: Hill Climbing.")
        if sa is None:
            print("      -> Falta ejecutar: Simulated Annealing.")
        print("!" * 75)
        return

    if ga is None:
        print("\n" + "*" * 75)
        print("  [*] NOTA: El Algoritmo Genético (Opción 4) aún no ha sido ejecutado.")
        print("      Mostrando comparativa parcial HC vs SA. Para el Módulo 9 completo,")
        print("      ejecute la Opción 4.")
        print("*" * 75)

    print("\n" + "#" * 75)
    print("  MÓDULO 9: COMPARACIÓN GLOBAL DEFINITIVA")
    print("#" * 75)

    # 1. Tabla comparativa de métricas
    mostrar_tabla_comparativa(
        hc_result=hc,
        sa_result=sa,
        costo_inicial=session["costo_inicial"],
        fitness_inicial=session["fitness_inicial"],
        ga_result=ga,
    )

    # 2. Comparativa de composición de la secuencia final
    mostrar_composicion_slates(hc, sa, ga_result=ga)

    # 3. Explicación analítica fundada en el modelado del terreno
    mostrar_explicacion_diferencia(hc, sa, ga_result=ga)

    # 4. Opción para generar el gráfico de convergencia
    print("-" * 80)
    try:
        opcion_grafica = input("¿Desea generar y guardar el gráfico de convergencia (PNG)? [S/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        opcion_grafica = "s"

    if opcion_grafica in ("", "s", "si", "y", "yes"):
        filepath = os.path.join(PROJECT_ROOT, "convergencia_global_definitiva.png")
        graficar_convergencia(
            hc_historial=hc.historial_costos,
            sa_historial=sa.historial_costos,
            ga_historial=ga.historial_costos if ga else None,
            tipo="ambos",
            guardar=True,
            filepath=filepath,
            iter_estancamiento_hc=hc.iteracion_estancamiento,
        )


def modulo_10_csp(session: dict) -> None:
    """
    Módulo 10: Problema de Satisfacción de Restricciones (CSP).
    Verifica si las mejores soluciones de Hill Climbing, Simulated Annealing
    y Algoritmo Genético cumplen con las restricciones unarias, binarias y globales.
    """
    if not session["inicializado"]:
        print("\n[!] ALERTA: Debe inicializar los parámetros y el escenario primero (Opción 1).")
        return

    print("\n" + "#" * 75)
    print("  MÓDULO 10: PROBLEMA DE SATISFACCIÓN DE RESTRICCIONES (CSP)")
    print("#" * 75)

    print(f"""
[1] MODELADO DEL CASO DE ESTUDIO COMO CSP:
    * Variables (X): K = {config.K_SLOTS} ranuras publicitarias [S_1, S_2, ..., S_8].
    * Dominios (D):  Catálogo completo de {len(session['catalogo'])} anuncios A = {{a_0, ..., a_99}}.
    * Restricciones (C):
        - Unaria:   Hook inicial en Slot 1 -> duracion(S_1) <= {config.CSP_MAX_DURACION_SLOT1:.1f}s.
        - Binaria:  No repetición contigua -> categoria(S_i) != categoria(S_{{i+1}}).
        - Global 1: Presupuesto total de duración -> sum(duracion) <= {config.CSP_MAX_DURACION_TOTAL:.1f}s ({config.CSP_MAX_DURACION_TOTAL / 60:.1f} min).
        - Global 2: Diversidad absoluta (AllDifferent) -> Anuncios únicos sin repetición de ID.
""")

    hc = session.get("hc_result")
    sa = session.get("sa_result")
    ga = session.get("ga_result")

    soluciones_a_evaluar = []
    if hc is not None:
        soluciones_a_evaluar.append(("Hill Climbing", hc.mejor_slate))
    if sa is not None:
        soluciones_a_evaluar.append(("Simulated Annealing", sa.mejor_slate))
    if ga is not None:
        soluciones_a_evaluar.append(("Algoritmo Genético", ga.mejor_slate))

    if not soluciones_a_evaluar:
        print("  [!] NOTA: Ningún algoritmo de optimización se ha ejecutado aún.")
        print("      Evaluando la Solución Inicial S_0 como referencia de factibilidad:")
        res_s0 = evaluar_csp(session["slate_inicial"])
        mostrar_reporte_csp_individual("Solución Inicial (S_0)", session["slate_inicial"], res_s0)
        print("\n  [*] Sugerencia: Ejecute las opciones 2, 3 y 4 del menú y vuelva a ingresar a esta opción")
        print("      para auditar las soluciones óptimas generadas por cada metaheurística.")
        return

    evaluaciones = {}
    for nombre, slate in soluciones_a_evaluar:
        res = evaluar_csp(slate)
        evaluaciones[nombre] = (slate, res)
        mostrar_reporte_csp_individual(nombre, slate, res)

    # Mostrar tabla resumen comparativa
    mostrar_tabla_resumen_csp(evaluaciones)

    # Verificación de completitud
    faltantes = []
    if hc is None:
        faltantes.append("Hill Climbing (Opción 2)")
    if sa is None:
        faltantes.append("Simulated Annealing (Opción 3)")
    if ga is None:
        faltantes.append("Algoritmo Genético (Opción 4)")

    if faltantes:
        print("\n  [*] Algoritmos pendientes por ejecutar para auditoría completa:")
        for f in faltantes:
            print(f"      - {f}")
    else:
        print("\n  [OK] Auditoría CSP completa: Los tres algoritmos fueron evaluados contra las restricciones duras.")


def modulo_11_discriminante_lineal(session: dict) -> None:
    """
    Módulo 11: Clasificación con Discriminante Lineal (1D - Media de las Medias).
    """
    if not session["inicializado"]:
        print("\n[!] ALERTA: Debe inicializar los parámetros y el escenario primero (Opción 1).")
        return

    ejecutar_modulo_discriminante_lineal(
        catalogo=session["catalogo"],
        user=session["user"],
    )


def modulo_12_kmeans(session: dict) -> None:
    """
    Módulo 12: Agrupamiento No Supervisado con K-Medias (2D).
    Si el escenario aún no se inicializó en la Opción 1, carga automáticamente
    los datos respaldados en data/kmeans_ads_data.csv.
    """
    if not session["inicializado"]:
        print(
            "\n[*] NOTA: El escenario (Opción 1) no ha sido inicializado en esta sesión.\n"
            f"    Cargando datos automáticamente desde '{config.KMEANS_DATA_FILE}'..."
        )

    resultado = ejecutar_modulo_kmeans(
        catalogo=session["catalogo"],
        user=session["user"],
    )
    session["kmeans_result"] = resultado


def main() -> None:
    """Bucle principal de la aplicación de consola."""
    session = crear_sesion()

    while True:
        mostrar_encabezado_menu()
        try:
            opcion = input("Seleccione una opción: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nSaliendo del sistema...")
            break

        if opcion == "1":
            modulo_1_inicializar(session)
        elif opcion == "2":
            modulo_2_hill_climbing(session)
        elif opcion == "3":
            modulo_3_simulated_annealing(session)
        elif opcion == "4":
            modulo_ga_evolutivo(session)
        elif opcion == "5":
            modulo_comparacion_global(session)
        elif opcion == "6":
            modulo_10_csp(session)
        elif opcion == "7":
            modulo_11_discriminante_lineal(session)
        elif opcion == "8":
            modulo_12_kmeans(session)
        elif opcion == "9":
            print("\nGracias por utilizar el Sistema Inteligente de Optimización. Hasta pronto.\n")
            sys.exit(0)
        else:
            print("\n[!] Opción inválida. Por favor seleccione un número del 1 al 9.")


if __name__ == "__main__":
    main()
