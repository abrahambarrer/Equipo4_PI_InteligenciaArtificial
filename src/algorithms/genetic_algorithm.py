"""
Módulo: Algoritmo Genético (Algoritmo Evolutivo).

Implementa la metaheurística poblacional bio-inspirada para la optimización de la
parrilla (slate) de anuncios digitales:
"""

from dataclasses import dataclass, field
import numpy as np

from src.models.ad import Ad
from src.models.user import UserProfile
from src.models.slate import Slate
from src.core.cost_function import calcular_costo, calcular_fitness
from src.core.neighborhood import swap, replace, invert
from src import config


@dataclass
class GAResult:
    """Resultado completo de una ejecución del Algoritmo Genético."""
    mejor_slate: Slate
    costo_final: float
    fitness_final: float
    generaciones_totales: int
    evaluaciones_costo: int
    poblacion_tamano: int
    tasa_cruce: float
    tasa_mutacion: float
    historial_costos: list[float] = field(default_factory=list)              # Mejor costo por generación
    historial_fitness: list[float] = field(default_factory=list)             # Mejor fitness por generación
    historial_promedio_fitness: list[float] = field(default_factory=list)    # Fitness promedio por gen
    historial_peor_fitness: list[float] = field(default_factory=list)        # Peor fitness por gen
    generacion_mejor_hallazgo: int = 0
    poblacion_inicial_resumen: list[dict] = field(default_factory=list)
    mutaciones_totales: int = 0
    cruces_totales: int = 0

# INICIALIZACIÓN DE LA POBLACIÓN

def generar_individuo_aleatorio(catalogo: list[Ad], k: int, rng: np.random.Generator) -> Slate:
    """
    Genera un individuo (cromosoma) seleccionando K anuncios aleatorios del catálogo
    sin duplicados internos.
    """
    indices = rng.choice(len(catalogo), size=k, replace=False)
    anuncios = [catalogo[i] for i in indices]
    return Slate(anuncios)


def inicializar_poblacion(
    catalogo: list[Ad],
    tamano_poblacion: int,
    k: int,
    slate_inicial: Slate | None = None,
    rng: np.random.Generator | None = None,
) -> list[Slate]:
    """
    Generar población inicial de N individuos.
    
    Si se proporciona un slate_inicial (S_0 compartido del Módulo 1), se incluye
    como el individuo 0 para asegurar igualdad de condiciones de partida con HC y SA.
    Los N-1 individuos restantes son generados aleatoriamente del catálogo.
    """
    if rng is None:
        rng = np.random.default_rng(config.RANDOM_SEED)

    poblacion: list[Slate] = []

    # Incluir la solución base S_0 si está disponible
    if slate_inicial is not None:
        poblacion.append(slate_inicial.copy())

    # Generar el resto de la población
    while len(poblacion) < tamano_poblacion:
        nuevo_ind = generar_individuo_aleatorio(catalogo, k, rng)
        poblacion.append(nuevo_ind)

    return poblacion


def evaluar_poblacion(
    poblacion: list[Slate],
    user: UserProfile,
    lambda_fatiga: float,
) -> tuple[list[float], list[float]]:
    """
    Calcula el fitness y costo de cada individuo en la población.
    Retorna (lista_fitness, lista_costos).
    """
    fitnesses: list[float] = []
    costos: list[float] = []
    for ind in poblacion:
        f = calcular_fitness(ind, user, lambda_fatiga)
        c = -f
        fitnesses.append(f)
        costos.append(c)
    return fitnesses, costos

# SELECCIÓN DE PADRES (SUPERVIVENCIA DEL MÁS APTO)

def seleccion_por_torneo(
    poblacion: list[Slate],
    fitnesses: list[float],
    k_torneo: int,
    rng: np.random.Generator,
) -> Slate:
    """
    Selecciona un individuo usando selección por torneo.
    Elige k_torneo individuos al azar y selecciona al de mayor fitness.
    """
    n = len(poblacion)
    participantes_indices = rng.choice(n, size=min(k_torneo, n), replace=False)
    mejor_idx = max(participantes_indices, key=lambda idx: fitnesses[idx])
    return poblacion[mejor_idx].copy()


def seleccion_por_ruleta(
    poblacion: list[Slate],
    fitnesses: list[float],
    rng: np.random.Generator,
) -> Slate:
    """
    Selecciona un individuo proporcional a su fitness relativo (ruleta).
    Ajusta la base con el mínimo para garantizar probabilidades no negativas.
    """
    min_f = min(fitnesses)
    scores_ajustados = np.array([f - min_f + 1e-4 for f in fitnesses], dtype=float)
    total = np.sum(scores_ajustados)
    if total <= 0:
        return rng.choice(poblacion).copy()
    probabilidades = scores_ajustados / total
    idx_elegido = rng.choice(len(poblacion), p=probabilidades)
    return poblacion[idx_elegido].copy()


def seleccionar_padres(
    poblacion: list[Slate],
    fitnesses: list[float],
    num_padres: int,
    metodo: str = "torneo",
    k_torneo: int = 3,
    rng: np.random.Generator | None = None,
) -> list[Slate]:
    """
    Seleccionar dinámicamente 'num_padres' de la población actual
    utilizando el método especificado ('torneo' o 'ruleta').
    """
    if rng is None:
        rng = np.random.default_rng()

    padres: list[Slate] = []
    for _ in range(num_padres):
        if metodo == "ruleta":
            padre = seleccion_por_ruleta(poblacion, fitnesses, rng)
        else:
            padre = seleccion_por_torneo(poblacion, fitnesses, k_torneo, rng)
        padres.append(padre)
    return padres

# OPERADORES GENÉTICOS (CRUCE Y MUTACIÓN)

def reparar_slate_descendiente(
    anuncios_parciales: list[Ad],
    donante: Slate,
    catalogo: list[Ad],
    corte: int,
    k: int,
    rng: np.random.Generator,
) -> Slate:
    """
    Garantiza que la descendencia sea un Slate válido de K ranuras
    sin IDs de anuncios repetidos. Preserva la estructura posicional
    explorando el donante desde el punto de corte en adelante.
    """
    ids_usados = {ad.id for ad in anuncios_parciales}
    anuncios_finales = list(anuncios_parciales)

    # 1. Completar con anuncios del donante preservando localidad posicional
    candidatos_donante = list(donante.anuncios[corte:]) + list(donante.anuncios[:corte])
    for ad in candidatos_donante:
        if len(anuncios_finales) >= k:
            break
        if ad.id not in ids_usados:
            anuncios_finales.append(ad)
            ids_usados.add(ad.id)

    # 2. Si todavía faltan para llegar a K, tomar del catálogo general
    if len(anuncios_finales) < k:
        candidatos = [ad for ad in catalogo if ad.id not in ids_usados]
        faltantes = k - len(anuncios_finales)
        if len(candidatos) >= faltantes:
            elegidos = rng.choice(candidatos, size=faltantes, replace=False)
            anuncios_finales.extend(elegidos)
        else:
            anuncios_finales.extend(candidatos)

    return Slate(anuncios_finales[:k])


def cruce_un_punto(
    padre1: Slate,
    padre2: Slate,
    catalogo: list[Ad],
    rng: np.random.Generator,
) -> tuple[Slate, Slate]:
    """
    Cruce de un punto con reparación de unicidad y preservación posicional.
    Divide el cromosoma en un punto de corte c y recombina preservando bloques.
    """
    k = len(padre1)
    if k <= 1:
        return padre1.copy(), padre2.copy()

    # Seleccionar punto de corte aleatorio en [1, k-1]
    corte = int(rng.integers(1, k))

    # Segmentos iniciales de cada padre
    segmento1 = padre1.anuncios[:corte]
    segmento2 = padre2.anuncios[:corte]

    # Recombinar con reparación para garantizar no duplicados
    hijo1 = reparar_slate_descendiente(segmento1, padre2, catalogo, corte, k, rng)
    hijo2 = reparar_slate_descendiente(segmento2, padre1, catalogo, corte, k, rng)

    return hijo1, hijo2


def aplicar_mutacion(
    slate: Slate,
    catalogo: list[Ad],
    prob_mutacion: float,
    rng: np.random.Generator,
) -> tuple[Slate, bool, str]:
    """
    Mutación de baja probabilidad para evitar el estancamiento.
    Aplica una de 3 mutaciones: Swap, Replace o Invert.
    """
    if rng.random() > prob_mutacion:
        return slate.copy(), False, "ninguna"

    tipo_mutacion = rng.choice(["swap", "replace", "invert"])

    if tipo_mutacion == "swap":
        mutado = swap(slate, rng)
    elif tipo_mutacion == "replace":
        mutado = replace(slate, catalogo, rng)
    else:
        mutado = invert(slate, rng)

    return mutado, True, str(tipo_mutacion)

# CICLO GENERACIONAL Y REEMPLAZO

def run_genetic_algorithm(
    catalogo: list[Ad],
    user: UserProfile,
    slate_inicial: Slate | None = None,
    tamano_poblacion: int = config.GA_POPULATION_SIZE,
    generaciones: int = config.GA_GENERATIONS,
    prob_cruce: float = config.GA_CROSSOVER_RATE,
    prob_mutacion: float = config.GA_MUTATION_RATE,
    k_torneo: int = config.GA_TOURNAMENT_SIZE,
    elitismo: int = config.GA_ELITISM_COUNT,
    metodo_seleccion: str = config.GA_SELECTION_METHOD,
    lambda_fatiga: float = config.FATIGUE_LAMBDA,
    seed: int = config.RANDOM_SEED,
    verbose: bool = True,
) -> GAResult:
    """
    EjecutarAlgoritmo Genético completo a lo largo de G generaciones.
    
    Implementa:
      - Inicialización y reporte de Gen 0
      - Selección de padres por torneo/ruleta
      - Cruce y mutación (Módulo 7)
      - Reemplazo de los peores individuos y evolución visible (Módulo 8)
    """
    rng = np.random.default_rng(seed)
    k_slots = len(slate_inicial) if slate_inicial is not None else config.K_SLOTS

    # INICIALIZACIÓN DE LA POBLACIÓN (GENERACIÓN 0)

    poblacion = inicializar_poblacion(
        catalogo=catalogo,
        tamano_poblacion=tamano_poblacion,
        k=k_slots,
        slate_inicial=slate_inicial,
        rng=rng,
    )

    fitnesses, costos = evaluar_poblacion(poblacion, user, lambda_fatiga)
    evaluaciones = len(poblacion)

    # Identificar el mejor individuo de la Generación 0
    mejor_idx_gen0 = int(np.argmax(fitnesses))
    mejor_slate_global = poblacion[mejor_idx_gen0].copy()
    mejor_fitness_global = fitnesses[mejor_idx_gen0]
    mejor_costo_global = costos[mejor_idx_gen0]
    generacion_mejor_hallazgo = 0

    # Resumen de Gen 0
    resumen_gen0 = []
    for idx, (f, c) in enumerate(zip(fitnesses, costos)):
        resumen_gen0.append({
            "individuo_id": idx,
            "fitness": f,
            "costo": c,
            "categorias": [ad.categoria for ad in poblacion[idx].anuncios],
        })

    # Historiales
    historial_costos = [mejor_costo_global]
    historial_fitness = [mejor_fitness_global]
    historial_promedio_fitness = [float(np.mean(fitnesses))]
    historial_peor_fitness = [float(np.min(fitnesses))]

    if verbose:
        print("=" * 75)
        print("       ALGORITMO GENETICO -- EVOLUCION POBLACIONAL DE ANUNCIOS")
        print("=" * 75)
        print("  PARAMETROS EVOLUTIVOS:")
        print(f"    * Poblacion (N):          {tamano_poblacion} individuos")
        print(f"    * Generaciones (G):       {generaciones} ciclos")
        print(f"    * Tasa de Cruce (Pc):      {prob_cruce * 100:.1f} %")
        print(f"    * Tasa de Mutacion (Pm):   {prob_mutacion * 100:.1f} %")
        print(f"    * Seleccion de Padres:    {metodo_seleccion.capitalize()} (k = {k_torneo})")
        print(f"    * Elitismo:               {elitismo} mejores preservados")
        print(f"    * Factor de Fatiga (lambda): {lambda_fatiga}")
        print(f"    * Semilla (Seed):         {seed}")
        print("-" * 75)
        print("\n" + "#" * 75)
        print("  MODULO 5: ESTADO INICIAL DE LA POBLACION (GENERACION 0)")
        print("#" * 75)
        print(f"  Poblacion generada: {tamano_poblacion} individuos con K = {k_slots} slots cada uno.")
        print("  Estadisticas Iniciales (Gen 0):")
        print(f"    * Mejor Fitness Inicial:  {mejor_fitness_global:.4f} s  (Costo: {mejor_costo_global:.4f})")
        print(f"    * Fitness Promedio:       {np.mean(fitnesses):.4f} s")
        print(f"    * Peor Fitness Inicial:   {np.min(fitnesses):.4f} s  (Costo: {np.max(costos):.4f})")
        print(f"    * Mejor Individuo Gen 0:  Individuo #{mejor_idx_gen0}")
        print("-" * 75)
        print("  Detalle de anuncios del Mejor Individuo de la Generacion 0:")
        for i, ad in enumerate(mejor_slate_global.anuncios):
            print(f"    Slot {i + 1}: [ID:{ad.id:>2d}] {ad.categoria:<14} | {ad.titulo:<24} | Dur: {ad.duracion:4.1f}s")
        print("-" * 75)
        print("\n" + "#" * 75)
        print("  MODULO 8: CICLO GENERACIONAL Y REEMPLAZO EVOLUTIVO")
        print("#" * 75)
        print(f"  {'Gen':>4} | {'Mejor Fitness':>14} | {'Costo Mejor':>12} | {'Promedio':>10} | {'Peor':>10} | {'Mejora':>8}")
        print("-" * 75)
        print(
            f"  {0:>4d} | {mejor_fitness_global:>12.2f} s | {mejor_costo_global:>12.4f} | "
            f"{np.mean(fitnesses):>8.2f} s | {np.min(fitnesses):>8.2f} s | {'Base':>8}"
        )

    # BUCLE EVOLUTIVO DE G GENERACIONES

    cruces_totales = 0
    mutaciones_totales = 0

    for gen in range(1, generaciones + 1):
        # 1. Selección de Padres
        num_hijos_a_generar = tamano_poblacion - elitismo
        padres_seleccionados = seleccionar_padres(
            poblacion=poblacion,
            fitnesses=fitnesses,
            num_padres=num_hijos_a_generar * 2,
            metodo=metodo_seleccion,
            k_torneo=k_torneo,
            rng=rng,
        )

        # 2. Cruce y Mutación
        descendencia: list[Slate] = []
        for i in range(0, len(padres_seleccionados), 2):
            if len(descendencia) >= num_hijos_a_generar:
                break

            p1 = padres_seleccionados[i]
            p2 = padres_seleccionados[(i + 1) % len(padres_seleccionados)]

            # Operador de Cruce
            if rng.random() < prob_cruce:
                h1, h2 = cruce_un_punto(p1, p2, catalogo, rng)
                cruces_totales += 1
            else:
                h1, h2 = p1.copy(), p2.copy()

            # Operador de Mutación
            h1_mut, muto1, _ = aplicar_mutacion(h1, catalogo, prob_mutacion, rng)
            h2_mut, muto2, _ = aplicar_mutacion(h2, catalogo, prob_mutacion, rng)

            if muto1:
                mutaciones_totales += 1
            if muto2:
                mutaciones_totales += 1

            descendencia.append(h1_mut)
            if len(descendencia) < num_hijos_a_generar:
                descendencia.append(h2_mut)

        # 3. Evaluación de los nuevos hijos
        fit_hijos, costos_hijos = evaluar_poblacion(descendencia, user, lambda_fatiga)
        evaluaciones += len(descendencia)

        # 4. Esquema de Reemplazo
        # Reemplazar a los peores individuos de la población:
        # Combinamos la población actual con la descendencia y conservamos a los
        # N mejores individuos de la unión (esquema (mu + lambda) elitista estricto).
        poblacion_combinada = poblacion + descendencia
        fitness_combinado = fitnesses + fit_hijos
        costos_combinados = costos + costos_hijos

        # Ordenar índices por fitness descendente (mayor fitness primero)
        indices_ordenados = np.argsort(fitness_combinado)[::-1]
        mejores_indices = indices_ordenados[:tamano_poblacion]

        # Nueva población para la siguiente generación
        poblacion = [poblacion_combinada[idx].copy() for idx in mejores_indices]
        fitnesses = [float(fitness_combinado[idx]) for idx in mejores_indices]
        costos = [float(costos_combinados[idx]) for idx in mejores_indices]

        # Actualizar mejor individuo global
        mejor_gen_idx = 0  # Ya que la lista está ordenada descendente
        mejor_fit_gen = fitnesses[mejor_gen_idx]
        mejor_costo_gen = costos[mejor_gen_idx]

        if mejor_fit_gen > mejor_fitness_global:
            mejor_fitness_global = mejor_fit_gen
            mejor_costo_global = mejor_costo_gen
            mejor_slate_global = poblacion[mejor_gen_idx].copy()
            generacion_mejor_hallazgo = gen
            mejora_str = f"+{mejor_fitness_global - historial_fitness[-1]:.2f}s"
        else:
            mejora_str = "="

        promedio_fit = float(np.mean(fitnesses))
        peor_fit = float(np.min(fitnesses))

        historial_costos.append(mejor_costo_global)
        historial_fitness.append(mejor_fitness_global)
        historial_promedio_fitness.append(promedio_fit)
        historial_peor_fitness.append(peor_fit)

        # Mostrar progreso visible en consola
        if verbose:
            debe_imprimir = (
                gen == 1 or
                gen % 5 == 0 or
                gen == generaciones or
                mejora_str != "="
            )
            if debe_imprimir:
                print(
                    f"  {gen:>4d} | {mejor_fitness_global:>12.2f} s | {mejor_costo_global:>12.4f} | "
                    f"{promedio_fit:>8.2f} s | {peor_fit:>8.2f} s | {mejora_str:>8}"
                )

    # RESUMEN FINAL DEL ALGORITMO GENÉTICO

    if verbose:
        print("-" * 75)
        print("\n" + "=" * 75)
        print("       RESULTADO FINAL -- ALGORITMO GENETICO (EVOLUTIVO)")
        print("=" * 75)
        print(f"  Mejor Slate Encontrado:       {mejor_slate_global}")
        print(f"  Costo Final Minimo:           {mejor_costo_global:.4f}")
        print(f"  Fitness Final (Retencion):    {mejor_fitness_global:.4f} segundos ({mejor_fitness_global / 60:.2f} min)")
        print(f"  Generacion del Hallazgo:      Gen {generacion_mejor_hallazgo} de {generaciones}")
        print(f"  Total Generaciones:           {generaciones}")
        print(f"  Total Evaluaciones de Costo:  {evaluaciones}")
        print(f"  Cruces Geneticos Realizados:  {cruces_totales}")
        print(f"  Mutaciones Aplicadas:         {mutaciones_totales}")
        print()
        print("  Composicion del Slate Optimo Evolutivo:")
        for i, ad in enumerate(mejor_slate_global.anuncios):
            print(
                f"    Slot {i + 1}: [ID:{ad.id:>3d}] {ad.titulo:<30s}  "
                f"Cat: {ad.categoria:<14s}  Dur: {ad.duracion:.1f}s"
            )
        print("=" * 75)

    return GAResult(
        mejor_slate=mejor_slate_global,
        costo_final=mejor_costo_global,
        fitness_final=mejor_fitness_global,
        generaciones_totales=generaciones,
        evaluaciones_costo=evaluaciones,
        poblacion_tamano=tamano_poblacion,
        tasa_cruce=prob_cruce,
        tasa_mutacion=prob_mutacion,
        historial_costos=historial_costos,
        historial_fitness=historial_fitness,
        historial_promedio_fitness=historial_promedio_fitness,
        historial_peor_fitness=historial_peor_fitness,
        generacion_mejor_hallazgo=generacion_mejor_hallazgo,
        poblacion_inicial_resumen=resumen_gen0,
        mutaciones_totales=mutaciones_totales,
        cruces_totales=cruces_totales,
    )
