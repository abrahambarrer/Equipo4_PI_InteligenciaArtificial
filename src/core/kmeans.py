"""
Módulo 12: Agrupamiento No Supervisado con K-Medias (2D).

Implementa el algoritmo K-Medias en dos dimensiones para segmentar anuncios
digitales del catálogo en k=3 (o k=2) clústeres:
  * Atributo X: Duración del anuncio en segundos (rango 10 a 60 s).
  * Atributo Y: Porcentaje de afinidad con el usuario (afinidad_coseno * 100,
                rango 0 a 100 %) para equilibrar escalas en la distancia euclidiana.

Muestra en consola cada iteración completa (asignación de anuncios y
actualización de centroides) hasta alcanzar la convergencia, respaldando los
datos utilizados en data/kmeans_ads_data.csv.
"""

from collections import Counter
import csv
from dataclasses import dataclass, field
import math
import os
from tabulate import tabulate

from src import config
from src.models.ad import Ad
from src.models.user import UserProfile


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MIN_RECORDS_REQUIRED = 20


@dataclass
class KMeansPoint:
    """Representa un anuncio como un punto 2D para el algoritmo K-Medias."""
    id_anuncio: int
    titulo: str
    categoria: str
    x_duracion: float       # Atributo X: Duración del anuncio en segundos
    y_afinidad_pct: float   # Atributo Y: Porcentaje de afinidad con el usuario (0 - 100)
    afinidad_raw: float     # Similitud coseno original [0, 1]


@dataclass
class KMeansIterationRecord:
    """Registro detallado de una iteración de K-Medias."""
    iteracion: int
    centroides_previos: list[tuple[float, float]]
    centroides_nuevos: list[tuple[float, float]]
    clusters: list[list[tuple[KMeansPoint, float]]]  # Lista por clúster de (punto, distancia)
    desplazamiento_max: float
    convergio: bool


@dataclass
class KMeansResult:
    """Resultado consolidado de la ejecución de K-Medias 2D."""
    k: int
    puntos: list[KMeansPoint]
    centroides_iniciales: list[tuple[float, float]]
    anuncios_semilla: list[KMeansPoint]
    centroides_finales: list[tuple[float, float]]
    clusters_finales: list[list[KMeansPoint]]
    iteraciones_totales: int
    convergio: bool
    historial: list[KMeansIterationRecord] = field(default_factory=list)
    etiquetas_clusters: list[str] = field(default_factory=list)
    inercia_sse: float = 0.0
    ruta_datos: str = ""


def _resolver_ruta_datos(filepath: str | None = None) -> str:
    """Resuelve la ruta absoluta normalizada hacia el archivo CSV de respaldo en data/."""
    ruta = filepath or config.KMEANS_DATA_FILE
    if not os.path.isabs(ruta):
        ruta = os.path.join(PROJECT_ROOT, ruta)
    return os.path.normpath(ruta)


# =============================================================================
# PASO A: CARGA Y RESPALDO DE DATOS EN data/kmeans_ads_data.csv
# =============================================================================

def generar_dataset_kmeans(
    catalogo: list[Ad],
    user: UserProfile,
    num_muestras: int = config.KMEANS_NUM_SAMPLES,
    filepath: str | None = None,
) -> list[KMeansPoint]:
    """
    Extrae de forma determinística y estratificada al menos 20 anuncios del
    catálogo cruzados con el perfil del usuario, y los respalda en CSV.
    """
    num_objetivo = max(num_muestras, MIN_RECORDS_REQUIRED)
    ruta_csv = _resolver_ruta_datos(filepath)

    # Agrupar anuncios por categoría y ordenar internamente por duración e ID
    por_categoria: dict[str, list[Ad]] = {cat: [] for cat in config.CATEGORIES}
    for ad in catalogo:
        if ad.categoria in por_categoria:
            por_categoria[ad.categoria].append(ad)
        else:
            por_categoria.setdefault(ad.categoria, []).append(ad)

    seleccionados: list[Ad] = []
    ids_usados: set[int] = set()
    categorias_activas = [cat for cat, ads in por_categoria.items() if ads]
    cuota_base = max(1, num_objetivo // len(categorias_activas))

    # Selección estratificada: toma anuncios espaciados en duración por categoría
    for cat in categorias_activas:
        ads_cat = sorted(por_categoria[cat], key=lambda a: (a.duracion, a.id))
        if len(ads_cat) <= cuota_base:
            elegidos = ads_cat
        else:
            indices = [
                round(i * (len(ads_cat) - 1) / (cuota_base - 1))
                for i in range(cuota_base)
            ] if cuota_base > 1 else [0]
            elegidos = []
            for idx in indices:
                candidato = ads_cat[idx]
                if candidato.id not in ids_usados:
                    elegidos.append(candidato)
        for ad in elegidos:
            if ad.id not in ids_usados:
                seleccionados.append(ad)
                ids_usados.add(ad.id)

    # Completar si faltan registros para alcanzar num_objetivo
    if len(seleccionados) < num_objetivo:
        for ad in sorted(catalogo, key=lambda a: a.id):
            if ad.id not in ids_usados:
                seleccionados.append(ad)
                ids_usados.add(ad.id)
                if len(seleccionados) >= num_objetivo:
                    break

    seleccionados.sort(key=lambda a: a.id)

    puntos: list[KMeansPoint] = []
    for ad in seleccionados:
        afinidad_raw = user.afinidad(ad)
        afinidad_pct = round(afinidad_raw * 100.0, 2)
        puntos.append(
            KMeansPoint(
                id_anuncio=ad.id,
                titulo=ad.titulo,
                categoria=ad.categoria,
                x_duracion=float(ad.duracion),
                y_afinidad_pct=afinidad_pct,
                afinidad_raw=round(afinidad_raw, 4),
            )
        )

    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    with open(ruta_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id_anuncio",
            "titulo",
            "categoria",
            "duracion_seg",
            "afinidad_raw",
            "afinidad_pct",
        ])
        for p in puntos:
            writer.writerow([
                p.id_anuncio,
                p.titulo,
                p.categoria,
                f"{p.x_duracion:.1f}",
                f"{p.afinidad_raw:.4f}",
                f"{p.y_afinidad_pct:.2f}",
            ])

    return puntos


def cargar_datos_kmeans(
    filepath: str | None = None,
    catalogo: list[Ad] | None = None,
    user: UserProfile | None = None,
    forzar_regeneracion: bool = False,
) -> tuple[list[KMeansPoint], str, bool]:
    """
    Carga el dataset 2D desde data/kmeans_ads_data.csv.
    Si el archivo no existe (o contiene menos de 20 registros válidos), lo genera
    automáticamente desde el catálogo/usuario provistos o usando RANDOM_SEED.

    Retorna: (puntos, ruta_csv, fue_generado_ahora)
    """
    ruta_csv = _resolver_ruta_datos(filepath)

    if not forzar_regeneracion and os.path.exists(ruta_csv):
        puntos: list[KMeansPoint] = []
        with open(ruta_csv, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                afinidad_pct = float(row["afinidad_pct"])
                afinidad_raw = (
                    float(row["afinidad_raw"])
                    if "afinidad_raw" in row and row["afinidad_raw"] != ""
                    else round(afinidad_pct / 100.0, 4)
                )
                puntos.append(
                    KMeansPoint(
                        id_anuncio=int(row["id_anuncio"]),
                        titulo=row.get("titulo", f"Ad {row['id_anuncio']}"),
                        categoria=row.get("categoria", "Sin categoría"),
                        x_duracion=float(row["duracion_seg"]),
                        y_afinidad_pct=afinidad_pct,
                        afinidad_raw=afinidad_raw,
                    )
                )
        if len(puntos) >= MIN_RECORDS_REQUIRED:
            return puntos, ruta_csv, False

    # Generar automáticamente si no existía o estaba incompleto
    if catalogo is None or user is None:
        from src.utils.data_generator import generar_catalogo, generar_perfil_usuario

        catalogo = generar_catalogo(
            num_anuncios=config.NUM_ADS_CATALOG,
            seed=config.RANDOM_SEED,
        )
        user = generar_perfil_usuario(seed=config.RANDOM_SEED)

    puntos = generar_dataset_kmeans(
        catalogo=catalogo,
        user=user,
        num_muestras=config.KMEANS_NUM_SAMPLES,
        filepath=ruta_csv,
    )
    return puntos, ruta_csv, True


# =============================================================================
# PASO B: INICIALIZACIÓN DETERMINÍSTICA DE CENTROIDES
# =============================================================================

def inicializar_centroides(
    puntos: list[KMeansPoint],
    k: int = config.KMEANS_DEFAULT_K,
) -> tuple[list[tuple[float, float]], list[KMeansPoint]]:
    """
    Selecciona k anuncios reales del conjunto de datos como centroides iniciales
    de forma 100% determinista y reproducible (primero, medio y último tras
    ordenar por afinidad y duración).
    """
    if k < 2 or k > len(puntos):
        raise ValueError(
            f"Valor de k inválido ({k}). Debe estar entre 2 y {len(puntos)}."
        )

    ordenados = sorted(
        puntos,
        key=lambda p: (p.y_afinidad_pct, p.x_duracion, p.id_anuncio),
    )
    n = len(ordenados)

    if k == 2:
        indices = [0, n - 1]
    elif k == 3:
        indices = [0, n // 2, n - 1]
    else:
        indices = [round(i * (n - 1) / (k - 1)) for i in range(k)]

    semillas = [ordenados[idx] for idx in indices]
    centroides = [(p.x_duracion, p.y_afinidad_pct) for p in semillas]
    return centroides, semillas


# =============================================================================
# PASO C: DISTANCIA EUCLIDIANA 2D
# =============================================================================

def distancia_euclidiana_2d(
    punto: tuple[float, float],
    centroide: tuple[float, float],
) -> float:
    """
    Calcula la distancia euclidiana en 2D entre un punto (x, y) y un centroide (cx, cy):
        d = sqrt((x - cx)^2 + (y - cy)^2)
    """
    dx = punto[0] - centroide[0]
    dy = punto[1] - centroide[1]
    return math.sqrt(dx * dx + dy * dy)


# =============================================================================
# PASO E (AUXILIAR): PERFILADO E INTERPRETACIÓN DE CLÚSTERES
# =============================================================================

def generar_etiqueta_cluster(cx_duracion: float, cy_afinidad_pct: float) -> str:
    """
    Genera una etiqueta descriptiva de negocio a partir de las coordenadas
    finales del centroide (duración en segundos, porcentaje de afinidad).
    """
    if cx_duracion < 28.0:
        perfil_dur = "Cortos"
    elif cx_duracion <= 44.0:
        perfil_dur = "Duración media"
    else:
        perfil_dur = "Largos"

    if cy_afinidad_pct >= 65.0:
        perfil_af = "alta afinidad"
        sugerencia = "Prioritarios / Alto impacto"
    elif cy_afinidad_pct >= 42.0:
        perfil_af = "afinidad media"
        sugerencia = "Soporte / Balance de diversidad"
    else:
        perfil_af = "baja afinidad"
        sugerencia = "Limitar / Relleno anti-fatiga"

    if perfil_dur == "Cortos" and cy_afinidad_pct >= 65.0:
        sugerencia = "Ideales para Hook inicial (Slot 1)"

    return f"{perfil_dur} de {perfil_af} ({sugerencia})"


# =============================================================================
# PASO D: CICLO ITERATIVO DE K-MEDIAS
# =============================================================================

def _imprimir_iteracion_consola(registro: KMeansIterationRecord) -> None:
    """Imprime en consola las asignaciones y actualización de centroides de una iteración."""
    print("\n" + "=" * 80)
    print(f"  ITERACIÓN {registro.iteracion}")
    print("=" * 80)

    # 1. Fase de Asignación
    print("  [Fase 1: Asignación de anuncios al centroide más cercano]")
    for idx_c, miembros in enumerate(registro.clusters, start=1):
        cx_prev, cy_prev = registro.centroides_previos[idx_c - 1]
        print(
            f"\n  >> Clúster C{idx_c} — Centroide de referencia: "
            f"({cx_prev:.2f}s, {cy_prev:.2f}%) | Total asignados: {len(miembros)}"
        )
        if not miembros:
            print("     (Sin anuncios asignados en esta iteración)")
            continue

        # Mostrar 2 anuncios por línea para mantener lectura compacta y clara
        lineas = []
        for p, dist in miembros:
            lineas.append(
                f"[ID:{p.id_anuncio:>2d} | {p.categoria:<11s}] "
                f"({p.x_duracion:4.1f}s, {p.y_afinidad_pct:5.2f}%) d={dist:5.2f}"
            )
        for i in range(0, len(lineas), 2):
            par = "   |   ".join(lineas[i : i + 2])
            print(f"     {par}")

    # 2. Fase de Actualización de Centroides
    print("\n  [Fase 2: Actualización de Centroides (Promedio de X e Y)]")
    filas_cent = []
    for idx_c, (prev_c, new_c, miembros) in enumerate(
        zip(registro.centroides_previos, registro.centroides_nuevos, registro.clusters),
        start=1,
    ):
        delta = distancia_euclidiana_2d(prev_c, new_c)
        nota = " (conservado: clúster vacío)" if len(miembros) == 0 else ""
        filas_cent.append([
            f"C{idx_c}",
            len(miembros),
            f"({prev_c[0]:.4f}s, {prev_c[1]:.4f}%)",
            f"({new_c[0]:.4f}s, {new_c[1]:.4f}%)",
            f"{delta:.6f}{nota}",
        ])

    print(
        tabulate(
            filas_cent,
            headers=[
                "Clúster",
                "# Anuncios",
                "Centroide Anterior (X, Y)",
                "Centroide Nuevo (X, Y)",
                "Desplazamiento (Δ)",
            ],
            tablefmt="grid",
        )
    )

    if registro.convergio:
        print(
            f"\n  [OK] CONVERGENCIA ALCANZADA en la iteración {registro.iteracion} "
            f"(Δ_max = {registro.desplazamiento_max:.8f} < {config.KMEANS_TOLERANCE})."
        )
        print("       Los centroides ya no cambiaron; el algoritmo se detiene.")
    else:
        print(
            f"  [*] Centroides actualizados (Δ_max = {registro.desplazamiento_max:.6f}). "
            f"Pasando a la iteración {registro.iteracion + 1}..."
        )


def ejecutar_kmeans_2d(
    puntos: list[KMeansPoint],
    k: int = config.KMEANS_DEFAULT_K,
    tol: float = config.KMEANS_TOLERANCE,
    max_iters: int = config.KMEANS_MAX_ITERS,
    verbose: bool = True,
) -> KMeansResult:
    """
    Ejecuta el algoritmo K-Medias en 2D paso a paso hasta convergencia o límite
    de iteraciones.
    """
    centroides_iniciales, semillas = inicializar_centroides(puntos, k)
    centroides_actuales = list(centroides_iniciales)

    if verbose:
        print("\n" + "-" * 80)
        print(f"  INICIALIZACIÓN DE CENTROIDES (k = {k} — Anuncios semilla reproducibles)")
        print("-" * 80)
        for idx, (c, ad_p) in enumerate(zip(centroides_iniciales, semillas), start=1):
            print(
                f"  * C{idx} inicial = ({c[0]:5.2f}s, {c[1]:6.2f}%)  "
                f"<- [ID:{ad_p.id_anuncio:>2d}] {ad_p.titulo} ({ad_p.categoria})"
            )

    historial: list[KMeansIterationRecord] = []
    clusters_con_dist: list[list[tuple[KMeansPoint, float]]] = [[] for _ in range(k)]
    convergio = False
    iteracion_final = 0

    for iteracion in range(1, max_iters + 1):
        iteracion_final = iteracion

        # 1. Fase de Asignación
        grupos: list[list[tuple[KMeansPoint, float]]] = [[] for _ in range(k)]
        for p in puntos:
            coord = (p.x_duracion, p.y_afinidad_pct)
            distancias = [
                distancia_euclidiana_2d(coord, c) for c in centroides_actuales
            ]
            idx_min = min(range(k), key=lambda idx: distancias[idx])
            grupos[idx_min].append((p, distancias[idx_min]))

        # 2. Fase de Actualización
        centroides_nuevos: list[tuple[float, float]] = []
        for idx_c in range(k):
            miembros = grupos[idx_c]
            if len(miembros) == 0:
                # Caso borde: conservar centroide anterior para evitar división entre cero
                centroides_nuevos.append(centroides_actuales[idx_c])
            else:
                prom_x = sum(p.x_duracion for p, _ in miembros) / len(miembros)
                prom_y = sum(p.y_afinidad_pct for p, _ in miembros) / len(miembros)
                centroides_nuevos.append((prom_x, prom_y))

        # 3. Verificación de Convergencia
        desplazamientos = [
            distancia_euclidiana_2d(c_old, c_new)
            for c_old, c_new in zip(centroides_actuales, centroides_nuevos)
        ]
        desplazamiento_max = max(desplazamientos)
        convergio = desplazamiento_max < tol

        registro = KMeansIterationRecord(
            iteracion=iteracion,
            centroides_previos=list(centroides_actuales),
            centroides_nuevos=list(centroides_nuevos),
            clusters=grupos,
            desplazamiento_max=desplazamiento_max,
            convergio=convergio,
        )
        historial.append(registro)
        clusters_con_dist = grupos

        if verbose:
            _imprimir_iteracion_consola(registro)

        centroides_actuales = centroides_nuevos

        if convergio:
            break
    else:
        if verbose:
            print(
                f"\n  [!] Límite de seguridad alcanzado ({max_iters} iteraciones) "
                "sin convergencia estricta."
            )

    # Extraer clusters finales, inercia SSE y etiquetas interpretativas
    clusters_finales = [[p for p, _ in grupo] for grupo in clusters_con_dist]
    inercia_sse = 0.0
    for idx_c, miembros in enumerate(clusters_finales):
        centroide = centroides_actuales[idx_c]
        for p in miembros:
            d = distancia_euclidiana_2d((p.x_duracion, p.y_afinidad_pct), centroide)
            inercia_sse += d * d

    etiquetas = [
        generar_etiqueta_cluster(cx, cy) for cx, cy in centroides_actuales
    ]

    return KMeansResult(
        k=k,
        puntos=puntos,
        centroides_iniciales=centroides_iniciales,
        anuncios_semilla=semillas,
        centroides_finales=centroides_actuales,
        clusters_finales=clusters_finales,
        iteraciones_totales=iteracion_final,
        convergio=convergio,
        historial=historial,
        etiquetas_clusters=etiquetas,
        inercia_sse=inercia_sse,
    )


# =============================================================================
# PASO E: RESUMEN FINAL E INTERPRETACIÓN EN CONSOLA
# =============================================================================

def mostrar_resumen_final_kmeans(resultado: KMeansResult) -> None:
    """Imprime la tabla resumen final y la interpretación de negocio de los clústeres."""
    print("\n" + "=" * 80)
    print(f"  RESUMEN FINAL DE CLÚSTERES — K-MEDIAS 2D (k = {resultado.k})")
    print("=" * 80)

    filas = []
    for idx_c in range(resultado.k):
        cx, cy = resultado.centroides_finales[idx_c]
        miembros = resultado.clusters_finales[idx_c]
        conteo_cats = Counter(p.categoria for p in miembros)
        cats_str = (
            ", ".join(f"{cat} ({cnt})" for cat, cnt in conteo_cats.most_common(3))
            if conteo_cats
            else "—"
        )
        ids_str = (
            ", ".join(str(p.id_anuncio) for p in miembros)
            if miembros
            else "—"
        )
        filas.append([
            f"Clúster {idx_c + 1}",
            f"({cx:.2f}s, {cy:.2f}%)",
            len(miembros),
            cats_str,
            ids_str,
            resultado.etiquetas_clusters[idx_c],
        ])

    headers = [
        "Clúster",
        "Centroide Final\n(Duración, Afinidad)",
        "# Anuncios",
        "Categorías\nPredominantes",
        "IDs de Anuncios",
        "Perfil Sugerido",
    ]
    print(tabulate(filas, headers=headers, tablefmt="fancy_grid"))

    estado_conv = (
        f"Convergió en {resultado.iteraciones_totales} iteraciones"
        if resultado.convergio
        else f"Detenido por límite ({resultado.iteraciones_totales} iteraciones)"
    )
    print(f"\n  * Estado del algoritmo : {estado_conv}")
    print(f"  * Total de anuncios    : {len(resultado.puntos)} registros analizados")
    print(f"  * Inercia total (SSE)  : {resultado.inercia_sse:.2f}")
    if resultado.ruta_datos:
        print(f"  * Dataset respaldado   : {resultado.ruta_datos}")

    print("\n  [INTERPRETACIÓN PARA LA ESTRATEGIA DE ANUNCIOS DIGITALES]")
    for idx_c in range(resultado.k):
        cx, cy = resultado.centroides_finales[idx_c]
        cant = len(resultado.clusters_finales[idx_c])
        print(
            f"    - Clúster {idx_c + 1} ({cant} anuncios | Centroide: {cx:.1f}s, {cy:.1f}%): "
            f"{resultado.etiquetas_clusters[idx_c]}."
        )


# =============================================================================
# ORQUESTADOR DEL MÓDULO 12 (INVOCADO DESDE src/main.py)
# =============================================================================

def ejecutar_modulo_kmeans(
    catalogo: list[Ad] | None = None,
    user: UserProfile | None = None,
    filepath: str | None = None,
    k_predefinido: int | None = None,
) -> KMeansResult:
    """
    Flujo interactivo completo del Módulo 12:
      1. Presenta la formulación 2D y la métrica de distancia euclidiana.
      2. Carga (o genera y respalda) data/kmeans_ads_data.csv (>= 20 registros).
      3. Permite seleccionar k=3 (por defecto) o k=2.
      4. Ejecuta K-Medias imprimiendo cada iteración hasta convergencia.
      5. Presenta la tabla resumen final e interpretación de negocio.
    """
    print("\n" + "#" * 80)
    print("  MÓDULO 12: AGRUPAMIENTO NO SUPERVISADO CON K-MEDIAS (2D)")
    print("#" * 80)

    print(f"""
[1] FORMULACIÓN DEL AGRUPAMIENTO EN 2 DIMENSIONES:
    * Caso de estudio : Segmentación de anuncios digitales por duración y afinidad.
    * Atributo X      : Duración del anuncio en segundos ({config.AD_DURATION_MIN}s a {config.AD_DURATION_MAX}s).
    * Atributo Y      : Porcentaje de afinidad con el usuario (Afinidad_coseno * 100, rango 0-100%).
                        (Se escala a 0-100 para equilibrar magnitudes con la duración).
    * Distancia 2D    : d((x, y), (cx, cy)) = sqrt((x - cx)^2 + (y - cy)^2)
    * Convergencia    : Desplazamiento máximo de centroides < {config.KMEANS_TOLERANCE} (máx {config.KMEANS_MAX_ITERS} iters).
""")

    # Paso A: Carga / respaldo en data/kmeans_ads_data.csv
    puntos, ruta_csv, fue_generado = cargar_datos_kmeans(
        filepath=filepath,
        catalogo=catalogo,
        user=user,
    )
    ruta_rel = os.path.relpath(ruta_csv, PROJECT_ROOT)
    origen = "generado y respaldado" if fue_generado else "cargado desde respaldo"
    print(f"[2] DATOS 2D ({origen}): '{ruta_rel}' -> {len(puntos)} anuncios listos.")

    # Mostrar muestra tabular de los puntos cargados
    tabla_datos = [
        [
            i,
            p.id_anuncio,
            p.categoria,
            p.titulo,
            f"{p.x_duracion:.1f}s",
            f"{p.afinidad_raw:.4f}",
            f"{p.y_afinidad_pct:.2f}%",
        ]
        for i, p in enumerate(puntos, start=1)
    ]
    print(
        tabulate(
            tabla_datos,
            headers=[
                "#",
                "ID",
                "Categoría",
                "Título",
                "X: Duración",
                "Afinidad [0-1]",
                "Y: Afinidad (%)",
            ],
            tablefmt="fancy_grid",
        )
    )

    # Selección de k (k=3 por defecto o k=2)
    if k_predefinido in config.KMEANS_ALLOWED_K:
        k_elegido = k_predefinido
    else:
        k_elegido = config.KMEANS_DEFAULT_K
        try:
            entrada = input(
                f"\nSeleccione el número de clústeres k {list(config.KMEANS_ALLOWED_K)} "
                f"[Enter = {config.KMEANS_DEFAULT_K}]: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            entrada = ""

        if entrada in ("2", "3"):
            k_elegido = int(entrada)
        elif entrada != "":
            print(
                f"  [!] Entrada '{entrada}' no válida. Se usará k = {config.KMEANS_DEFAULT_K} por defecto."
            )

    # Pasos B, C y D: Ejecución iterativa con impresión completa en consola
    resultado = ejecutar_kmeans_2d(
        puntos=puntos,
        k=k_elegido,
        tol=config.KMEANS_TOLERANCE,
        max_iters=config.KMEANS_MAX_ITERS,
        verbose=True,
    )
    resultado.ruta_datos = ruta_rel

    # Paso E: Resumen final e interpretación
    mostrar_resumen_final_kmeans(resultado)

    print("\n[OK] Módulo 12 finalizado: Agrupamiento K-Medias completado exitosamente.")
    return resultado
