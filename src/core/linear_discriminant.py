"""
Módulo 11: Clasificación con Discriminante Lineal (1D - Media de las Medias).

Implementa el clasificador supervisado en una dimensión basado en el enfoque de clase:
  1. Dos clases del caso de estudio:
       * Clase 1 (C_1): 'Anuncio de Alto Rendimiento / Recomendable' (High Engagement).
       * Clase 2 (C_2): 'Anuncio de Bajo Rendimiento / No Recomendable' (Low Engagement).
  2. Atributo numérico discriminante (x):
       * Tiempo de Retención Efectivo Individual (en segundos):
         x = duracion * tasa_retencion_base * afinidad(u, ad)
  3. Conjunto de entrenamiento:
       * >= 10 datos de entrenamiento para la Clase 1.
       * >= 10 datos de entrenamiento para la Clase 2.
  4. Modelo y punto de corte:
       * Media de Clase 1: mu_1
       * Media de Clase 2: mu_2
       * Punto de corte (Frontera de decisión): x_corte = (mu_1 + mu_2) / 2
  5. Clasificación y reporte de al menos 5 casos nuevos con cálculos detallados en consola.
"""

from dataclasses import dataclass
import numpy as np
from tabulate import tabulate

from src.models.ad import Ad
from src.models.user import UserProfile
from src import config


CLASE_1_NOMBRE = "Clase 1: Alto Rendimiento (Recomendable)"
CLASE_2_NOMBRE = "Clase 2: Bajo Rendimiento (No Recomendable)"


@dataclass
class DatoEntrenamiento:
    """Muestra de entrenamiento con su anuncio, atributo numérico y etiqueta de clase."""
    ad: Ad
    afinidad: float
    atributo_x: float
    clase_etiqueta: str


@dataclass
class CasoClasificado:
    """Caso nuevo evaluado por el discriminante lineal."""
    ad: Ad
    afinidad: float
    atributo_x: float
    distancia_corte: float
    clase_asignada: str
    decision_justificacion: str


def calcular_atributo_discriminante(ad: Ad, user: UserProfile) -> tuple[float, float]:
    """
    Calcula el atributo numérico continuo x para un anuncio frente al usuario:
      x = duracion * tasa_retencion_base * afinidad(user, ad)
    Retorna: (afinidad, atributo_x en segundos).
    """
    afinidad = user.afinidad(ad)
    atributo_x = ad.duracion * ad.tasa_retencion_base * afinidad
    return afinidad, atributo_x


class DiscriminanteLineal1D:
    """
    Clasificador lineal univariado basado en el punto de corte de media de las medias:
      x_corte = (mu_1 + mu_2) / 2
    """

    def __init__(self):
        self.mu_1: float = 0.0
        self.mu_2: float = 0.0
        self.punto_corte: float = 0.0
        self.datos_clase1: list[DatoEntrenamiento] = []
        self.datos_clase2: list[DatoEntrenamiento] = []
        self.entrenado: bool = False

    def entrenar(
        self,
        muestras_clase1: list[DatoEntrenamiento],
        muestras_clase2: list[DatoEntrenamiento],
    ) -> None:
        """
        Calcula las medias de cada clase y el punto de corte frontera.
        Requiere al menos 10 muestras por clase según directrices.
        """
        if len(muestras_clase1) < config.LD_TRAIN_SIZE_PER_CLASS or len(muestras_clase2) < config.LD_TRAIN_SIZE_PER_CLASS:
            raise ValueError(
                f"Se requieren al menos {config.LD_TRAIN_SIZE_PER_CLASS} muestras por clase. "
                f"Recibidas: C1={len(muestras_clase1)}, C2={len(muestras_clase2)}"
            )

        self.datos_clase1 = muestras_clase1
        self.datos_clase2 = muestras_clase2

        valores_c1 = [d.atributo_x for d in muestras_clase1]
        valores_c2 = [d.atributo_x for d in muestras_clase2]

        self.mu_1 = float(np.mean(valores_c1))
        self.mu_2 = float(np.mean(valores_c2))
        self.punto_corte = (self.mu_1 + self.mu_2) / 2.0
        self.entrenado = True

    def predecir(self, ad: Ad, user: UserProfile) -> CasoClasificado:
        """Clasifica un anuncio nuevo según si su atributo x supera el punto de corte."""
        if not self.entrenado:
            raise RuntimeError("El clasificador no ha sido entrenado aún.")

        afinidad, x = calcular_atributo_discriminante(ad, user)
        distancia = abs(x - self.punto_corte)

        # Regla: Si mu_1 > mu_2 (clase 1 tiene mayor tiempo de retención),
        # los valores >= punto_corte pertenecen a Clase 1.
        if self.mu_1 >= self.mu_2:
            if x >= self.punto_corte:
                clase_asignada = CLASE_1_NOMBRE
                justificacion = f"x ({x:.2f}s) >= x_corte ({self.punto_corte:.2f}s)"
            else:
                clase_asignada = CLASE_2_NOMBRE
                justificacion = f"x ({x:.2f}s) < x_corte ({self.punto_corte:.2f}s)"
        else:
            if x <= self.punto_corte:
                clase_asignada = CLASE_1_NOMBRE
                justificacion = f"x ({x:.2f}s) <= x_corte ({self.punto_corte:.2f}s)"
            else:
                clase_asignada = CLASE_2_NOMBRE
                justificacion = f"x ({x:.2f}s) > x_corte ({self.punto_corte:.2f}s)"

        return CasoClasificado(
            ad=ad,
            afinidad=afinidad,
            atributo_x=x,
            distancia_corte=distancia,
            clase_asignada=clase_asignada,
            decision_justificacion=justificacion,
        )


def preparar_datos_catalogo(
    catalogo: list[Ad],
    user: UserProfile,
    n_train_por_clase: int = config.LD_TRAIN_SIZE_PER_CLASS,
    n_test: int = config.LD_NUM_TEST_CASES,
) -> tuple[list[DatoEntrenamiento], list[DatoEntrenamiento], list[Ad]]:
    """
    Segmenta el catálogo de 100 anuncios de forma transparente y representativa:
      - Evalúa x = duracion * tasa_retencion_base * afinidad para los anuncios.
      - Selecciona los n_train_por_clase mejores anuncios para Clase 1.
      - Selecciona los n_train_por_clase peores anuncios para Clase 2.
      - Selecciona n_test anuncios intermedios/no vistos como conjunto de prueba.
    """
    evaluaciones = []
    for ad in catalogo:
        afinidad, x = calcular_atributo_discriminante(ad, user)
        evaluaciones.append((ad, afinidad, x))

    # Ordenar por atributo x descendente
    evaluaciones.sort(key=lambda t: t[2], reverse=True)

    # Clase 1: Top anuncios con mayor retención proyectada
    top_c1 = evaluaciones[:n_train_por_clase]
    train_c1 = [
        DatoEntrenamiento(
            ad=item[0],
            afinidad=item[1],
            atributo_x=item[2],
            clase_etiqueta=CLASE_1_NOMBRE,
        )
        for item in top_c1
    ]

    # Clase 2: Bottom anuncios con menor retención proyectada
    bottom_c2 = evaluaciones[-n_train_por_clase:]
    train_c2 = [
        DatoEntrenamiento(
            ad=item[0],
            afinidad=item[1],
            atributo_x=item[2],
            clase_etiqueta=CLASE_2_NOMBRE,
        )
        for item in bottom_c2
    ]

    # Conjunto de prueba (anuncios no usados en el entrenamiento)
    usados_ids = {item[0].id for item in top_c1} | {item[0].id for item in bottom_c2}
    candidatos_test = [item[0] for item in evaluaciones if item[0].id not in usados_ids]

    # Seleccionar 5 casos bien distribuidos (algunos cercanos al umbral, otros altos y bajos)
    paso = max(1, len(candidatos_test) // n_test)
    test_ads = [candidatos_test[i * paso] for i in range(min(n_test, len(candidatos_test)))]

    return train_c1, train_c2, test_ads


def ejecutar_modulo_discriminante_lineal(catalogo: list[Ad], user: UserProfile) -> None:
    """
    Ejecuta el flujo completo del Módulo 11:
      1. Presenta las definiciones de clases y atributo.
      2. Muestra los datos de entrenamiento (10 por clase).
      3. Realiza los cálculos en consola: mu_1, mu_2 y punto de corte.
      4. Clasifica 5 casos nuevos y muestra la tabla con decisiones y distancias.
    """
    print("\n" + "#" * 75)
    print("  MÓDULO 11: CLASIFICACIÓN CON DISCRIMINANTE LINEAL (1D)")
    print("#" * 75)

    print(f"""
[1] DEFINICIÓN DE CLASES Y ATRIBUTO:
    * Caso de estudio: Sistema de Recomendación de Anuncios Digitales.
    * Usuario objetivo: {user.nombre} (ID: {user.id})
    * Clase 1: '{CLASE_1_NOMBRE}'
      Anuncios de alta receptividad y afinidad temática con el usuario.
    * Clase 2: '{CLASE_2_NOMBRE}'
      Anuncios de bajo interés temático o baja tasa base de retención.
    * Atributo numérico discriminante (x):
      x = Duración(s) * Tasa_Retención_Base * Afinidad_Coseno(u, a)
      [Representa los segundos reales de atención esperada por anuncio]

[2] ENFOQUE MATEMÁTICO (Media de las Medias):
    1. Media de Clase 1: mu_1 = (1 / N_1) * Sum(x_i^(1))
    2. Media de Clase 2: mu_2 = (1 / N_2) * Sum(x_i^(2))
    3. Punto de Corte:   x_corte = (mu_1 + mu_2) / 2
    4. Regla: Si x_nuevo >= x_corte -> Clase 1; si x_nuevo < x_corte -> Clase 2.
""")

    # 1. Preparar datos
    train_c1, train_c2, test_ads = preparar_datos_catalogo(
        catalogo=catalogo,
        user=user,
        n_train_por_clase=config.LD_TRAIN_SIZE_PER_CLASS,
        n_test=config.LD_NUM_TEST_CASES,
    )

    # 2. Entrenar clasificador
    modelo = DiscriminanteLineal1D()
    modelo.entrenar(train_c1, train_c2)

    # 3. Mostrar datos de entrenamiento
    tabla_c1 = [
        [i + 1, d.ad.id, d.ad.categoria, f"{d.ad.duracion:.1f}s", f"{d.ad.tasa_retencion_base:.2f}", f"{d.afinidad:.3f}", f"{d.atributo_x:.2f} s"]
        for i, d in enumerate(train_c1)
    ]
    tabla_c2 = [
        [i + 1, d.ad.id, d.ad.categoria, f"{d.ad.duracion:.1f}s", f"{d.ad.tasa_retencion_base:.2f}", f"{d.afinidad:.3f}", f"{d.atributo_x:.2f} s"]
        for i, d in enumerate(train_c2)
    ]

    headers_train = ["#", "ID", "Categoría", "Duración", "Retención Base", "Afinidad", "Atributo x (s)"]

    print("=" * 80)
    print(f"  DATOS DE ENTRENAMIENTO — {CLASE_1_NOMBRE} (N = {len(train_c1)})")
    print("=" * 80)
    print(tabulate(tabla_c1, headers=headers_train, tablefmt="fancy_grid"))

    print("\n" + "=" * 80)
    print(f"  DATOS DE ENTRENAMIENTO — {CLASE_2_NOMBRE} (N = {len(train_c2)})")
    print("=" * 80)
    print(tabulate(tabla_c2, headers=headers_train, tablefmt="fancy_grid"))

    # 4. Cálculos explícitos en consola
    print("\n" + "-" * 75)
    print("  CÁLCULOS DEL DISCRIMINANTE LINEAL:")
    print("-" * 75)
    print(f"  * Media Clase 1 (Alto Rendimiento) : mu_1 = {modelo.mu_1:.4f} segundos")
    print(f"  * Media Clase 2 (Bajo Rendimiento) : mu_2 = {modelo.mu_2:.4f} segundos")
    print(f"  * Distancia entre medias           : |mu_1 - mu_2| = {abs(modelo.mu_1 - modelo.mu_2):.4f} segundos")
    print("  * FÓRMULA DEL PUNTO DE CORTE       : x_corte = (mu_1 + mu_2) / 2")
    print(f"  * VALOR DEL PUNTO DE CORTE         : x_corte = ({modelo.mu_1:.4f} + {modelo.mu_2:.4f}) / 2 = {modelo.punto_corte:.4f} segundos")
    print(f"  * Regla de decisión operativa      : Si x >= {modelo.punto_corte:.4f}s -> ALTO RENDIMIENTO")
    print(f"                                       Si x <  {modelo.punto_corte:.4f}s -> BAJO RENDIMIENTO")
    print("-" * 75)

    # 5. Clasificar al menos 5 casos nuevos
    casos_clasificados = [modelo.predecir(ad, user) for ad in test_ads]

    tabla_test = []
    for i, c in enumerate(casos_clasificados, 1):
        etiqueta_corta = "RECOMENDABLE" if "Alto" in c.clase_asignada else "NO RECOMENDABLE"
        tabla_test.append([
            i,
            c.ad.id,
            c.ad.categoria,
            f"{c.ad.duracion:.1f}s",
            f"{c.afinidad:.3f}",
            f"{c.atributo_x:.3f} s",
            f"{c.distancia_corte:.3f} s",
            c.decision_justificacion,
            etiqueta_corta,
        ])

    headers_test = [
        "Caso",
        "ID",
        "Categoría",
        "Duración",
        "Afinidad",
        "Atributo x",
        "|x - x_corte|",
        "Condición",
        "Clase Asignada",
    ]

    print("\n" + "=" * 80)
    print(f"  CLASIFICACIÓN DE CASOS NUEVOS (N = {len(casos_clasificados)} Casos de Prueba)")
    print("=" * 80)
    print(tabulate(tabla_test, headers=headers_test, tablefmt="fancy_grid"))

    print("\n[OK] Módulo 11 finalizado: Discriminante lineal calculado y casos clasificados exitosamente.")
