"""
Configuración global y parámetros (hiperparámetros) del proyecto.
"""

NUM_ADS_CATALOG = 100
NUM_CATEGORIES = 6
CATEGORIES = ['Gaming', 'Moda', 'Finanzas', 'Gastronomía', 'Tecnología', 'Fitness']
K_SLOTS = 8
AD_DURATION_MIN = 10
AD_DURATION_MAX = 60
FATIGUE_LAMBDA = 0.7

SA_TEMP_INITIAL = 100.0
SA_ALPHA = 0.95
SA_TEMP_MIN = 0.001
SA_ITERATIONS_PER_TEMP = 50

HC_MAX_STAGNANT_ITERS = 200
HC_MAX_ITERS = 2000
SA_MAX_ITERS = 5000

RANDOM_SEED = 100

NEIGHBOR_OPERATORS = ['swap', 'replace']
SA_NEIGHBOR_OPERATORS = ['swap', 'replace', 'invert']

GA_POPULATION_SIZE = 50
GA_GENERATIONS = 80    
GA_CROSSOVER_RATE = 0.85
GA_MUTATION_RATE = 0.15
GA_TOURNAMENT_SIZE = 3
GA_ELITISM_COUNT = 2
GA_SELECTION_METHOD = 'torneo'

# --- Configuración Módulo 10: CSP (Problema de Satisfacción de Restricciones) ---
CSP_MAX_DURACION_SLOT1 = 20.0        # Restricción unaria: duración máx del slot 1 (hook inicial)
CSP_MAX_DURACION_TOTAL = 240.0       # Restricción global: duración máx total acumulada (4 minutos)
CSP_EXIGIR_ALLDIFFERENT = True       # Restricción global: no repetir ID de anuncio en el slate

# --- Configuración Módulo 11: Clasificación con Discriminante Lineal ---
LD_TRAIN_SIZE_PER_CLASS = 10         # Mínimo de datos de entrenamiento por clase (requerido >= 10)
LD_NUM_TEST_CASES = 5                # Casos nuevos a clasificar (requerido >= 5)

# --- Configuración Módulo 12: Agrupamiento No Supervisado con K-Medias (2D) ---
KMEANS_DATA_FILE = "data/kmeans_ads_data.csv"  # Archivo de respaldo con los registros 2D
KMEANS_NUM_SAMPLES = 24              # Cantidad de anuncios (>= 20; 4 por cada una de las 6 categorías)
KMEANS_DEFAULT_K = 3                 # Número de clústeres por defecto (permitidos: 2 o 3)
KMEANS_ALLOWED_K = (2, 3)            # Valores válidos de k ofrecidos en consola
KMEANS_TOLERANCE = 1e-6              # Tolerancia euclidiana para declarar convergencia
KMEANS_MAX_ITERS = 100               # Límite de seguridad de iteraciones
