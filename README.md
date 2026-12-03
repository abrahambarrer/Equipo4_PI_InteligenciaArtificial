# 📱 Sistema Inteligente de Optimización de Anuncios Digitales en Social Media

Proyecto integral de Inteligencia Artificial que aborda el problema de la **selección, secuenciación y recomendación óptima de anuncios publicitarios digitales** en plataformas de formato corto (TikTok, Instagram Reels, YouTube Shorts). 

El sistema implementa y compara metaheurísticas de búsqueda local y estocástica (**Hill Climbing** y **Simulated Annealing**), algoritmos bio-inspirados (**Algoritmo Genético**), auditoría de restricciones (**CSP**), clasificación supervisada mediante **Discriminante Lineal** y agrupamiento no supervisado con **K-Medias (2D)**.

## Integrantes del equipo

| # | Nombre Completo | Matrícula |
|:-:|:---|:---|
| 1 | Abraham Giovani Barrera Torres | `[S23017343]` |
| 2 | Erick Yamil Rodríguez Castellanos | `[S23017379]` |
| 3 | José Fernando Enríquez Maldonado | `[S23021811]` |
| 4 | Pedro Alonso Montes Fabian | `[S23017378]` |
| 5 | Josué Eliel Rosaldo Santiago | `[S23017357]` |

## Configuración del proyecto

### Requisitos Previos
* Python 3.10 o superior instalado.

### Configuración del Entorno Virtual

```bash
# 1. Crear el entorno virtual
python -m venv .venv

# 2. Activar el entorno virtual:
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Windows (CMD):
.venv\Scripts\activate.bat
# En Linux/macOS:
source .venv/bin/activate

# 3. Instalar librerías requeridas
pip install -r requirements.txt
```

### Ejecución del Menú Principal

Inicia el sistema interactivo ejecutando:

```bash
python src/main.py
```

El menú principal desplegará las opciones operativas:
```
=======================================================
       SISTEMA INTELIGENTE DE OPTIMIZACIÓN
Caso de Estudio: Recomendación de Anuncios Digitales
=======================================================
1. Cargar parámetros e inicializar escenario
2. Ejecutar algoritmo: Hill Climbing (Búsqueda Local)
3. Ejecutar algoritmo: Simulated Annealing (Estocástico)
4. Ejecutar algoritmo: Algoritmo Genético (Evolutivo)
5. Ver comparación global (Módulo 9)
6. Módulo 10: Satisfacción de Restricciones (CSP)
7. Módulo 11: Clasificación con Discriminante Lineal
8. Módulo 12: Agrupamiento con K-medias
9. Salir
=======================================================
```

> **Flujo recomendado de ejecución:**
> 1. Ejecutar **Opción 1** para generar el catálogo, cargar el usuario e inicializar la solución común $S_0$.
> 2. Ejecutar **Opciones 2, 3 y 4** para correr las metaheurísticas sobre las mismas condiciones de partida.
> 3. Ejecutar **Opción 5** para visualizar la tabla comparativa global definitiva y generar el gráfico `convergencia_global_definitiva.png`.
> 4. Ejecutar **Opción 6** para auditar las mejores soluciones bajo el modelo **CSP**.
> 5. Ejecutar **Opción 7** para ver el clasificador supervisado mediante **Discriminante Lineal**.
> 6. Ejecutar **Opción 8** para ejecutar el agrupamiento no supervisado **K-Medias (2D)** sobre los 24 anuncios respaldados en `data/kmeans_ads_data.csv`.

---

## Documentación
1. [Contexto del Problema del Mundo Real](#1-contexto-del-problema-del-mundo-real)
2. [Modelado Matemático y Espacio de Búsqueda](#2-modelado-matemático-y-espacio-de-búsqueda)
   - [Representación del Estado](#21-representación-del-estado)
   - [Naturaleza del Terreno (No Convexidad y Mesetas)](#22-naturaleza-del-terreno-no-convexidad-y-mesetas)
   - [Función de Aptitud (Fitness) y Función de Costo](#23-función-de-aptitud-fitness-y-función-de-costo)
   - [Operadores de Vecindad y Variación](#24-operadores-de-vecindad-y-variación)
3. [Algoritmos de Optimización Implementados](#3-algoritmos-de-optimización-implementados)
   - [Hill Climbing (Búsqueda Local Estricta)](#31-hill-climbing-búsqueda-local-estricta)
   - [Simulated Annealing (Recocido Simulado Estocástico)](#32-simulated-annealing-recocido-simulado-estocástico)
   - [Algoritmo Genético (Computación Evolutiva)](#33-algoritmo-genético-computación-evolutiva)
4. [Problema de Satisfacción de Restricciones (CSP)](#4-problema-de-satisfacción-de-restricciones-csp)
5. [Clasificación con Discriminante Lineal (1D)](#5-clasificación-con-discriminante-lineal-1d)
6. [Agrupamiento No Supervisado con K-Medias (2D)](#6-agrupamiento-no-supervisado-con-k-medias-2d)
7. [Arquitectura del Proyecto](#7-arquitectura-del-proyecto)

---

## 1. Contexto del Problema del Mundo Real

En las plataformas modernas de redes sociales, el contenido orgánico se intercala dinámicamente con **anuncios patrocinados**. Las plataformas se enfrentan a un dilema crítico:
* **Fatiga Publicitaria (*Ad Fatigue*):** Presentar demasiados anuncios o anuncios temáticamente redundantes en slots contiguos incrementa exponencialmente la probabilidad de que el usuario cierre la aplicación (*churn* o abandono).
* **Ceguera Publicitaria (*Ad Blindness*):** La saturación repetitiva de una misma categoría insensibiliza la atención del usuario.
* **Retención de Atención (*Watch Time / Dwell Time*):** El modelo publicitario monetiza en función del tiempo de atención efectivamente retenido.

### Objetivo de Optimización
> Diseñar una secuencia ordenada o parrilla (**slate**) de $K = 8$ espacios publicitarios a partir de un catálogo de $M = 100$ anuncios disponibles, **maximizando el tiempo total de visualización retenido**, respetando la afinidad del perfil del usuario, la fatiga acumulada y el desgaste temporal de la sesión.

---

## 2. Modelado Matemático y Espacio de Búsqueda

### 2.1 Representación del Estado
Sea un catálogo publicitario de $M = 100$ anuncios: $\mathcal{A} = \{a_0, a_1, \dots, a_{99}\}$ distribuidos en 6 categorías temáticas (*Gaming, Moda, Finanzas, Gastronomía, Tecnología, Fitness*).

Un estado o individuo $S$ es una secuencia ordenada de $K = 8$ ranuras:
$$S = [a_{s_1}, a_{s_2}, \dots, a_{s_K}] \quad \text{donde } a_{s_i} \in \mathcal{A}$$

### 2.2 Naturaleza del Terreno (No Convexidad y Mesetas)
El terreno de optimización es altamente **no convexo, multimodal y rugoso**:
1. **Interdependencias no lineales:** Cambiar un anuncio en el slot 2 no solo altera su propia retención, sino que propaga un cambio en el factor de fatiga de todos los slots posteriores con igual categoría.
2. **Óptimos locales y baches:** Un algoritmo voraz como *Hill Climbing* puede encontrar un orden aceptable pero subóptimo (ej. `[Tech, Gaming, Tech, Food, Tech]`). Para mejorar significativamente hacia una alternancia óptima, se requeriría cambiar simultáneamente varios anuncios. Un cambio individual aislado suele degradar la función de aptitud, creando un bache del cual Hill Climbing no puede escapar.
3. **Mesetas (*Plateaus*):** El intercambio de dos anuncios con duraciones y afinidades similares genera un $\Delta F \approx 0$, dejando al algoritmo sin un gradiente claro que seguir.

### 2.3 Función de Aptitud (Fitness) y Función de Costo
El tiempo de visualización esperado en el slot $i$ ($T_i$) se calcula como:

$$T_i(S) = D(a_{s_i}) \cdot \text{Afinidad}(u, a_{s_i}) \cdot \gamma_{\text{fatiga}}(S, i) \cdot \delta_{\text{posición}}(i)$$

Donde:
* **$D(a)$**: Duración del anuncio en segundos (entre 10s y 60s).
* **$\text{Afinidad}(u, a) \in [0, 1]$**: Similitud coseno entre los intereses del usuario $u$ y los tags del anuncio $a$:
  $$\text{Afinidad}(u, a) = \frac{\vec{u} \cdot \vec{a}}{\|\vec{u}\| \|\vec{a}\|}$$
* **$\delta_{\text{posición}}(i)$**: Factor de desgaste natural de la sesión en función de la profundidad del slot:
  $$\delta_{\text{posición}}(i) = \frac{1}{\sqrt{i + 1}}$$
* **$\gamma_{\text{fatiga}}(S, i)$**: Factor multiplicativo de penalización por repetición de categoría temática:
  $$\gamma_{\text{fatiga}}(S, i) = \prod_{j < i, \text{cat}(a_j) = \text{cat}(a_i)} \lambda^{(i - j)^{-1}} \quad (\lambda = 0.70)$$

#### Funciones Globales:
* **Fitness (a MAXIMIZAR):** Segundos de visualización retenida acumulada:
  $$F(S) = \sum_{i=1}^{K} T_i(S)$$
* **Costo (a MINIMIZAR):** Para compatibilidad estándar con algoritmos de búsqueda:
  $$\text{Costo}(S) = -F(S)$$

### 2.4 Operadores de Vecindad y Variación
Para navegar el espacio combinatorio de estados:
1. **Swap (Intercambio):** Intercambia dos posiciones dentro del slate actual.
2. **Replace (Reemplazo):** Sustituye un anuncio de la secuencia por otro del catálogo externo.
3. **Invert (Inversión de subsecuencia):** Invierte el orden de un bloque contiguo de slots para romper patrones de fatiga estancados.

---

## 3. Algoritmos de Optimización Implementados

### 3.1 Hill Climbing (Búsqueda Local Estricta)
* **Principio:** Parte de la solución inicial $S_0$. En cada iteración evalúa un vecino $S'$.
* **Criterio estricto:** Acepta $S'$ **únicamente si** $\text{Costo}(S') < \text{Costo}(S_{\text{actual}})$ (mejora estricta).
* **Comportamiento en este terreno:** Alcanza rápidamente una cumbre local pero se estanca inevitablemente cuando ningún vecino inmediato logra superar la penalización de fatiga de corto plazo. Tras agotar $N_{\text{max\_intentos}}$ sin mejora, reporta el punto exacto de estancamiento.

### 3.2 Simulated Annealing (Recocido Simulado Estocástico)
* **Principio:** Modela el enfriamiento térmico de la física estadística.
* **Criterio de Aceptación de Boltzmann:**
  * Si $\Delta C = \text{Costo}(S') - \text{Costo}(S_{\text{actual}}) < 0$ (mejora), se acepta incondicionalmente.
  * Si $\Delta C \ge 0$ (solución peor), se acepta estocásticamente con probabilidad:
    $$P(\text{aceptar}) = \exp\left(-\frac{\Delta C}{T}\right)$$
* **Esquema de enfriamiento:** Geométrica $T_{k+1} = \alpha \cdot T_k$ con $\alpha = 0.95$, partiendo de $T_0 = 100.0$ hasta $T_{\min} = 0.001$.
* **Ventaja analítica:** Durante las temperaturas altas, acepta secuencias temporalmente peores, lo que le permite descender al "valle" para escapar de los óptimos locales donde Hill Climbing queda atrapado, convergiendo a soluciones globales de superior fitness.

### 3.3 Algoritmo Genético (Computación Evolutiva)
* **Población:** Conjunto de $N = 50$ slates (cromosomas) que evolucionan a lo largo de $G = 80$ generaciones.
* **Población inicial:** Incorpora a $S_0$ como individuo de partida junto a $N-1$ individuos muestreados aleatoriamente del catálogo.
* **Selección de Padres:** Mecanismo de Selección por Torneo ($k = 3$) que favorece a los cromosomas con mayor fitness sin perder diversidad.
* **Operador de Cruce (Crossover):** Cruce ordenado preservador de secuencias (Order Crossover - OX) con probabilidad $P_c = 0.85$.
* **Operador de Mutación:** Alteración estocástica (swap, replace, invert) con tasa $P_m = 0.15$.
* **Elitismo y Reemplazo:** Preserva a los 2 mejores individuos intactos hacia la siguiente generación, sustituyendo a los peores individuos por los nuevos descendientes.

---

## 4. Problema de Satisfacción de Restricciones (CSP)

A diferencia de los enfoques de optimización continua de costo, el **Módulo 10** formaliza el problema como un CSP estricto:

$$\text{CSP} = \langle X, D, C \rangle$$

### Definición Formal:
1. **Variables ($X$):** Los $K = 8$ slots de la sesión:
   $$X = \{S_1, S_2, S_3, S_4, S_5, S_6, S_7, S_8\}$$
2. **Dominios ($D$):** El catálogo de anuncios $\mathcal{A}$:
   $$D(S_i) = \{a_0, a_1, \dots, a_{99}\} \quad \forall i \in \{1, \dots, 8\}$$
3. **Restricciones ($C$):**
   * **Restricción Unaria (Hook Inicial - Slot 1):**
     $$\text{duracion}(S_1) \le 20.0 \text{ segundos}$$
     *Justificación:* El primer comercial debe ser corto para capturar la atención sin provocar abandono temprano (*bounce rate*).
   * **Restricciones Binarias (No Saturación Temática Contigua):**
     $$\text{categoria}(S_i) \ne \text{categoria}(S_{i+1}) \quad \forall i \in \{1, \dots, 7\}$$
     *Justificación:* Dos anuncios consecutivos no pueden compartir la misma categoría para evitar saturación inmediata del espectador.
   * **Restricción Global 1 (Presupuesto de Tiempo Total):**
     $$\sum_{i=1}^{8} \text{duracion}(S_i) \le 240.0 \text{ segundos (4 minutos)}$$
     *Justificación:* La carga publicitaria global dentro de una sesión no debe exceder el umbral de tolerancia del usuario.
   * **Restricción Global 2 (AllDifferent - Anuncios Únicos):**
     $$\text{AllDifferent}(S_1, \dots, S_8) \iff \forall i \ne j, \, \text{id}(S_i) \ne \text{id}(S_j)$$
     *Justificación:* Ningún comercial idéntico debe repetirse dentro de la misma sesión.

### Verificación y Diagnóstico de Factibilidad:
El módulo audita automáticamente las mejores soluciones generadas por **Hill Climbing**, **Simulated Annealing** y el **Algoritmo Genético**, emitiendo un reporte que indica si cada solución es **FACTIBLE** o **NO FACTIBLE**, enumerando con precisión las restricciones infringidas.

---

## 5. Clasificación con Discriminante Lineal (1D)

El **Módulo 11** implementa un modelo de clasificación supervisada univariado siguiendo el enfoque pedagógico de la **media de las medias** para segmentar anuncios candidatos antes de considerarlos en la optimización.

### 5.1 Definición de Clases del Negocio
* **Clase 1 ($C_1$): Anuncio de Alto Rendimiento / Recomendable (*High Engagement*)**  
  Anuncios con afinidad prioritaria para el usuario y alta tasa de retención.
* **Clase 2 ($C_2$): Anuncio de Bajo Rendimiento / No Recomendable (*Low Engagement*)**  
  Anuncios con baja afinidad temática o alta probabilidad de abandono.

### 5.2 Atributo Numérico Discriminante ($x$)
Se formula el **Tiempo de Retención Efectivo Proyectado** (en segundos):
$$x = \text{duracion} \times \text{tasa\_retencion\_base} \times \text{Afinidad}(u, a)$$
Este escalar captura la calidad del anuncio ponderada por las preferencias del usuario objetivo.

### 5.3 Enfoque Matemático (Media de las Medias)
1. **Medias de Clase:** Se seleccionan al menos 10 datos de entrenamiento representativos por clase:
   $$\mu_1 = \frac{1}{N_1}\sum_{i=1}^{N_1} x_i^{(1)}, \quad \mu_2 = \frac{1}{N_2}\sum_{i=1}^{N_2} x_i^{(2)}$$
2. **Punto de Corte (Frontera de Decisión):** Se calcula como el punto medio equidistante entre ambas medias:
   $$x_{\text{corte}} = \frac{\mu_1 + \mu_2}{2}$$
3. **Regla de Decisión:**
   $$\hat{y} = \begin{cases} \text{Clase 1 (Recomendable)}, & \text{si } x_{\text{nuevo}} \ge x_{\text{corte}} \\ \text{Clase 2 (No Recomendable)}, & \text{si } x_{\text{nuevo}} < x_{\text{corte}} \end{cases}$$

### 5.4 Evaluación de Casos Nuevos
El sistema evalúa al menos 5 anuncios no vistos del catálogo, calculando su atributo $x$, la distancia $|x - x_{\text{corte}}|$ y asignando la clase correspondiente mediante una tabla explicativa en consola.

---

## 6. Agrupamiento No Supervisado con K-Medias (2D)

El **Módulo 12** implementa el algoritmo de aprendizaje no supervisado **K-Medias (K-Means) en 2 dimensiones** para segmentar anuncios digitales del catálogo en grupos homogéneos y apoyar decisiones estratégicas de pauta publicitaria.

### 6.1 Conjunto de Datos Respaldado (`data/kmeans_ads_data.csv`)
* **Registros:** $N = 24$ anuncios extraídos de forma estratificada y reproducible (4 por cada una de las 6 categorías del catálogo con `RANDOM_SEED = 100`) y respaldados en `data/kmeans_ads_data.csv`.
* **Atributo $X$ (Duración):** Duración del anuncio en segundos (`10.0` a `60.0` s).
* **Atributo $Y$ (Porcentaje de Afinidad):** Similitud coseno con el usuario escalada a porcentaje (`Afinidad * 100`, rango `0` a `100 %`). Este escalado equilibra la magnitud de ambos ejes para evitar que la duración domine el cálculo de distancia euclidiana.

### 6.2 Valor de $k$, Distancia Euclidiana y Convergencia
* **Número de clústeres:** $k = 3$ por defecto (configurable interactivamente entre $k = 2$ y $k = 3$).
* **Inicialización reproducible:** Se eligen $k$ anuncios reales espaciados del conjunto de datos (primero, medio y último tras ordenarlos por afinidad y duración), garantizando resultados 100% deterministas.
* **Fórmula de distancia euclidiana 2D:**
  $$d\big((x, y), (c_x, c_y)\big) = \sqrt{(x - c_x)^2 + (y - c_y)^2}$$
* **Actualización de centroides:** En cada iteración se recalcula cada centroide como el promedio de las coordenadas $(x, y)$ de sus anuncios asignados (con protección ante clústeres vacíos para evitar divisiones entre cero).
* **Criterio de convergencia:** El algoritmo imprime en consola cada iteración (asignación de anuncios y nuevos centroides) y se detiene cuando el desplazamiento máximo entre centroides consecutivos es menor a `1e-6` (con un límite de seguridad de `100` iteraciones). Al finalizar, muestra una tabla resumen con los centroides definitivos, conteo de anuncios y perfil de negocio sugerido por clúster.

---

## 7. Arquitectura del Proyecto

```
Proyecto_IA/
├── data/
│   ├── ads_catalog.csv              # Catálogo generado con 100 anuncios
│   ├── user_profile.json            # Perfil sintético con preferencias de usuario
│   └── kmeans_ads_data.csv          # Dataset 2D respaldado (24 anuncios) para Módulo 12
├── src/
│   ├── algorithms/                  # Metaheurísticas de optimización
│   │   ├── hill_climbing.py         # Módulo 2: Búsqueda local estricta
│   │   ├── simulated_annealing.py   # Módulo 3: Recocido simulado
│   │   └── genetic_algorithm.py     # Módulos 5-8: Algoritmo genético
│   ├── core/                        # Núcleo matemático y modelos analíticos
│   │   ├── cost_function.py         # Cálculo de fatiga, tiempo y fitness
│   │   ├── neighborhood.py          # Operadores swap, replace, invert
│   │   ├── csp.py                   # Módulo 10: Auditoría de restricciones CSP
│   │   ├── linear_discriminant.py   # Módulo 11: Discriminante lineal 1D
│   │   └── kmeans.py                # Módulo 12: Agrupamiento K-Medias (2D)
│   ├── models/                      # Entidades del dominio
│   │   ├── ad.py                    # Dataclass Ad
│   │   ├── slate.py                 # Secuencia ordenada Slate
│   │   └── user.py                  # Dataclass UserProfile y afinidad coseno
│   ├── utils/                       # Generación de datos y visualización
│   │   ├── data_generator.py        # Generador con semilla reproducible
│   │   ├── data_loader.py           # Carga de datasets e inicialización de S_0
│   │   └── visualizer.py            # Tablas comparativas y gráficos matplotlib
│   ├── config.py                    # Hiperparámetros globales del sistema
│   └── main.py                      # Menú principal interactivo de consola (Opciones 1-9)
├── requirements.txt                 # Dependencias del proyecto
└── README.md                        # Documentación técnica completa
```

---
