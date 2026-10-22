"""
Módulo que contiene los algoritmos de búsqueda y optimización:
  - Hill Climbing (Búsqueda Local)
  - Simulated Annealing (Búsqueda Estocástica)
  - Algoritmo Genético (Algoritmo Evolutivo)
"""

from src.algorithms.hill_climbing import run_hill_climbing, HCResult
from src.algorithms.simulated_annealing import run_simulated_annealing, SAResult
from src.algorithms.genetic_algorithm import run_genetic_algorithm, GAResult

__all__ = [
    "run_hill_climbing",
    "HCResult",
    "run_simulated_annealing",
    "SAResult",
    "run_genetic_algorithm",
    "GAResult",
]
