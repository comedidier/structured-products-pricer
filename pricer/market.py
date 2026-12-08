"""
Données de marché utilisées par tous les produits.

Regrouper les paramètres dans un objet évite de passer 5 ou 6 arguments
à chaque fonction, et de les mélanger dans le mauvais ordre.
"""

from dataclasses import dataclass


@dataclass
class Market:
    """Données de marché à la date de pricing."""

    spot: float  # prix actuel du sous-jacent
    rate: float  # taux sans risque continu (0.03 = 3 %)
    div_yield: float  # taux de dividende continu (0.02 = 2 %)
    vol: float  # volatilité (0.20 = 20 %)
    funding_spread: float = 0.0  # spread de financement de l'émetteur (0.005 = 50 bp)
