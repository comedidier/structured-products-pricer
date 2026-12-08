"""
Tests du moteur Monte Carlo : on le valide contre Black-Scholes.

Si ces tests passent, on peut faire confiance au moteur pour les produits
où il n'existe pas de formule fermée (autocall, barrières...).
"""

import numpy as np
import pytest

from pricer.black_scholes import bs_price
from pricer.monte_carlo import simulate_gbm, mc_european_price

S0, r, q, sigma, T = 100.0, 0.03, 0.02, 0.25, 2.0


def test_forme_des_trajectoires():
    paths = simulate_gbm(S0, r, q, sigma, T, n_steps=24, n_paths=1000, seed=1)
    assert paths.shape == (1000, 25)  # 24 pas + le point de départ
    assert np.all(paths[:, 0] == S0)  # toutes les trajectoires partent de S0
    assert np.all(paths > 0)  # un GBM ne devient jamais négatif


def test_martingale():
    """
    Sous la proba risque-neutre, E[S(T)] = S0 e^((r-q)T).
    C'est LE test de base d'un moteur de simulation.
    """
    paths = simulate_gbm(S0, r, q, sigma, T, n_steps=12, n_paths=200_000, seed=2)
    S_T = paths[:, -1]
    attendu = S0 * np.exp((r - q) * T)
    erreur_standard = S_T.std(ddof=1) / np.sqrt(len(S_T))
    assert abs(S_T.mean() - attendu) < 3 * erreur_standard


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", [80, 100, 120])
def test_mc_converge_vers_black_scholes(option_type, K):
    """Le prix Monte Carlo doit être à moins de 3 erreurs standard du prix exact."""
    prix_mc, se = mc_european_price(S0, K, T, r, q, sigma, option_type, n_paths=200_000, seed=3)
    prix_bs = bs_price(S0, K, T, r, q, sigma, option_type)
    assert abs(prix_mc - prix_bs) < 3 * se


def test_reproductible_avec_seed():
    """Même seed = même résultat : indispensable pour débugger."""
    a = mc_european_price(S0, 100, T, r, q, sigma, "call", n_paths=10_000, seed=7)
    b = mc_european_price(S0, 100, T, r, q, sigma, "call", n_paths=10_000, seed=7)
    assert a == b
