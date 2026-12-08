"""
Tests de Black-Scholes.

Lancer tous les tests depuis la racine du projet :  pytest
"""

import numpy as np
import pytest

from pricer.black_scholes import bs_price, bs_greeks

# Un jeu de paramètres "standard" réutilisé dans les tests
S, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.0, 0.20


def test_valeurs_de_reference():
    """Valeurs connues (Hull) : call ATM 1 an, r = 5 %, vol = 20 %."""
    assert bs_price(S, K, T, r, q, sigma, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(S, K, T, r, q, sigma, "put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("K_test", [80, 100, 120])
@pytest.mark.parametrize("q_test", [0.0, 0.03])
def test_parite_call_put(K_test, q_test):
    """Parité call-put : C - P = S e^(-qT) - K e^(-rT), vraie sans aucun modèle."""
    call = bs_price(S, K_test, T, r, q_test, sigma, "call")
    put = bs_price(S, K_test, T, r, q_test, sigma, "put")
    assert call - put == pytest.approx(S * np.exp(-q_test * T) - K_test * np.exp(-r * T))


def test_bornes_du_call():
    """Un call vaut au moins sa valeur intrinsèque actualisée et au plus le spot."""
    call = bs_price(S, K, T, r, 0.02, sigma, "call")
    borne_basse = max(S * np.exp(-0.02 * T) - K * np.exp(-r * T), 0)
    assert borne_basse <= call <= S


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greeks_par_differences_finies(option_type):
    """
    On vérifie les formules des greeks en "bumpant" le prix :
    on décale un paramètre d'un petit montant et on regarde la variation du prix.
    C'est exactement la méthode qu'on utilisera pour les produits structurés.
    """
    q_test = 0.02
    g = bs_greeks(S, K, T, r, q_test, sigma, option_type)

    def p(S_=S, T_=T, r_=r, sigma_=sigma):
        return bs_price(S_, K, T_, r_, q_test, sigma_, option_type)

    h = 0.01
    delta_num = (p(S_=S + h) - p(S_=S - h)) / (2 * h)
    gamma_num = (p(S_=S + h) - 2 * p() + p(S_=S - h)) / h**2
    # Bumps "centrés" (+h et -h) : beaucoup plus précis qu'un bump d'un seul côté
    vega_num = (p(sigma_=sigma + 0.01) - p(sigma_=sigma - 0.01)) / 2  # par point de vol
    rho_num = (p(r_=r + 0.01) - p(r_=r - 0.01)) / 2  # par point de taux
    theta_num = p(T_=T - 1 / 365) - p()  # un jour de moins jusqu'à maturité

    assert g["delta"] == pytest.approx(delta_num, rel=1e-4)
    assert g["gamma"] == pytest.approx(gamma_num, rel=1e-3)
    assert g["vega"] == pytest.approx(vega_num, rel=1e-3)
    assert g["rho"] == pytest.approx(rho_num, rel=1e-3)
    assert g["theta"] == pytest.approx(theta_num, rel=1e-2)


def test_type_invalide():
    with pytest.raises(ValueError):
        bs_price(S, K, T, r, q, sigma, "callput")
