"""Tests des formules fermées de puts à barrière."""

import numpy as np
import pytest

from pricer.barriers import down_and_in_put, european_down_and_in_put
from pricer.black_scholes import bs_price
from pricer.monte_carlo import simulate_gbm

S, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.02, 0.25
PUT = bs_price(S, K, T, r, q, sigma, "put")


@pytest.mark.parametrize("fonction", [down_and_in_put, european_down_and_in_put])
def test_bornes(fonction):
    """Un put down-and-in vaut entre 0 et le prix du put classique."""
    for H in (40, 60, 80, 95):
        assert 0 <= fonction(S, K, H, T, r, q, sigma) <= PUT + 1e-12


@pytest.mark.parametrize("fonction", [down_and_in_put, european_down_and_in_put])
def test_barriere_croissante(fonction):
    """Plus la barrière est haute, plus elle a de chances d'être touchée, plus le put vaut cher."""
    prix = [fonction(S, K, H, T, r, q, sigma) for H in (40, 50, 60, 70, 80, 90)]
    assert np.all(np.diff(prix) > 0)


def test_cas_limites():
    """Barrière collée au spot : put classique. Barrière très basse : ne vaut rien."""
    assert down_and_in_put(S, K, 99.999, T, r, q, sigma) == pytest.approx(PUT, rel=1e-4)
    assert down_and_in_put(S, K, 5.0, T, r, q, sigma) == pytest.approx(0.0, abs=1e-10)


def test_barriere_continue_plus_chere_que_europeenne():
    """Observée tout le temps, la barrière est plus souvent touchée qu'à maturité seulement."""
    for H in (50, 60, 70, 80):
        assert down_and_in_put(S, K, H, T, r, q, sigma) > european_down_and_in_put(S, K, H, T, r, q, sigma)


def test_europeenne_vs_monte_carlo():
    H = 70.0
    S_T = simulate_gbm(S, r, q, sigma, T, 1, 400_000, seed=21)[:, -1]
    payoff = np.exp(-r * T) * np.where(S_T < H, np.maximum(K - S_T, 0), 0)
    se = payoff.std(ddof=1) / np.sqrt(len(payoff))
    assert abs(payoff.mean() - european_down_and_in_put(S, K, H, T, r, q, sigma)) < 3 * se


def test_quotidienne_vs_monte_carlo():
    """Monte Carlo avec 252 observations par an vs formule continue corrigée (Broadie-Glasserman-Kou)."""
    H, n_steps = 70.0, 252
    rng = np.random.default_rng(22)
    payoffs = []
    for _ in range(5):  # 5 paquets de 40 000 trajectoires
        paths = simulate_gbm(S, r, q, sigma, T, n_steps, 40_000, seed=rng)
        touche = paths.min(axis=1) < H
        payoffs.append(np.where(touche, np.maximum(K - paths[:, -1], 0), 0))
    payoff = np.exp(-r * T) * np.concatenate(payoffs)
    se = payoff.std(ddof=1) / np.sqrt(len(payoff))
    formule = down_and_in_put(S, K, H, T, r, q, sigma, monitoring_dt=T / n_steps)
    assert abs(payoff.mean() - formule) < 3 * se
