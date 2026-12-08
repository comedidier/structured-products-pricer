"""Tests de la reverse convertible à barrière."""

from dataclasses import replace

import numpy as np
import pytest

from pricer.market import Market
from pricer.products.reverse_convertible import BarrierReverseConvertible

MKT = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.25, funding_spread=0.005)


# --- Payoff -----------------------------------------------------------------

def test_remboursement():
    brc = BarrierReverseConvertible(maturity=1)
    S_T = np.array([120.0, 75.0, 75.0, 50.0, 105.0])
    touchee = np.array([False, False, True, True, True])
    attendu = [
        100.0,  # hausse : 100
        100.0,  # baisse de 25 % mais barrière jamais touchée : 100
        75.0,  # barrière touchée et fin sous 100 : on subit la baisse
        50.0,
        100.0,  # barrière touchée mais remonté au-dessus de 100 : 100
    ]
    assert brc.redemption(S_T, touchee, 100.0) == pytest.approx(attendu)


def test_echeancier():
    brc = BarrierReverseConvertible(maturity=1, coupon_frequency=4)
    assert brc.coupon_dates() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError):
        BarrierReverseConvertible(maturity=1.1, coupon_frequency=4)  # 4,4 coupons : impossible
    with pytest.raises(ValueError):
        BarrierReverseConvertible(maturity=1, barrier_type="americaine")


# --- Pricing ----------------------------------------------------------------

@pytest.mark.parametrize("barrier_type", ["european", "daily"])
@pytest.mark.parametrize("barrier", [0.6, 0.8])
def test_decomposition_vs_monte_carlo(barrier_type, barrier):
    brc = BarrierReverseConvertible(maturity=1, barrier=barrier, barrier_type=barrier_type)
    prix_mc, se = brc.price_mc(MKT, n_paths=100_000, seed=31)
    assert abs(prix_mc - brc.price(MKT)) < 3 * se


def test_coupon_au_pair():
    brc = BarrierReverseConvertible(maturity=1)
    c = brc.fair_coupon(MKT, margin=0.01)
    assert replace(brc, coupon=c).price(MKT) == pytest.approx(99.0)


# --- Intuitions de structuration -----------------------------------------------

def test_vol_plus_haute_donne_plus_de_coupon():
    """L'investisseur vend un put : plus la vol est haute, plus il est payé."""
    brc = BarrierReverseConvertible(maturity=1)
    assert brc.fair_coupon(replace(MKT, vol=0.35)) > brc.fair_coupon(MKT)


def test_barriere_plus_haute_donne_plus_de_coupon():
    """Barrière plus proche = plus de risque = coupon plus élevé."""
    coupons = [BarrierReverseConvertible(maturity=1, barrier=b).fair_coupon(MKT) for b in (0.5, 0.6, 0.7, 0.8)]
    assert np.all(np.diff(coupons) > 0)


def test_barriere_quotidienne_paie_plus_que_europeenne():
    quotidienne = BarrierReverseConvertible(maturity=1, barrier_type="daily").fair_coupon(MKT)
    europeenne = BarrierReverseConvertible(maturity=1, barrier_type="european").fair_coupon(MKT)
    assert quotidienne > europeenne


def test_statistiques_de_risque():
    stats = BarrierReverseConvertible(maturity=1).risk_stats(MKT, n_paths=50_000, seed=32)
    assert 0 < stats["proba_perte_en_capital"] <= stats["proba_barriere_touchee"] < 1
    # En cas de perte, on récupère forcément moins que 100
    assert stats["remboursement_moyen_si_perte"] < 100
