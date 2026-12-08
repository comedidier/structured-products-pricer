"""Tests de la note à capital garanti."""

from dataclasses import replace

import numpy as np
import pytest

from pricer.market import Market
from pricer.products.capital_protected import CapitalProtectedNote

MKT = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.20)


# --- Payoff -----------------------------------------------------------------

def test_payoff_en_cas_de_baisse():
    """Le sous-jacent perd 30 % : l'investisseur récupère son capital."""
    note = CapitalProtectedNote(maturity=5, participation=0.8)
    assert note.payoff(np.array([70.0]), 100.0)[0] == pytest.approx(100.0)


def test_payoff_en_cas_de_hausse():
    """+30 % avec 80 % de participation : 100 + 0.8 × 30 = 124."""
    note = CapitalProtectedNote(maturity=5, participation=0.8)
    assert note.payoff(np.array([130.0]), 100.0)[0] == pytest.approx(124.0)


def test_payoff_avec_cap():
    """+50 % mais cap à +20 % : 100 + 0.8 × 20 = 116."""
    note = CapitalProtectedNote(maturity=5, participation=0.8, cap=0.20)
    assert note.payoff(np.array([150.0]), 100.0)[0] == pytest.approx(116.0)


def test_payoff_protection_partielle():
    """Protection à 90 % : on ne récupère que 90 même si le sous-jacent s'effondre."""
    note = CapitalProtectedNote(maturity=5, protection=0.9)
    assert note.payoff(np.array([50.0]), 100.0)[0] == pytest.approx(90.0)


# --- Pricing ----------------------------------------------------------------

@pytest.mark.parametrize("cap", [None, 0.30])
@pytest.mark.parametrize("spread", [0.0, 0.01])
def test_decomposition_vs_monte_carlo(cap, spread):
    """La formule fermée et le Monte Carlo doivent donner le même prix."""
    mkt = replace(MKT, funding_spread=spread)
    note = CapitalProtectedNote(maturity=5, participation=0.7, cap=cap)
    prix_mc, se = note.price_mc(mkt, n_paths=300_000, seed=11)
    assert abs(prix_mc - note.price(mkt)) < 3 * se


def test_pricing_au_pair():
    """Avec la participation calculée, la note vaut exactement 99 (marge de 1 %)."""
    note = CapitalProtectedNote(maturity=5)
    alpha = note.fair_participation(MKT, margin=0.01)
    assert replace(note, participation=alpha).price(MKT) == pytest.approx(99.0)


# --- Intuitions de structuration -----------------------------------------------

def test_taux_plus_hauts_donnent_plus_de_participation():
    """Taux hauts = zéro-coupon moins cher = plus de budget pour les options."""
    note = CapitalProtectedNote(maturity=5)
    alphas = [note.fair_participation(replace(MKT, rate=r)) for r in (0.01, 0.03, 0.05)]
    assert alphas[0] < alphas[1] < alphas[2]


def test_vol_plus_haute_donne_moins_de_participation():
    """Vol haute = options plus chères = on peut en acheter moins."""
    note = CapitalProtectedNote(maturity=5)
    assert note.fair_participation(replace(MKT, vol=0.30)) < note.fair_participation(MKT)


def test_cap_et_spread_augmentent_la_participation():
    note = CapitalProtectedNote(maturity=5)
    alpha = note.fair_participation(MKT)
    # Le cap : on revend la hausse au-delà du cap, ce qui finance plus de participation
    assert replace(note, cap=0.30).fair_participation(MKT) > alpha
    # Le spread de l'émetteur rend le zéro-coupon moins cher
    assert note.fair_participation(replace(MKT, funding_spread=0.01)) > alpha


def test_capital_impossible_a_garantir_avec_taux_negatifs():
    """Taux à -1 % : le zéro-coupon vaut plus de 100, la garantie à 100 % est impossible."""
    note = CapitalProtectedNote(maturity=5)
    with pytest.raises(ValueError):
        note.fair_participation(replace(MKT, rate=-0.01))
