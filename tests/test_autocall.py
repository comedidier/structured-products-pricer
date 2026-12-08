"""
Tests de l'autocall Phoenix.

Il n'existe pas de formule fermée pour l'autocall complet. On le valide donc :
  1. sur des trajectoires écrites à la main, où l'on connaît le résultat ;
  2. sur des cas limites où le produit se réduit à des options connues.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from pricer.barriers import european_down_and_in_put
from pricer.market import Market
from pricer.products.autocall import PhoenixAutocall

MKT = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.20, funding_spread=0.005)
TAUX_ZERO = Market(spot=100.0, rate=0.0, div_yield=0.0, vol=0.20)  # pas d'actualisation : calculs à la main faciles

# Produit simple pour les tests à la main : 1 an, 4 observations, coupon 8 %/an = 2 par trimestre
AC = PhoenixAutocall(maturity=1, coupon=0.08, observation_frequency=4)


def pv(produit, *trajectoire):
    """Valeur des flux pour UNE trajectoire de performances donnée à la main."""
    return produit.cash_flows(np.array([trajectoire]), TAUX_ZERO)["pv"][0]


# --- 1. Trajectoires écrites à la main ---------------------------------------------

def test_rappel_a_la_premiere_date():
    """Perf 105 % au 1er trimestre : rappel, on reçoit 100 + 1 coupon de 2."""
    assert pv(AC, 1.05, 0.0, 0.0, 0.0) == pytest.approx(102.0)


def test_effet_memoire():
    """65 % (pas de coupon), 75 % (coupon + coupon en retard), 102 % (rappel + coupon)."""
    assert pv(AC, 0.65, 0.75, 1.02, 0.0) == pytest.approx(2 * 2 + 2 + 100)


def test_sans_memoire():
    """Même trajectoire sans mémoire : le coupon manqué est perdu."""
    assert pv(replace(AC, memory=False), 0.65, 0.75, 1.02, 0.0) == pytest.approx(2 + 2 + 100)


def test_maturite_au_dessus_de_la_protection():
    """Jamais rappelé, finit à 65 % : capital protégé (100), mais pas de coupon (sous 70 %)."""
    assert pv(AC, 0.9, 0.8, 0.75, 0.65) == pytest.approx(2 + 2 + 2 + 100)


def test_maturite_sous_la_protection():
    """Finit à 50 % : on récupère 50, et les coupons déjà touchés restent acquis."""
    assert pv(AC, 0.9, 0.6, 0.55, 0.50) == pytest.approx(2 + 50)


def test_dernier_coupon_avec_memoire():
    """Coupons manqués puis 72 % à maturité : tous les coupons sont rattrapés, capital protégé."""
    assert pv(AC, 0.6, 0.6, 0.6, 0.72) == pytest.approx(4 * 2 + 100)


# --- 2. Cas limites où le produit se réduit à des options connues -------------------

def test_coupons_seuls_egalent_des_digitales():
    """
    Jamais rappelé, capital toujours protégé, sans mémoire : le produit vaut
    un zéro-coupon + une série de calls digitaux (coupon payé si S_t >= barrière).
    """
    produit = PhoenixAutocall(maturity=3, coupon=0.06, observation_frequency=2,
                              autocall_barrier=1e9, protection_barrier=0.0, memory=False)
    prix_mc, se = produit.price_mc(MKT, n_paths=300_000, seed=41)

    r_fin = MKT.rate + MKT.funding_spread
    t = produit.observation_dates()
    d2 = (np.log(1 / produit.coupon_barrier) + (MKT.rate - MKT.div_yield - 0.5 * MKT.vol**2) * t) / (MKT.vol * np.sqrt(t))
    proba_coupon = norm.cdf(d2)  # probabilité risque-neutre que S_t >= 70 % de S0
    exact = (100 * np.exp(-r_fin * 3)
             + np.sum(100 * 0.06 / 2 * np.exp(-r_fin * t) * proba_coupon))
    assert abs(prix_mc - exact) < 3 * se


def test_sans_coupon_ni_rappel_egale_reverse_convertible_europeenne():
    """Coupon nul et jamais rappelé : zéro-coupon - put down-and-in européen."""
    mkt = replace(MKT, funding_spread=0.0)
    produit = PhoenixAutocall(maturity=5, coupon=0.0, autocall_barrier=1e9)
    prix_mc, se = produit.price_mc(mkt, n_paths=300_000, seed=42)
    exact = 100 * np.exp(-mkt.rate * 5) - european_down_and_in_put(
        100, 100, 60, 5, mkt.rate, mkt.div_yield, mkt.vol)
    assert abs(prix_mc - exact) < 3 * se


# --- 3. Structuration et intuitions --------------------------------------------------

def test_coupon_au_pair():
    ac = PhoenixAutocall()
    c = ac.fair_coupon(MKT, margin=0.01, seed=7)
    assert replace(ac, coupon=c).price_mc(MKT, seed=7)[0] == pytest.approx(99.0)


@pytest.mark.parametrize("parametre, bas, haut", [
    ("vol", 0.15, 0.30),  # vol haute : le put vendu vaut plus, coupon plus élevé
    ("div_yield", 0.0, 0.04),  # dividendes élevés : le forward baisse, plus de risque
])
def test_coupon_augmente_avec_le_risque_de_marche(parametre, bas, haut):
    ac = PhoenixAutocall()
    c_bas = ac.fair_coupon(replace(MKT, **{parametre: bas}))
    c_haut = ac.fair_coupon(replace(MKT, **{parametre: haut}))
    assert c_haut > c_bas


def test_protection_plus_basse_donne_moins_de_coupon():
    """Barrière à 50 % au lieu de 70 % : l'investisseur est mieux protégé, il est moins payé."""
    coupons = [PhoenixAutocall(protection_barrier=b).fair_coupon(MKT) for b in (0.5, 0.6, 0.7)]
    assert coupons[0] < coupons[1] < coupons[2]


def test_la_memoire_a_un_cout():
    """L'effet mémoire protège l'investisseur : à prix égal, le coupon est plus faible."""
    assert PhoenixAutocall(memory=True).fair_coupon(MKT) < PhoenixAutocall(memory=False).fair_coupon(MKT)


def test_greeks_de_l_investisseur():
    """L'investisseur est long le sous-jacent (delta > 0) et vendeur de volatilité (vega < 0)."""
    ac = PhoenixAutocall()
    g = replace(ac, coupon=ac.fair_coupon(MKT)).greeks(MKT, n_paths=100_000)
    assert g["delta"] > 0
    assert g["vega"] < 0


def test_statistiques():
    ac = PhoenixAutocall()
    stats = replace(ac, coupon=ac.fair_coupon(MKT)).risk_stats(MKT, n_paths=100_000)
    somme = sum(stats["proba_rappel_par_date"].values())
    assert somme == pytest.approx(stats["proba_rappel_total"])
    assert stats["proba_rappel_total"] + stats["proba_perte_en_capital"] <= 1
    assert 0.25 <= stats["duree_de_vie_moyenne"] <= 5


def test_maturite_entiere_ou_decimale():
    """maturity=5 et maturity=5.0 doivent donner exactement les mêmes résultats."""
    a = PhoenixAutocall(maturity=5).risk_stats(MKT, n_paths=20_000)
    b = PhoenixAutocall(maturity=5.0).risk_stats(MKT, n_paths=20_000)
    assert a["duree_de_vie_moyenne"] == pytest.approx(b["duree_de_vie_moyenne"])
    assert a["proba_rappel_par_date"][0.25] == pytest.approx(b["proba_rappel_par_date"][0.25])
