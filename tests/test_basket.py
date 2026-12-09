"""Étape 13 : paniers (worst-of, best-of, pondéré), corrélation, calendrier commun."""
import time
import tracemalloc
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pricer.basket import BasketMarket, cholesky_correlation, greeks_panier, simulate_basket_on_grid
from pricer.calendars import CalendrierBourse, CalendrierPanier
from pricer.market import Market
from pricer.market_data import historical_correlation
from pricer.products.autocall import Autocall
from pricer.products.capital_protected import CapitalProtectedNote
from pricer.products.reverse_convertible import BarrierReverseConvertible

MKT = Market(spot=50.0, rate=0.03, div_yield=0.02, vol=0.30, funding_spread=0.005)


def une_action(**kwargs):
    """Le même marché, sous forme de panier d'une seule action."""
    return BasketMarket(spots=(50.0,), vols=(0.30,), div_yields=(0.02,), correlation=((1.0,),),
                        rate=0.03, funding_spread=0.005, **kwargs)


def deux_actions(rho, kind="worst-of", vols=(0.30, 0.30), **kwargs):
    return BasketMarket(spots=(50.0, 80.0), vols=vols, div_yields=(0.02, 0.02),
                        correlation=((1.0, rho), (rho, 1.0)), rate=0.03, funding_spread=0.005, kind=kind, **kwargs)


# --- Le marché du panier ------------------------------------------------------------------------

def test_combinaison_des_performances():
    perfs = np.array([[0.8, 1.2, 1.0]])
    trois = dict(spots=(1, 1, 1), vols=(0.2,) * 3, div_yields=(0,) * 3, correlation=np.eye(3), rate=0.0)
    assert BasketMarket(**trois, kind="worst-of").combine(perfs) == pytest.approx([0.8])
    assert BasketMarket(**trois, kind="best-of").combine(perfs) == pytest.approx([1.2])
    assert BasketMarket(**trois, kind="pondere").combine(perfs) == pytest.approx([1.0])  # équipondéré
    assert BasketMarket(**trois, kind="pondere", weights=(0.5, 0.25, 0.25)).combine(perfs) == pytest.approx([0.95])


def test_poids_et_type_invalides_refuses():
    with pytest.raises(ValueError, match="sommer à 100 %"):
        deux_actions(0.5, kind="pondere", weights=(0.7, 0.7))
    with pytest.raises(ValueError, match="type de panier inconnu"):
        deux_actions(0.5, kind="moyenne")
    with pytest.raises(ValueError, match="de 1 à 3 actions"):
        BasketMarket(spots=(1,) * 4, vols=(0.2,) * 4, div_yields=(0,) * 4, correlation=np.eye(4), rate=0.0)


def test_cholesky_refuse_une_matrice_non_definie_positive():
    incoherente = [[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]]
    with pytest.raises(ValueError, match="pas définie positive"):
        cholesky_correlation(incoherente)
    with pytest.raises(ValueError, match="symétrique"):
        cholesky_correlation([[1, 0.5], [0.2, 1]])
    with pytest.raises(ValueError, match="diagonale"):
        cholesky_correlation([[1, 0.5], [0.5, 0.9]])
    with pytest.raises(ValueError, match="entre -1 et 1"):
        cholesky_correlation([[1, 1.5], [1.5, 1]])
    L = cholesky_correlation([[1, 0.6], [0.6, 1]])
    assert L @ L.T == pytest.approx(np.array([[1, 0.6], [0.6, 1]]))


def test_correlation_de_1_acceptee():
    """Semi-définie positive : deux actions qui bougent exactement ensemble."""
    assert cholesky_correlation([[1, 1], [1, 1]]) == pytest.approx(np.array([[1, 0], [1, 0]]))


# --- Simulation ---------------------------------------------------------------------------------

def test_correlation_empirique_proche_de_la_matrice():
    correlation = np.array([[1, 0.6, 0.2], [0.6, 1, -0.3], [0.2, -0.3, 1]])
    panier = BasketMarket(spots=(1, 1, 1), vols=(0.2, 0.3, 0.4), div_yields=(0, 0.01, 0.02),
                          correlation=correlation, rate=0.03)
    niveaux = simulate_basket_on_grid(panier, [0.5, 1.0], 200_000, seed=1)
    rendements = np.log(niveaux[:, 1, :] / niveaux[:, 0, :])
    assert np.corrcoef(rendements.T) == pytest.approx(correlation, abs=0.01)


def test_chaque_action_est_risque_neutre():
    """E[Sᵢ(T)] = Sᵢ₀ e^((r − qᵢ)T), à 3 erreurs standard près."""
    panier = BasketMarket(spots=(1, 1, 1), vols=(0.2, 0.3, 0.4), div_yields=(0.0, 0.01, 0.04),
                          correlation=[[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]], rate=0.03)
    S_T = simulate_basket_on_grid(panier, [2.0], 200_000, seed=2)[:, -1, :]
    attendu = np.exp((0.03 - np.array([0.0, 0.01, 0.04])) * 2.0)
    erreur = S_T.std(axis=0, ddof=1) / np.sqrt(len(S_T))
    assert np.all(np.abs(S_T.mean(axis=0) - attendu) < 3 * erreur)


# --- Une seule action = le produit actuel, sur les mêmes tirages -----------------------------------

@pytest.mark.parametrize("options", [
    {}, {"calendar_start": 0.1}, {"protection_barrier_type": "daily"},
    {"lookback_period": 0.25, "lookback_frequency": "monthly"}, {"coupon_type": "athena", "airbag": True},
])
def test_une_action_autocall_identique(options):
    ac = Autocall(maturity=3, observation_frequency=4, **options)
    assert ac.fair_coupon(une_action(), n_paths=20_000) == pytest.approx(ac.fair_coupon(MKT, n_paths=20_000), rel=1e-12)
    assert ac.price_mc(une_action(), 20_000, seed=5)[0] == pytest.approx(ac.price_mc(MKT, 20_000, seed=5)[0], rel=1e-12)


@pytest.mark.parametrize("type_barriere", ["daily", "european"])
def test_une_action_reverse_convertible_identique(type_barriere):
    brc = BarrierReverseConvertible(maturity=1, barrier_type=type_barriere)
    assert brc.price_mc(une_action(), 50_000, seed=3)[0] == pytest.approx(brc.price_mc(MKT, 50_000, seed=3)[0],
                                                                         rel=1e-12)
    # Le Monte Carlo du panier retrouve la formule fermée de l'action seule
    prix, erreur = brc.price_mc(une_action(), 200_000, seed=4)
    assert abs(prix - brc.price(MKT)) < 3 * erreur + (0.05 if type_barriere == "daily" else 0)


def test_une_action_note_identique():
    note = CapitalProtectedNote(maturity=5, cap=0.5, coupon_frequency=1, n_guaranteed=1, guaranteed_coupon=0.01,
                                conditional_coupon=0.03, coupon_barrier=0.8, memory=True)
    assert note.conditional_coupons_mc(une_action())[0] == pytest.approx(note.conditional_coupons_mc(MKT)[0], rel=1e-12)
    # Jambe optionnelle : Monte Carlo du panier ≈ formule fermée
    assert replace(note, n_paths=400_000).option_value_per_participation(une_action()) == pytest.approx(
        note.option_value_per_participation(MKT), rel=0.01)


def test_deux_actions_identiques_correlation_1():
    """worst-of = best-of = panier : les deux actions sont la même ; et ≈ l'action seule."""
    ac = Autocall(maturity=3, observation_frequency=4)
    coupons = {kind: ac.fair_coupon(deux_actions(1.0, kind), n_paths=40_000) for kind in ("worst-of", "best-of", "pondere")}
    assert coupons["worst-of"] == pytest.approx(coupons["best-of"], rel=1e-12)
    assert coupons["worst-of"] == pytest.approx(coupons["pondere"], rel=1e-12)
    assert coupons["worst-of"] == pytest.approx(ac.fair_coupon(MKT, n_paths=40_000), abs=0.005)


# --- Effets économiques ---------------------------------------------------------------------------

def test_coupon_worst_of_superieur_action_seule_superieur_best_of():
    ac = Autocall(maturity=3, observation_frequency=4)
    worst = ac.fair_coupon(deux_actions(0.5, "worst-of"), n_paths=40_000)
    seule = ac.fair_coupon(MKT, n_paths=40_000)
    best = ac.fair_coupon(deux_actions(0.5, "best-of"), n_paths=40_000)
    assert worst > seule > best


def test_worst_of_le_coupon_baisse_quand_la_correlation_monte():
    """L'investisseur d'un worst-of est « long corrélation »."""
    ac = Autocall(maturity=3, observation_frequency=4)
    coupons = [ac.fair_coupon(deux_actions(rho), n_paths=40_000) for rho in (0.0, 0.4, 0.8)]
    assert coupons[0] > coupons[1] > coupons[2]


def test_reverse_convertible_et_note_sur_panier():
    brc = BarrierReverseConvertible(maturity=1, barrier_type="european")
    assert brc.fair_coupon(deux_actions(0.5, "worst-of")) > brc.fair_coupon(MKT)
    note = CapitalProtectedNote(maturity=5)
    # Note sur best-of : l'option vaut plus cher, la participation au pair baisse
    assert note.fair_participation(deux_actions(0.5, "best-of"), 0.01) < note.fair_participation(MKT, 0.01)


def test_best_strike_un_niveau_de_reference_par_action():
    """Chaque action prend son propre plus bas : le niveau initial du panier baisse, le coupon aussi."""
    ac = Autocall(maturity=3, observation_frequency=4, calendar_start=0.25)
    best = replace(ac, lookback_period=0.25, lookback_frequency="monthly")
    assert best.fair_coupon(deux_actions(0.5), n_paths=40_000) < ac.fair_coupon(deux_actions(0.5), n_paths=40_000)


def test_greeks_par_action_et_sensibilite_a_la_correlation():
    ac = Autocall(maturity=3, observation_frequency=4, coupon=0.10)
    greeks = ac.greeks(deux_actions(0.5, vols=(0.25, 0.40)), n_paths=20_000)
    assert len(greeks["delta"]) == 2 and len(greeks["vega"]) == 2
    assert all(d > 0 for d in greeks["delta"])  # l'investisseur est long les actions
    assert all(v < 0 for v in greeks["vega"])  # et court la vol
    assert greeks["correlation"] > 0  # long corrélation
    # Une action seule : pas de sensibilité à la corrélation
    assert greeks_panier(lambda m: ac.price_mc(m, 10_000, seed=1)[0], une_action())["correlation"] is None


# --- Performance ----------------------------------------------------------------------------------

def test_worst_of_3_actions_barriere_quotidienne_rapide_et_econome():
    panier = BasketMarket(spots=(1, 1, 1), vols=(0.25, 0.3, 0.35), div_yields=(0.02,) * 3,
                          correlation=[[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]], rate=0.03, funding_spread=0.005)
    ac = Autocall(maturity=5, observation_frequency=4, protection_barrier_type="daily")
    tracemalloc.start()
    debut = time.perf_counter()
    coupon = ac.fair_coupon(panier, n_paths=50_000)
    duree = time.perf_counter() - debut
    _, pic = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert 0 < coupon < 1
    assert duree < 10  # quelques secondes
    assert pic < 300e6


# --- Données : corrélation historique et calendrier commun -------------------------------------------

def test_correlation_historique_sur_les_dates_communes():
    rng = np.random.default_rng(0)
    jours = pd.bdate_range("2025-12-01", periods=300)
    chocs = rng.standard_normal((300, 2))
    a = pd.Series(100 * np.exp(np.cumsum(0.01 * chocs[:, 0])), index=jours)
    b = pd.Series(50 * np.exp(np.cumsum(0.01 * (0.8 * chocs[:, 0] + 0.6 * chocs[:, 1]))), index=jours)
    b = b.drop(jours[[10, 50, 100]])  # jours fériés sur la place de b
    matrice, n = historical_correlation([a, b])
    assert matrice.shape == (2, 2) and matrice[0, 0] == pytest.approx(1)
    assert matrice[0, 1] == pytest.approx(0.8, abs=0.1)
    assert n == 252


def test_calendrier_panier_saute_un_ferie_d_une_seule_place():
    paris = CalendrierBourse("XPAR", "Euronext Paris", debut=date(2026, 12, 1))
    new_york = CalendrierBourse("XNYS", "New York", debut=date(2026, 12, 1))
    panier = CalendrierPanier([paris, new_york])
    lundi_de_paques = date(2027, 3, 29)  # fermé à Paris, ouvert à New York
    assert not paris.est_ouvert(lundi_de_paques) and new_york.est_ouvert(lundi_de_paques)
    assert panier.jour_ouvre_suivant(lundi_de_paques) == date(2027, 3, 30)
    assert panier.jour_ouvre_suivant(date(2027, 7, 5)) == date(2027, 7, 6)  # fête nationale américaine (observée)
    assert panier.nom == "Euronext Paris + New York"
