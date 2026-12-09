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


# --- Étape 10c : coupons garantis et coupons conditionnels -------------------------------------

MKT_SPREAD = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.20, funding_spread=0.01)


def note_a_coupons(**kwargs):
    parametres = dict(maturity=5, coupon_frequency=1, guaranteed_coupon=0.02, n_guaranteed=2,
                      conditional_coupon=0.04, coupon_barrier=0.8)
    return CapitalProtectedNote(**(parametres | kwargs))


def test_sans_coupon_exactement_la_note_actuelle():
    note = CapitalProtectedNote(maturity=5, participation=0.7, cap=0.5)
    attendu = note.zero_coupon_value(MKT_SPREAD) + 0.7 * note.option_value_per_participation(MKT_SPREAD)
    assert note.coupons_value(MKT_SPREAD) == 0.0
    assert note.price(MKT_SPREAD) == attendu
    # une fréquence choisie sans aucun coupon ne change rien
    assert replace(note, coupon_frequency=4).price(MKT_SPREAD) == attendu


def test_coupons_garantis_valeur_actualisee_exacte():
    base = CapitalProtectedNote(maturity=4, participation=0.5)
    avec = replace(base, coupon_frequency=2, guaranteed_coupon=0.03, n_guaranteed=3)
    r = MKT_SPREAD.rate + MKT_SPREAD.funding_spread
    flux = sum(100 * 0.03 / 2 * np.exp(-r * t) for t in (0.5, 1.0, 1.5))
    assert avec.price(MKT_SPREAD) - base.price(MKT_SPREAD) == pytest.approx(flux, rel=1e-12)


def test_coupons_tous_garantis():
    note = CapitalProtectedNote(maturity=3, coupon_frequency=4, guaranteed_coupon=0.02, n_guaranteed=12)
    assert len(note.coupon_dates()) == 12 and len(note.conditional_dates()) == 0
    with pytest.raises(ValueError, match="tous les coupons sont garantis"):
        note.fair_conditional_coupon(MKT_SPREAD)


@pytest.mark.parametrize("frequence, garantis", [(1, 0), (4, 3), (2, 2)])
def test_conditionnel_sans_memoire_formule_fermee_egale_monte_carlo(frequence, garantis):
    note = note_a_coupons(coupon_frequency=frequence, n_guaranteed=garantis, memory=False)
    ferme = note.conditional_coupons_value(MKT_SPREAD)
    mc, erreur = note.conditional_coupons_mc(MKT_SPREAD, n_paths=200_000, seed=4)
    assert ferme > 0
    assert abs(ferme - mc) < 3 * erreur


def test_memoire_superieure_ou_egale_sans_memoire():
    sans = note_a_coupons(memory=False, coupon_barrier=1.0)
    avec = replace(sans, memory=True)
    v_sans, _ = sans.conditional_coupons_mc(MKT_SPREAD, seed=7)
    v_avec, _ = avec.conditional_coupons_mc(MKT_SPREAD, seed=7)
    assert v_avec >= v_sans
    assert v_avec > v_sans + 0.1  # avec une barrière à 100 %, la mémoire vaut vraiment quelque chose
    assert avec.price(MKT_SPREAD) > sans.price(MKT_SPREAD)


def test_memoire_reproductible_avec_le_seed():
    note = note_a_coupons(memory=True)
    assert note.price(MKT_SPREAD) == note.price(MKT_SPREAD)


def test_plus_de_coupons_garantis_participation_plus_basse():
    participations = [note_a_coupons(n_guaranteed=n, conditional_coupon=0.0).fair_participation(MKT_SPREAD, 0.01)
                      for n in range(0, 4)]
    assert all(a > b for a, b in zip(participations, participations[1:]))


def test_coupon_conditionnel_fait_baisser_la_participation():
    sans = CapitalProtectedNote(maturity=5).fair_participation(MKT_SPREAD, 0.01)
    avec = note_a_coupons(n_guaranteed=0).fair_participation(MKT_SPREAD, 0.01)
    assert avec < sans


def test_barriere_plus_haute_coupon_au_pair_plus_eleve():
    coupons = [note_a_coupons(participation=0.3, coupon_barrier=b).fair_conditional_coupon(MKT_SPREAD, 0.01)
               for b in (0.6, 0.8, 1.0)]
    assert coupons[0] < coupons[1] < coupons[2]


@pytest.mark.parametrize("memoire", [False, True])
def test_au_pair_le_prix_vaut_100_moins_la_marge(memoire):
    note = note_a_coupons(memory=memoire, coupon_frequency=2)
    # Paramètre résolu : la participation
    au_pair = replace(note, participation=note.fair_participation(MKT_SPREAD, 0.01))
    assert au_pair.price(MKT_SPREAD) == pytest.approx(99.0)
    # Paramètre résolu : le coupon conditionnel
    note = replace(note, participation=0.3)
    au_pair = replace(note, conditional_coupon=note.fair_conditional_coupon(MKT_SPREAD, 0.01))
    assert au_pair.price(MKT_SPREAD) == pytest.approx(99.0)


def test_coupons_trop_chers_refuses():
    with pytest.raises(ValueError, match="Les coupons coûtent plus"):
        note_a_coupons(guaranteed_coupon=0.10, n_guaranteed=5).fair_participation(MKT_SPREAD)
    with pytest.raises(ValueError, match="Pas de budget"):
        note_a_coupons(participation=2.0).fair_conditional_coupon(MKT_SPREAD)


def test_parametres_de_coupon_invalides():
    with pytest.raises(ValueError, match="entre 0 et 5"):
        note_a_coupons(n_guaranteed=6)
    with pytest.raises(ValueError, match="fréquence"):
        note_a_coupons(coupon_frequency=3)
    with pytest.raises(ValueError, match="date de coupon"):
        note_a_coupons(maturity=2.5, coupon_frequency=1)
