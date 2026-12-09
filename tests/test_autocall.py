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
from pricer.black_scholes import bs_price
from pricer.market import Market
from pricer.products.autocall import Autocall, PhoenixAutocall, step_down_barriers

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



# --- Période de non-rappel et barrière dégressive (step-down) ------------------------

def test_non_rappel_a_la_main():
    """
    Non-rappel sur les 2 premières dates : 105 % au 1er trimestre ne rappelle pas
    (mais le coupon est payé), le rappel n'a lieu qu'à la 3e date.
    """
    produit = replace(AC, no_call_periods=2)
    assert pv(produit, 1.05, 1.10, 1.02, 0.0) == pytest.approx(2 + 2 + (2 + 100))


def test_non_rappel_coupons_toujours_observes():
    """Pendant le non-rappel, les coupons et l'effet mémoire fonctionnent normalement."""
    produit = replace(AC, no_call_periods=3)
    assert pv(produit, 0.65, 1.20, 0.75, 0.72) == pytest.approx(2 * 2 + 2 + (2 + 100))


def test_non_rappel_proba_de_rappel_nulle():
    """Avec 4 dates de non-rappel, la probabilité de rappel aux 4 premières dates vaut exactement 0."""
    produit = PhoenixAutocall(maturity=5, observation_frequency=4, no_call_periods=4)
    proba = produit.risk_stats(MKT, n_paths=20_000)["proba_rappel_par_date"]
    dates = list(proba)
    assert all(proba[t] == 0.0 for t in dates[:4])
    assert proba[dates[4]] > 0  # le rappel redevient possible à la 5e date


def test_tout_en_non_rappel_egal_barriere_infinie():
    """Si toutes les dates sont en non-rappel : exactement le produit avec une barrière infinie."""
    produit = PhoenixAutocall(maturity=3, observation_frequency=4, coupon=0.07)
    perfs = produit.simulate_perfs(MKT, n_paths=20_000, seed=1)
    tout_bloque = replace(produit, no_call_periods=12).cash_flows(perfs, MKT)["pv"]
    barriere_infinie = replace(produit, autocall_barrier=np.inf).cash_flows(perfs, MKT)["pv"]
    np.testing.assert_array_equal(tout_bloque, barriere_infinie)


def test_non_rappel_allonge_la_vie_et_baisse_le_coupon():
    """
    Sans rappel possible au début, le produit vit plus longtemps : il verse plus de coupons
    en moyenne. Pour rester au pair, chaque coupon peut donc être plus petit, même si le
    risque de perte augmente (mesuré : 7,1 % -> 6,5 % avec 1 an de non-rappel).
    """
    base = PhoenixAutocall(maturity=5)
    non_rappel = replace(base, no_call_periods=4)
    assert (non_rappel.risk_stats(MKT, n_paths=50_000)["duree_de_vie_moyenne"]
            > base.risk_stats(MKT, n_paths=50_000)["duree_de_vie_moyenne"])
    assert non_rappel.fair_coupon(MKT, n_paths=50_000) < base.fair_coupon(MKT, n_paths=50_000)


def test_step_down_constant_egal_barriere_fixe():
    """Une liste de niveaux tous à 100 % donne exactement le même prix que la barrière fixe."""
    fixe = PhoenixAutocall(maturity=5, observation_frequency=4)
    liste = replace(fixe, autocall_barrier=[1.0] * 20)
    assert liste.price_mc(MKT, n_paths=20_000, seed=3)[0] == fixe.price_mc(MKT, n_paths=20_000, seed=3)[0]


def test_niveaux_du_step_down():
    dates = PhoenixAutocall(maturity=3, observation_frequency=2).observation_dates()  # 0.5, 1, ..., 3
    assert step_down_barriers(dates, 1.00, 0.02) == pytest.approx([1.00, 1.00, 0.98, 0.98, 0.96, 0.96])


def test_step_down_rappelle_plus_souvent():
    """Une barrière qui descend est plus facile à franchir : rappel plus probable."""
    fixe = PhoenixAutocall(maturity=5)
    degressive = replace(fixe, autocall_barrier=step_down_barriers(fixe.observation_dates(), 1.00, 0.05))
    assert (degressive.risk_stats(MKT, n_paths=20_000)["proba_rappel_total"]
            > fixe.risk_stats(MKT, n_paths=20_000)["proba_rappel_total"])


def test_step_down_a_la_main():
    """Barrière 100 %, 90 %, 80 % : 85 % rappelle à la 3e date seulement."""
    produit = replace(AC, autocall_barrier=[1.0, 0.9, 0.8, 0.7])
    assert pv(produit, 0.85, 0.85, 0.85, 0.0) == pytest.approx(2 + 2 + (2 + 100))


def test_niveaux_avec_non_rappel():
    produit = replace(AC, autocall_barrier=[1.0, 0.95, 0.9, 0.85], no_call_periods=2)
    assert produit.autocall_levels().tolist() == [np.inf, np.inf, 0.9, 0.85]


def test_validation_des_parametres():
    with pytest.raises(ValueError, match="un niveau par date"):
        PhoenixAutocall(maturity=1, observation_frequency=4, autocall_barrier=[1.0, 0.95])
    with pytest.raises(ValueError, match="non-rappel"):
        PhoenixAutocall(no_call_periods=-1)



# --- Autocall Athena ------------------------------------------------------------------
# Même produit simple que AC : 1 an, 4 observations, coupon 8 %/an = 2 par trimestre,
# rappel à 100 %, protection à 60 %.
ATHENA = Autocall(maturity=1, coupon=0.08, observation_frequency=4, coupon_type="athena")


def test_athena_rappel_a_la_3e_date():
    """Rappel à la 3e date : 100 + 3 coupons (boule de neige), rien avant."""
    assert pv(ATHENA, 0.9, 0.8, 1.05, 0.0) == pytest.approx(100 + 3 * 2)


def test_athena_rappel_a_la_1re_date():
    assert pv(ATHENA, 1.01, 0.0, 0.0, 0.0) == pytest.approx(100 + 2)


def test_athena_pas_de_coupon_periodique():
    """Au-dessus de 70 % sans rappel : un Phoenix paierait des coupons, pas l'Athena."""
    assert pv(ATHENA, 0.9, 0.9, 0.9, 0.9) == pytest.approx(100)


def test_athena_fin_a_65_avec_protection_60():
    """Jamais rappelé, fin à 65 % (protection 60 %) : 100, sans coupon."""
    assert pv(ATHENA, 0.9, 0.8, 0.7, 0.65) == pytest.approx(100)


def test_athena_coupon_final():
    """Jamais rappelé, fin à 100 % (barrière finale = rappel) : 100 + 4 coupons."""
    assert pv(ATHENA, 0.9, 0.8, 0.7, 1.00) == pytest.approx(100 + 4 * 2)


def test_athena_barriere_finale_plus_basse():
    """Barrière de coupon finale à 80 % : fin à 85 % suffit pour les 4 coupons."""
    produit = replace(ATHENA, final_coupon_barrier=0.80)
    assert pv(produit, 0.9, 0.8, 0.7, 0.85) == pytest.approx(100 + 4 * 2)


def test_athena_sous_la_protection():
    assert pv(ATHENA, 0.9, 0.8, 0.7, 0.50) == pytest.approx(50)


# --- Étape 9c : effet airbag / oxygène (barrière finale abaissée) -----------------------

def test_oxygene_desactive_identique_a_avant():
    """Sans barrière finale (None) : barrière finale = dernière barrière de rappel, flux identiques."""
    perfs = Autocall(maturity=1, observation_frequency=4).simulate_perfs(MKT, n_paths=5_000, seed=1)
    for rappel in (1.0, [1.0, 0.98, 0.96, 0.94]):  # barrière fixe, puis step-down
        sans = replace(ATHENA, autocall_barrier=rappel)
        explicite = replace(sans, final_coupon_barrier=float(np.atleast_1d(rappel)[-1]))
        np.testing.assert_allclose(sans.cash_flows(perfs, MKT)["pv"], explicite.cash_flows(perfs, MKT)["pv"])


def test_oxygene_barriere_finale_60_fin_a_70():
    """Barrière finale à 60 %, jamais rappelé, fin à 70 % : 100 + les 4 coupons accumulés."""
    produit = replace(ATHENA, final_coupon_barrier=0.60)
    assert pv(produit, 0.9, 0.8, 0.7, 0.70) == pytest.approx(100 + 4 * 2)
    assert pv(ATHENA, 0.9, 0.8, 0.7, 0.70) == pytest.approx(100)  # sans oxygène : pas de coupon


def test_oxygene_fait_baisser_le_coupon_au_pair():
    """L'investisseur touche plus souvent les coupons à maturité : la banque paie un coupon plus bas."""
    athena = Autocall(maturity=5, observation_frequency=4, coupon_type="athena", protection_barrier=0.60)
    coupon_sans = athena.fair_coupon(MKT, n_paths=30_000)
    coupon_70 = replace(athena, final_coupon_barrier=0.70).fair_coupon(MKT, n_paths=30_000)
    coupon_60 = replace(athena, final_coupon_barrier=0.60).fair_coupon(MKT, n_paths=30_000)
    assert coupon_60 < coupon_70 < coupon_sans


def test_athena_egal_phoenix_memoire_sur_memes_trajectoires():
    """
    Point clé : sans non-rappel, un Athena est EXACTEMENT un Phoenix à mémoire dont la
    barrière de coupon est égale à la barrière de rappel. Sur les mêmes trajectoires,
    chaque flux actualisé est identique.
    """
    phoenix = PhoenixAutocall(maturity=5, observation_frequency=4, coupon=0.07,
                              autocall_barrier=1.0, coupon_barrier=1.0, memory=True)
    athena = replace(phoenix, coupon_type="athena")
    perfs = phoenix.simulate_perfs(MKT, n_paths=20_000, seed=7)
    np.testing.assert_allclose(athena.cash_flows(perfs, MKT)["pv"],
                               phoenix.cash_flows(perfs, MKT)["pv"], rtol=1e-12)
    assert athena.fair_coupon(MKT, n_paths=20_000) == pytest.approx(
        phoenix.fair_coupon(MKT, n_paths=20_000), rel=1e-10)


def test_athena_different_du_phoenix_avec_non_rappel():
    """
    Avec non-rappel, l'équivalence ne tient plus : à 105 % pendant le non-rappel,
    le Phoenix verse le coupon, l'Athena ne verse rien.
    """
    phoenix = replace(AC, coupon_barrier=1.0, no_call_periods=2)
    athena = replace(phoenix, coupon_type="athena")
    trajectoire = (1.05, 0.9, 0.9, 0.9)
    assert pv(phoenix, *trajectoire) == pytest.approx(2 + 100)
    assert pv(athena, *trajectoire) == pytest.approx(100)


def test_athena_coupon_au_pair_superieur_au_phoenix_70():
    """
    L'Athena (coupon seulement au-dessus de 100 %) paie moins souvent qu'un Phoenix
    avec barrière de coupon à 70 % : pour valoir le pair, son coupon doit être plus haut.
    """
    phoenix = PhoenixAutocall(maturity=5)
    athena = replace(phoenix, coupon_type="athena")
    assert athena.fair_coupon(MKT, n_paths=50_000) > phoenix.fair_coupon(MKT, n_paths=50_000)


def test_alias_phoenix():
    assert PhoenixAutocall is Autocall
    assert PhoenixAutocall().coupon_type == "phoenix"


def test_type_de_coupon_inconnu():
    with pytest.raises(ValueError, match="type de coupon"):
        Autocall(coupon_type="eagle")



# --- Effet airbag (Phoenix et Athena) -------------------------------------------------

def test_airbag_a_la_main():
    """Fin à 45 %, barrière de protection à 60 % : 100 × 45 / 60 = 75 avec airbag, 45 sans."""
    trajectoire = (0.9, 0.6, 0.55, 0.45)
    assert pv(replace(AC, airbag=True), *trajectoire) == pytest.approx(2 + 75)
    assert pv(AC, *trajectoire) == pytest.approx(2 + 45)


def test_airbag_athena_a_la_main():
    assert pv(replace(ATHENA, airbag=True), 0.9, 0.8, 0.7, 0.45) == pytest.approx(75)


def test_airbag_continuite_a_la_barriere():
    """Avec airbag, plus de saut : remboursement à 60 % ≈ remboursement à 59,99 %."""
    avec = replace(AC, airbag=True)
    assert avec.final_redemption(0.5999) == pytest.approx(avec.final_redemption(0.60), abs=0.02)
    # Sans airbag, le saut est de 40 points
    assert AC.final_redemption(0.60) - AC.final_redemption(0.5999) == pytest.approx(40, abs=0.02)


def test_airbag_au_dessus_de_la_protection_ne_change_rien():
    perfs = np.array([0.6, 0.8, 1.2])
    np.testing.assert_array_equal(replace(AC, airbag=True).final_redemption(perfs), AC.final_redemption(perfs))


@pytest.mark.parametrize("spread", [0.0, 0.005])
def test_airbag_formule_fermee(spread):
    """
    Coupon nul et jamais rappelé : le produit = zéro-coupon - (100 / (B × S0)) puts de strike B × S0.
    Les flux de l'émetteur sont actualisés à r + spread ; le put Black-Scholes l'est à r,
    d'où le facteur e^(-spread × T) pour rester dans la même convention.
    """
    mkt = replace(MKT, funding_spread=spread)
    T, B, S0 = 5, 0.6, mkt.spot
    produit = PhoenixAutocall(maturity=T, coupon=0.0, autocall_barrier=np.inf, airbag=True)
    prix_mc, se = produit.price_mc(mkt, n_paths=300_000, seed=42)
    put = bs_price(S0, B * S0, T, mkt.rate, mkt.div_yield, mkt.vol, "put")
    exact = 100 * np.exp(-(mkt.rate + spread) * T) - 100 / (B * S0) * put * np.exp(-spread * T)
    assert abs(prix_mc - exact) < 3 * se


def test_airbag_coupon_au_pair_plus_bas():
    """L'airbag protège mieux l'investisseur : il le paie par un coupon plus bas."""
    for type_coupon in ("phoenix", "athena"):
        sans = Autocall(maturity=5, coupon_type=type_coupon)
        avec = replace(sans, airbag=True)
        assert avec.fair_coupon(MKT, n_paths=50_000) < sans.fair_coupon(MKT, n_paths=50_000)


# --- Barrière de protection quotidienne ou européenne -------------------------------

QUOTIDIEN = replace(AC, protection_barrier_type="daily")


def pv_quotidien(produit, plus_bas, *trajectoire):
    """Comme pv(), avec le plus bas de la trajectoire (barrière quotidienne)."""
    return produit.cash_flows(np.array([trajectoire]), TAUX_ZERO, np.array([plus_bas]))["pv"][0]


def test_quotidienne_fin_a_80_barriere_activee():
    """Un jour sous 60 % puis fin à 80 % : perte (80), alors qu'en européen on récupère 100."""
    trajectoire = (0.9, 0.65, 0.68, 0.80)  # sous la barrière de coupon (70 %) aux dates 2 et 3
    assert pv_quotidien(QUOTIDIEN, 0.55, *trajectoire) == pytest.approx(2 + 80 + (2 + 2 + 2))
    assert pv(AC, *trajectoire) == pytest.approx(2 + 100 + (2 + 2 + 2))


def test_quotidienne_barriere_jamais_touchee():
    """Fin à 65 % mais aucune clôture sous 60 % : capital protégé."""
    assert pv_quotidien(QUOTIDIEN, 0.62, 0.9, 0.8, 0.75, 0.65) == pytest.approx(2 + 2 + 2 + 100)


def test_quotidienne_activee_mais_remontee_au_dessus_de_100():
    """Barrière touchée mais fin au-dessus de 100 % : remboursement de 100."""
    assert pv_quotidien(QUOTIDIEN, 0.50, 0.6, 0.6, 0.6, 1.0) == pytest.approx(100 + 4 * 2)


def test_quotidienne_sans_plus_bas_refusee():
    with pytest.raises(ValueError, match="plus bas"):
        pv(QUOTIDIEN, 0.9, 0.8, 0.7, 0.65)


def test_quotidienne_moins_favorable_trajectoire_par_trajectoire():
    """
    Sur les mêmes trajectoires, la barrière quotidienne ne rapporte jamais plus que
    l'européenne : prix quotidien <= prix européen.
    """
    quotidien = PhoenixAutocall(maturity=3, protection_barrier_type="daily")
    europeen = replace(quotidien, protection_barrier_type="european")
    perfs, plus_bas = quotidien.simulate(MKT, n_paths=20_000, seed=5)
    pv_q = quotidien.cash_flows(perfs, MKT, plus_bas)["pv"]
    pv_e = europeen.cash_flows(perfs, MKT)["pv"]
    assert np.all(pv_q <= pv_e + 1e-12)
    assert pv_q.mean() < pv_e.mean()


def test_quotidienne_prix_inferieur_a_l_europeenne():
    quotidien = PhoenixAutocall(maturity=5, protection_barrier_type="daily")
    europeen = replace(quotidien, protection_barrier_type="european")
    assert quotidien.price_mc(MKT, n_paths=50_000, seed=1)[0] < europeen.price_mc(MKT, n_paths=50_000, seed=1)[0]


def test_barriere_a_zero_quotidienne_egale_europeenne():
    """Protection à 0 : la barrière n'est jamais touchée, les deux produits sont identiques."""
    quotidien = PhoenixAutocall(maturity=3, protection_barrier=0.0, protection_barrier_type="daily")
    europeen = replace(quotidien, protection_barrier_type="european")
    perfs, plus_bas = quotidien.simulate(MKT, n_paths=20_000, seed=5)
    np.testing.assert_array_equal(quotidien.cash_flows(perfs, MKT, plus_bas)["pv"],
                                  europeen.cash_flows(perfs, MKT)["pv"])


def test_quotidienne_coupon_au_pair_plus_eleve():
    """Plus de risque pour l'investisseur : il est payé par un coupon plus élevé."""
    for type_coupon in ("phoenix", "athena"):
        europeen = Autocall(maturity=5, coupon_type=type_coupon)
        quotidien = replace(europeen, protection_barrier_type="daily")
        assert quotidien.fair_coupon(MKT, n_paths=50_000) > europeen.fair_coupon(MKT, n_paths=50_000)


def test_simulation_quotidienne_coherente():
    """
    Les perfs aux dates d'observation ont la bonne loi (moyenne e^((r-q)t)), le plus bas
    est sous toutes les perfs observées, et le résultat ne dépend pas de la taille des paquets.
    """
    produit = PhoenixAutocall(maturity=2, protection_barrier_type="daily")
    perfs, plus_bas = produit.simulate(MKT, n_paths=40_000, seed=3)
    attendu = np.exp((MKT.rate - MKT.div_yield) * produit.observation_dates())
    np.testing.assert_allclose(perfs.mean(axis=0), attendu, rtol=0.01)
    assert np.all(plus_bas <= perfs.min(axis=1)) and np.all(plus_bas <= 1.0)
    perfs2, plus_bas2 = produit.simulate(MKT, n_paths=40_000, seed=3, batch_size=40_000)
    np.testing.assert_array_equal(perfs.shape, perfs2.shape)
    np.testing.assert_allclose(plus_bas2.mean(), plus_bas.mean(), rtol=0.01)


def test_airbag_refuse_avec_barriere_quotidienne():
    with pytest.raises(ValueError, match="airbag.*européenne"):
        PhoenixAutocall(airbag=True, protection_barrier_type="daily")


def test_type_de_barriere_inconnu():
    with pytest.raises(ValueError, match="protection_barrier_type"):
        PhoenixAutocall(protection_barrier_type="weekly")


# --- Strike dans le futur (forward start) -------------------------------------------

def test_forward_start_ne_change_que_l_actualisation():
    """
    Dans le modèle GBM, les performances après le strike ne dépendent pas du niveau au
    strike : sur les mêmes tirages, le prix d'un strike dans 6 mois = prix d'un strike
    aujourd'hui × e^(-(r + spread) × 0,5).
    """
    aujourd_hui = PhoenixAutocall(maturity=5, coupon=0.07)
    futur = replace(aujourd_hui, strike_delay=0.5)
    df = np.exp(-(MKT.rate + MKT.funding_spread) * 0.5)
    assert futur.price_mc(MKT, n_paths=20_000, seed=4)[0] == pytest.approx(
        df * aujourd_hui.price_mc(MKT, n_paths=20_000, seed=4)[0], rel=1e-12)


def test_forward_start_meme_coupon_au_pair():
    """Le nominal est payé au strike : à taux constants, le coupon au pair ne change pas."""
    aujourd_hui = PhoenixAutocall(maturity=5)
    futur = replace(aujourd_hui, strike_delay=0.75)
    assert futur.fair_coupon(MKT, n_paths=20_000) == pytest.approx(aujourd_hui.fair_coupon(MKT, n_paths=20_000),
                                                                  rel=1e-10)


def test_forward_start_delta_nul():
    """Avant le strike, +1 % de spot déplace aussi le niveau initial : performances inchangées."""
    greeks = PhoenixAutocall(maturity=3, strike_delay=0.25).greeks(MKT, n_paths=20_000)
    assert greeks["delta"] == 0.0 and greeks["gamma"] == 0.0
    assert greeks["vega"] != 0.0


def test_strike_dans_le_passe_refuse():
    with pytest.raises(ValueError, match="passé"):
        PhoenixAutocall(strike_delay=-0.1)


# --- Best strike (lookback) ------------------------------------------------------------

def test_lookback_nul_meme_prix():
    """Lookback de durée nulle : exactement le produit sans best strike."""
    sans = PhoenixAutocall(maturity=3)
    nul = replace(sans, lookback_period=0.0, lookback_frequency="monthly")
    assert nul.price_mc(MKT, n_paths=20_000, seed=8) == sans.price_mc(MKT, n_paths=20_000, seed=8)


def test_lookback_a_calendrier_identique_le_coupon_baisse():
    """
    Effet du niveau de référence seul : même calendrier (ancrage à 5 mois du strike), best strike de
    plus en plus long -> niveau initial plus bas, produit plus favorable, coupon au pair plus bas.
    """
    base = PhoenixAutocall(maturity=5, observation_frequency=2, calendar_start=5 / 12)
    coupons = [replace(base, lookback_period=mois / 12, lookback_frequency="monthly").fair_coupon(MKT, n_paths=50_000)
               for mois in (0, 1, 3, 5)]
    assert coupons == sorted(coupons, reverse=True)


def test_lookback_calendrier_decale_le_coupon_peut_monter():
    """
    Étape 9d : le calendrier part de la fin du best strike. Pendant le best strike, l'investisseur a payé
    sans toucher de coupon (et les coupons sont actualisés plus loin) : avec 5 mois de best strike, cet
    effet l'emporte sur le niveau de référence plus bas, le coupon au pair MONTE (environ 7,1 % -> 7,6 %).
    """
    base = PhoenixAutocall(maturity=5, observation_frequency=2)
    sans = base.fair_coupon(MKT, n_paths=50_000)
    best_5_mois = replace(base, lookback_period=5 / 12, lookback_frequency="monthly").fair_coupon(MKT, n_paths=50_000)
    assert best_5_mois > sans + 0.003


# --- Ancrage du calendrier (étape 9d) ---------------------------------------------------

def test_ancrage_par_defaut_fin_du_best_strike():
    assert PhoenixAutocall().anchor_offset() == 0.0
    assert PhoenixAutocall(lookback_period=3 / 12, lookback_frequency="monthly").anchor_offset() == 3 / 12
    assert PhoenixAutocall(lookback_period=1 / 12, lookback_frequency="monthly",
                           calendar_start=0.2).anchor_offset() == 0.2


def test_ancrage_avant_la_fin_du_best_strike_refuse():
    with pytest.raises(ValueError, match="avant la fin du best strike"):
        PhoenixAutocall(lookback_period=3 / 12, lookback_frequency="monthly", calendar_start=0.1)


def test_best_strike_plus_long_qu_une_periode_accepte():
    """L'ancienne contrainte (best strike fini avant la 1re observation) n'existe plus."""
    produit = PhoenixAutocall(maturity=2, observation_frequency=4, lookback_period=6 / 12,
                              lookback_frequency="monthly")
    assert np.isfinite(produit.fair_coupon(MKT, n_paths=5_000))


def test_ancrage_decale_l_actualisation():
    """Ancrage à 0,5 an : un rappel à la 1re date (0,25 an après l'ancrage) est payé 0,75 an après le strike."""
    produit = PhoenixAutocall(maturity=1, coupon=0.08, observation_frequency=4, calendar_start=0.5)
    flux = produit.cash_flows(np.array([[1.05, 0.0, 0.0, 0.0]]), MKT)["pv"][0]
    taux = MKT.rate + MKT.funding_spread
    assert flux == pytest.approx(102.0 * np.exp(-taux * 0.75))


def test_ancrage_decale_la_simulation():
    """Avec un ancrage, la 1re observation est simulée à ancrage + 1 période : dispersion plus grande."""
    sans = PhoenixAutocall(maturity=1, observation_frequency=4)
    decale = replace(sans, calendar_start=0.75)
    vol_sans = np.log(sans.simulate_perfs(MKT, n_paths=50_000, seed=3)[:, 0]).std()
    vol_decale = np.log(decale.simulate_perfs(MKT, n_paths=50_000, seed=3)[:, 0]).std()
    assert vol_sans == pytest.approx(MKT.vol * np.sqrt(0.25), rel=0.02)
    assert vol_decale == pytest.approx(MKT.vol * np.sqrt(1.0), rel=0.02)


def test_ancrage_barriere_quotidienne_observee_des_le_strike():
    """Barrière quotidienne : les jours entre le strike et l'ancrage comptent aussi (plus bas plus bas)."""
    produit = PhoenixAutocall(maturity=1, observation_frequency=4, protection_barrier_type="daily")
    _, plus_bas_sans = produit.simulate(MKT, n_paths=20_000, seed=4)
    perfs, plus_bas_decale = replace(produit, calendar_start=0.5).simulate(MKT, n_paths=20_000, seed=4)
    assert plus_bas_decale.mean() < plus_bas_sans.mean()
    assert np.log(perfs[:, 0]).std() == pytest.approx(MKT.vol * np.sqrt(0.75), rel=0.03)


def test_duree_de_vie_comptee_depuis_le_strike():
    """Durée de vie = délai strike -> ancrage + temps jusqu'au rappel ou à la maturité."""
    decale = PhoenixAutocall(maturity=2, observation_frequency=4, calendar_start=0.5)
    perfs, _ = decale.simulate(MKT, n_paths=20_000, seed=42)
    fin = decale.cash_flows(perfs, MKT)["fin"]  # depuis l'ancrage
    vie = decale.risk_stats(MKT, n_paths=20_000)["duree_de_vie_moyenne"]
    assert vie == pytest.approx(0.5 + fin.mean())
    assert 0.75 <= vie <= 2.5


def test_reference_inferieure_au_cours_de_depart():
    """Le niveau de référence (plus bas du lookback) est toujours <= le cours au début de la période."""
    produit = PhoenixAutocall(maturity=2, observation_frequency=2, lookback_period=0.25)
    obs, lookback, _ = produit._simulate_levels(MKT, 20_000, seed=6)
    perfs, _ = produit._to_perfs((obs, lookback, None))
    reference = obs / perfs  # niveau de référence de chaque trajectoire (en multiple du cours au strike)
    assert np.all(reference <= 1.0 + 1e-12)
    np.testing.assert_allclose(reference[:, 0], np.minimum(1.0, lookback.min(axis=1)))


def test_lookback_a_la_main():
    """Strike à 100, plus bas du lookback à 80 : une fin à 96 (= 120 % de 80) rappelle le produit."""
    produit = PhoenixAutocall(maturity=1, coupon=0.08, observation_frequency=4,
                              lookback_period=2 / 12, lookback_frequency="monthly")
    obs = np.array([[0.96, 0.0, 0.0, 0.0]])
    lookback = np.array([[0.90, 0.80]])
    perfs, _ = produit._to_perfs((obs, lookback, None))
    assert perfs[0, 0] == pytest.approx(1.2)
    assert produit.cash_flows(perfs, TAUX_ZERO)["pv"][0] == pytest.approx(102.0)


def test_lookback_grille_de_dates():
    produit = PhoenixAutocall(maturity=1, observation_frequency=4, lookback_period=2 / 12,
                              lookback_frequency="monthly")
    np.testing.assert_allclose(produit.lookback_times(), [1 / 12, 2 / 12])
    assert len(replace(produit, lookback_period=21 / 252, lookback_frequency="daily").lookback_times()) == 21


def test_lookback_parametres_refuses():
    with pytest.raises(ValueError, match="nombre entier"):
        PhoenixAutocall(lookback_period=0.1, lookback_frequency="monthly")
    with pytest.raises(ValueError, match="best strike.*européenne"):
        PhoenixAutocall(lookback_period=1 / 12, lookback_frequency="monthly", protection_barrier_type="daily")
    with pytest.raises(ValueError, match="lookback_frequency"):
        PhoenixAutocall(lookback_frequency="weekly")


def test_lookback_delta_quasi_nul():
    """
    Avec un best strike, le niveau initial suit le marché pendant le lookback : le delta
    d'aujourd'hui est bien plus petit que celui du produit classique.
    """
    classique = PhoenixAutocall(maturity=5, observation_frequency=2)
    best = replace(classique, lookback_period=3 / 12, lookback_frequency="monthly")
    assert abs(best.greeks(MKT, n_paths=50_000)["delta"]) < abs(classique.greeks(MKT, n_paths=50_000)["delta"])



# --- Étape 9e : best strike sur dates choisies -------------------------------------------

def test_dates_choisies_regulieres_meme_prix_que_mensuel():
    mensuel = PhoenixAutocall(maturity=3, observation_frequency=4, lookback_period=3 / 12,
                              lookback_frequency="monthly")
    choisies = replace(mensuel, lookback_frequency="custom", lookback_dates=(1 / 12, 2 / 12, 3 / 12))
    assert choisies.lookback_period == pytest.approx(3 / 12)
    assert choisies.price_mc(MKT, n_paths=20_000, seed=9) == pytest.approx(mensuel.price_mc(MKT, n_paths=20_000, seed=9))
    assert choisies.fair_coupon(MKT, n_paths=20_000) == pytest.approx(mensuel.fair_coupon(MKT, n_paths=20_000))


def test_dates_choisies_regulieres_meme_prix_que_quotidien():
    quotidien = PhoenixAutocall(maturity=2, observation_frequency=4, lookback_period=21 / 252,
                                lookback_frequency="daily")
    choisies = replace(quotidien, lookback_frequency="custom",
                       lookback_dates=tuple(k / 252 for k in range(1, 22)))
    assert choisies.fair_coupon(MKT, n_paths=20_000) == pytest.approx(quotidien.fair_coupon(MKT, n_paths=20_000))


def test_dates_choisies_irregulieres():
    """
    Trois dates espacées, à calendrier identique : niveau initial plus bas, coupon au pair plus bas
    (environ 8,2 % -> 7,4 %). Pas de comparaison avec le quotidien : l'écart (quelques centièmes)
    est plus petit que le bruit Monte Carlo entre deux grilles de simulation différentes.
    """
    base = PhoenixAutocall(maturity=3, observation_frequency=4, calendar_start=3 / 12)
    sans = base.fair_coupon(MKT, n_paths=40_000)
    quelques = replace(base, lookback_frequency="custom", lookback_dates=(0.02, 0.15, 0.25)).fair_coupon(MKT, n_paths=40_000)
    assert quelques < sans - 0.005


def test_dates_choisies_refusees():
    with pytest.raises(ValueError, match="au moins une date"):
        PhoenixAutocall(lookback_frequency="custom", lookback_dates=())
    with pytest.raises(ValueError, match="dans l'ordre"):
        PhoenixAutocall(lookback_frequency="custom", lookback_dates=(0.1, 0.05))
    with pytest.raises(ValueError, match="après le strike"):
        PhoenixAutocall(lookback_frequency="custom", lookback_dates=(0.0, 0.1))
    with pytest.raises(ValueError, match="custom"):
        PhoenixAutocall(lookback_frequency="monthly", lookback_dates=(0.1,))
