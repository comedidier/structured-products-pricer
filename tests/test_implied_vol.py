"""Tests de la vol implicite (étape 14) : sans Internet, sur des prix et des chaînes fictives."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pricer.black_scholes import bs_greeks, bs_price
from pricer.implied_vol import build_smile, implied_vol, options_retenues
from pricer.market_data import choose_expiries

S, R, Q = 100.0, 0.03, 0.01
AUJOURD_HUI = date(2026, 12, 10)


# --- 14a : inversion de Black-Scholes ---------------------------------------------------

@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", [60, 90, 100, 115, 150])
@pytest.mark.parametrize("T", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("vol", [0.08, 0.25, 0.6])
def test_aller_retour(option_type, K, T, vol):
    prix = bs_price(S, K, T, R, Q, vol, option_type)
    if bs_greeks(S, K, T, R, Q, vol, option_type)["vega"] < 1e-3:
        # Option très loin de la monnaie (prix nul) ou très dans la monnaie (prix = valeur intrinsèque) :
        # le prix ne dépend presque plus de la vol, elle n'est pas identifiable. C'est pour ça qu'on ne
        # garde que les options hors de la monnaie, pas trop loin du spot.
        pytest.skip("vega négligeable")
    assert implied_vol(prix, S, K, T, R, Q, option_type) == pytest.approx(vol, abs=1e-6)


@pytest.mark.parametrize("prix, K, option_type", [
    (0.5, 80, "call"),     # sous la valeur intrinsèque actualisée (≈ 20)
    (100.0, 100, "call"),  # au-dessus du spot : un call ne vaut jamais plus que l'action
    (0.0, 100, "put"),     # prix nul
    (-1.0, 100, "put"),    # prix négatif
    (99.0, 100, "put"),    # au-dessus de K e^(-rT)
    (float("nan"), 100, "call"),
])
def test_hors_bornes_pas_de_vol(prix, K, option_type):
    assert implied_vol(prix, S, K, 1.0, R, Q, option_type) is None


def test_maturite_nulle_pas_de_vol():
    assert implied_vol(5.0, S, 100, 0.0, R, Q, "call") is None


# --- 14a : filtrage d'une fausse chaîne d'options ----------------------------------------

def chaine_fictive(vol_de_k, echeances=(60, 180, 365), bruit=None):
    """Chaîne au format Yahoo, prix Black-Scholes avec une vol qui dépend du strike (skew)."""
    chaine = {}
    for jours in echeances:
        T = jours / 365
        strikes = np.arange(40.0, 165.0, 5.0)
        tables = []
        for option_type in ("call", "put"):
            prix = np.array([bs_price(S, k, T, R, Q, vol_de_k(k / S), option_type) for k in strikes])
            tables.append(pd.DataFrame({"strike": strikes, "bid": prix * 0.99, "ask": prix * 1.01,
                                        "volume": 10.0, "openInterest": 100.0, "lastPrice": prix}))
        chaine[(AUJOURD_HUI + timedelta(days=jours)).isoformat()] = tuple(tables)
    return chaine


def skew(m):
    """Vol plus haute pour les strikes bas, comme sur les actions."""
    return 0.25 - 0.20 * (m - 1)


def test_smile_retrouve_les_vols_et_le_skew():
    smile = build_smile(chaine_fictive(skew), S, R, Q, AUJOURD_HUI)
    assert len(smile) > 0
    attendu = skew(smile["moneyness"].to_numpy())
    assert np.allclose(smile["vol"], attendu, atol=1e-6)  # milieu = prix Black-Scholes : vol exacte
    assert set(smile.columns) >= {"echeance", "T", "strike", "moneyness", "vol"}
    assert smile["moneyness"].between(0.5, 1.5).all()  # 40 et 45, 155 et 160 sont exclus


def test_puts_sous_le_forward_calls_au_dessus():
    smile = build_smile(chaine_fictive(skew), S, R, Q, AUJOURD_HUI)
    assert (smile.loc[smile["type"] == "put", "strike"] < smile.loc[smile["type"] == "put", "forward"]).all()
    assert (smile.loc[smile["type"] == "call", "strike"] >= smile.loc[smile["type"] == "call", "forward"]).all()
    # Un seul point par strike et par échéance
    assert not smile.duplicated(["echeance", "strike"]).any()


def test_filtres_des_options():
    options = pd.DataFrame({
        "strike": [80, 85, 90, 95, 99, 30],
        "bid": [0.0, 1.0, 2.0, 2.0, 3.0, 0.5],
        "ask": [1.0, 0.9, 2.1, 3.0, 3.1, 0.6],
        "volume": [5, 5, 0, 5, np.nan, 5],
        "openInterest": [5, 5, 0, 5, 7, 5],
    })
    gardees = options_retenues(options, S, 0.5, forward=101.0, option_type="put")
    # 80 : pas de bid ; 85 : ask ≤ bid ; 90 : ni volume ni open interest ; 95 : écart 40 % du milieu ;
    # 30 : strike sous 50 % du spot. Reste 99 (volume absent mais open interest > 0).
    assert gardees["strike"].tolist() == [99]
    assert gardees["prix"].iloc[0] == pytest.approx(3.05)


def test_echeance_trop_proche_exclue():
    smile = build_smile(chaine_fictive(skew, echeances=(5, 60)), S, R, Q, AUJOURD_HUI)
    assert smile["T"].min() == pytest.approx(60 / 365)


def test_taux_fonction_de_la_maturite():
    """Avec une courbe, chaque échéance est inversée avec le taux à sa maturité."""
    courbe = lambda T: 0.02 + 0.01 * T  # noqa: E731
    chaine = {}
    for jours in (90, 400):
        T = jours / 365
        prix = bs_price(S, 120.0, T, courbe(T), Q, 0.3, "call")
        call = pd.DataFrame({"strike": [120.0], "bid": [prix * 0.99], "ask": [prix * 1.01],
                             "volume": [1], "openInterest": [1]})
        chaine[(AUJOURD_HUI + timedelta(days=jours)).isoformat()] = (call, call.iloc[0:0])
    smile = build_smile(chaine, S, courbe, Q, AUJOURD_HUI)
    assert np.allclose(smile["vol"], 0.3, atol=1e-6)


def test_chaine_vide():
    assert build_smile({}, S, R, Q, AUJOURD_HUI).empty


def test_choix_des_echeances():
    toutes = [(AUJOURD_HUI + timedelta(days=j)).isoformat() for j in (3, 10, 31, 45, 60, 90, 120, 180, 270, 365,
                                                                      400, 540, 700, 800)]
    choisies = choose_expiries(toutes, AUJOURD_HUI, max_count=8)
    assert len(choisies) == 8
    assert choisies[0] == toutes[2] and choisies[-1] == toutes[12]  # de 1 mois à 2 ans, bornes incluses
    assert choisies == sorted(choisies)
    assert choose_expiries(toutes[:3], AUJOURD_HUI) == [toutes[2]]
    assert choose_expiries([], AUJOURD_HUI) == []
