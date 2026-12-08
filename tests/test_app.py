"""
Tests de l'application Streamlit.

AppTest exécute app.py sans navigateur, comme si un utilisateur l'ouvrait,
et permet de lire ce qui est affiché ou de bouger les curseurs.
"""

import pytest
from streamlit.testing.v1 import AppTest

from pricer import Market, CapitalProtectedNote, BarrierReverseConvertible


@pytest.fixture
def app():
    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    return at


def metrique(at, libelle):
    """Valeur affichée d'une métrique, retrouvée par son libellé."""
    return next(m.value for m in at.metric if m.label == libelle)


def en_nombre(texte):
    """'84,12 %' -> 0.8412"""
    return float(texte.replace(" %", "").replace(",", ".")) / 100


def test_app_se_lance_sans_erreur(app):
    assert not app.exception
    assert len(app.tabs) == 3


def test_valeurs_par_defaut_coherentes_avec_le_pricer(app):
    # Paramètres par défaut de la barre latérale
    market = Market(spot=100, rate=0.03, div_yield=0.02, vol=0.20, funding_spread=0.005)

    participation = CapitalProtectedNote(maturity=5).fair_participation(market, margin=0.01)
    assert en_nombre(metrique(app, "Participation")) == pytest.approx(participation, abs=1e-4)

    coupon = BarrierReverseConvertible(maturity=1.0).fair_coupon(market, margin=0.01)
    coupons_affiches = [m.value for m in app.metric if m.label == "Coupon au pair"]
    assert en_nombre(coupons_affiches[0]) == pytest.approx(coupon, abs=1e-4)


def test_plus_de_vol_donne_un_coupon_plus_eleve(app):
    """L'investisseur d'une reverse convertible est vendeur de vol."""
    avant = en_nombre([m.value for m in app.metric if m.label == "Coupon au pair"][0])
    app.sidebar.slider[2].set_value(35.0).run()  # curseur de volatilité
    assert not app.exception
    apres = en_nombre([m.value for m in app.metric if m.label == "Coupon au pair"][0])
    assert apres > avant


def test_cap_augmente_la_participation(app):
    sans_cap = en_nombre(metrique(app, "Participation"))
    app.checkbox(key="cpn_avec_cap").check().run()
    assert not app.exception
    assert en_nombre(metrique(app, "Participation")) > sans_cap
