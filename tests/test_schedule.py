"""Tests du calendrier de l'autocall sous forme de tableau (étape 9b)."""

from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from pricer.products.autocall import Autocall, step_down_barriers
from pricer.schedule import calendrier_autocall, en_csv, en_excel, jour_ouvre_suivant

STRIKE = date(2026, 12, 9)  # un mercredi


def phoenix(**kwargs):
    parametres = dict(maturity=2, observation_frequency=4, coupon=0.08, coupon_barrier=0.70,
                      protection_barrier=0.60, no_call_periods=2)
    return Autocall(**(parametres | kwargs))


def test_nombre_de_lignes_et_ordre_des_dates():
    tableau = calendrier_autocall(phoenix(), STRIKE)
    assert len(tableau) == 1 + 8  # strike + 8 observations trimestrielles sur 2 ans
    assert tableau["Date"].is_monotonic_increasing
    assert tableau["Événement"].iloc[0] == "Strike"
    assert tableau["Événement"].iloc[-1] == "Maturité"
    assert tableau["Date"].iloc[-1] == date(2028, 12, 11)  # 9/12/2028 est un samedi -> lundi 11


def test_barriere_de_rappel_vide_pendant_le_non_rappel():
    observations = calendrier_autocall(phoenix(no_call_periods=3), STRIKE).iloc[1:]
    rappel = observations["Barrière de rappel (%)"]
    assert rappel.iloc[:3].isna().all()
    assert (observations["Événement"].iloc[:3] == "Observation coupon").all()
    assert (rappel.iloc[3:-1] == 100).all()
    assert np.isnan(rappel.iloc[-1])  # plus de rappel à maturité, seulement la protection


def test_niveaux_du_step_down():
    dates = np.arange(1, 9) / 4
    ac = phoenix(no_call_periods=0, autocall_barrier=step_down_barriers(dates, 1.0, 0.02))
    rappel = calendrier_autocall(ac, STRIKE)["Barrière de rappel (%)"].iloc[1:-1]
    attendu = 100 * np.asarray(step_down_barriers(dates, 1.0, 0.02))[:-1]
    np.testing.assert_allclose(rappel.to_numpy(), attendu)  # 100, 100, 100, 100, 98, 98, 98
    assert rappel.iloc[0] > rappel.iloc[-1]  # la barrière baisse


def test_protection_seulement_a_maturite_avec_son_type():
    for type_barriere, libelle in [("european", "européenne (à maturité)"), ("daily", "quotidienne")]:
        tableau = calendrier_autocall(phoenix(protection_barrier_type=type_barriere), STRIKE)
        assert tableau["Barrière de protection (%)"].iloc[:-1].isna().all()
        assert tableau["Barrière de protection (%)"].iloc[-1] == pytest.approx(60)
        assert tableau["Type de protection"].iloc[-1] == libelle


def test_coupons_phoenix():
    tableau = calendrier_autocall(phoenix(), STRIKE).iloc[1:]
    assert (tableau["Barrière de coupon (%)"] == 70).all()
    assert tableau["Coupon versé (%)"].to_numpy() == pytest.approx(2.0)  # 8 % / 4


def test_coupons_athena():
    """Athena : coupon versé en cas de rappel = i × coupon de la période ; barrière de coupon à maturité."""
    ac = Autocall(maturity=1, observation_frequency=4, coupon=0.10, coupon_type="athena",
                  final_coupon_barrier=0.80, no_call_periods=1)
    observations = calendrier_autocall(ac, STRIKE).iloc[1:]
    assert observations["Événement"].tolist() == [
        "Observation (non-rappel)", "Observation coupon + rappel", "Observation coupon + rappel", "Maturité"]
    assert np.isnan(observations["Coupon versé (%)"].iloc[0])  # pas de rappel, donc rien de versé
    assert observations["Coupon versé (%)"].iloc[1:].tolist() == pytest.approx([5.0, 7.5, 10.0])
    assert observations["Barrière de coupon (%)"].iloc[:-1].isna().all()
    assert observations["Barrière de coupon (%)"].iloc[-1] == pytest.approx(80)


def test_best_strike_quotidien():
    """1 mois de best strike quotidien = 21 fixings, les jours ouvrés après le strike, avant la 1re observation."""
    tableau = calendrier_autocall(phoenix(lookback_period=1 / 12, lookback_frequency="daily"), STRIKE)
    fixings = tableau[tableau["Événement"] == "Fixing best strike"]["Date"]
    assert len(fixings) == 21
    assert fixings.iloc[0] == date(2026, 12, 10)
    assert all(d.weekday() < 5 for d in fixings)
    assert len(tableau) == 1 + 21 + 8
    assert tableau["Date"].is_monotonic_increasing


def test_best_strike_mensuel():
    tableau = calendrier_autocall(phoenix(lookback_period=2 / 12, lookback_frequency="monthly",
                                          observation_frequency=2, no_call_periods=0), STRIKE)
    fixings = tableau[tableau["Événement"] == "Fixing best strike"]["Date"].tolist()
    assert fixings == [date(2027, 1, 11), date(2027, 2, 9)]  # 9/1/2027 est un samedi -> lundi 11


def test_jour_ouvre_suivant():
    assert jour_ouvre_suivant(date(2026, 12, 12)) == date(2026, 12, 14)  # samedi -> lundi
    assert jour_ouvre_suivant(date(2026, 12, 13)) == date(2026, 12, 14)  # dimanche -> lundi
    assert jour_ouvre_suivant(STRIKE) == STRIKE


def test_strike_un_samedi():
    tableau = calendrier_autocall(phoenix(lookback_period=1 / 12), date(2026, 12, 12))
    assert tableau["Date"].iloc[0] == date(2026, 12, 14)
    assert tableau["Date"].iloc[1] == date(2026, 12, 15)  # 1er fixing le lendemain du strike décalé
    assert tableau["Date"].is_unique


def test_export_csv():
    texte = en_csv(calendrier_autocall(phoenix(), STRIKE)).decode("utf-8-sig")
    lignes = texte.splitlines()
    assert lignes[0].startswith("Date;Événement;Barrière de rappel (%)")
    assert lignes[1].startswith("09/12/2026;Strike")
    assert "100,00" in texte  # virgule décimale, pour Excel en français


def test_export_excel():
    tableau = calendrier_autocall(phoenix(), STRIKE)
    relu = pd.read_excel(BytesIO(en_excel(tableau)))
    assert relu.columns.tolist() == tableau.columns.tolist()
    assert len(relu) == len(tableau)
    assert relu["Date"].iloc[0] == pd.Timestamp(STRIKE)  # une vraie date, pas du texte
