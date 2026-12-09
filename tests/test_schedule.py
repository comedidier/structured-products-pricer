"""Tests du calendrier de l'autocall sous forme de tableau (étape 9b)."""

from dataclasses import replace
from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from pricer.calendars import CalendrierBourse
from pricer.products.autocall import Autocall, step_down_barriers
from pricer.schedule import (calendrier_autocall, date_ancrage, delai_ancrage, en_annees, en_csv, en_excel,
                             jour_ouvre_suivant)

STRIKE = date(2026, 12, 9)  # un mercredi
# « Aujourd'hui » fixé dans les tests (sinon le tableau changerait chaque jour). Un mois avant le
# strike : le strike est après J+14, l'ancrage du calendrier est donc le strike lui-même.
AVANT = date(2026, 11, 9)


def phoenix(**kwargs):
    parametres = dict(maturity=2, observation_frequency=4, coupon=0.08, coupon_barrier=0.70,
                      protection_barrier=0.60, no_call_periods=2)
    return Autocall(**(parametres | kwargs))


def test_nombre_de_lignes_et_ordre_des_dates():
    tableau = calendrier_autocall(phoenix(), STRIKE, AVANT)
    assert len(tableau) == 1 + 8  # strike + 8 observations trimestrielles sur 2 ans
    assert tableau["Date"].is_monotonic_increasing
    assert tableau["Événement"].iloc[0] == "Strike"
    assert tableau["Événement"].iloc[-1] == "Maturité"
    assert tableau["Date"].iloc[-1] == date(2028, 12, 11)  # 9/12/2028 est un samedi -> lundi 11


def test_barriere_de_rappel_vide_pendant_le_non_rappel():
    observations = calendrier_autocall(phoenix(no_call_periods=3), STRIKE, AVANT).iloc[1:]
    rappel = observations["Barrière de rappel (%)"]
    assert rappel.iloc[:3].isna().all()
    assert (observations["Événement"].iloc[:3] == "Observation coupon").all()
    assert (rappel.iloc[3:-1] == 100).all()
    assert np.isnan(rappel.iloc[-1])  # plus de rappel à maturité, seulement la protection


def test_niveaux_du_step_down():
    dates = np.arange(1, 9) / 4
    ac = phoenix(no_call_periods=0, autocall_barrier=step_down_barriers(dates, 1.0, 0.02))
    rappel = calendrier_autocall(ac, STRIKE, AVANT)["Barrière de rappel (%)"].iloc[1:-1]
    attendu = 100 * np.asarray(step_down_barriers(dates, 1.0, 0.02))[:-1]
    np.testing.assert_allclose(rappel.to_numpy(), attendu)  # 100, 100, 100, 100, 98, 98, 98
    assert rappel.iloc[0] > rappel.iloc[-1]  # la barrière baisse


def test_protection_seulement_a_maturite_avec_son_type():
    for type_barriere, libelle in [("european", "européenne (à maturité)"), ("daily", "quotidienne")]:
        tableau = calendrier_autocall(phoenix(protection_barrier_type=type_barriere), STRIKE, AVANT)
        assert tableau["Barrière de protection (%)"].iloc[:-1].isna().all()
        assert tableau["Barrière de protection (%)"].iloc[-1] == pytest.approx(60)
        assert tableau["Type de protection"].iloc[-1] == libelle


def test_coupons_phoenix():
    tableau = calendrier_autocall(phoenix(), STRIKE, AVANT).iloc[1:]
    assert (tableau["Barrière de coupon (%)"] == 70).all()
    assert tableau["Coupon versé (%)"].to_numpy() == pytest.approx(2.0)  # 8 % / 4


def test_coupons_athena():
    """Athena : coupon versé en cas de rappel = i × coupon de la période ; barrière de coupon à maturité."""
    ac = Autocall(maturity=1, observation_frequency=4, coupon=0.10, coupon_type="athena",
                  final_coupon_barrier=0.80, no_call_periods=1)
    observations = calendrier_autocall(ac, STRIKE, AVANT).iloc[1:]
    assert observations["Événement"].tolist() == [
        "Observation (non-rappel)", "Observation coupon + rappel", "Observation coupon + rappel", "Maturité"]
    assert np.isnan(observations["Coupon versé (%)"].iloc[0])  # pas de rappel, donc rien de versé
    assert observations["Coupon versé (%)"].iloc[1:].tolist() == pytest.approx([5.0, 7.5, 10.0])
    assert observations["Barrière de coupon (%)"].iloc[:-1].isna().all()
    assert observations["Barrière de coupon (%)"].iloc[-1] == pytest.approx(80)


def test_best_strike_quotidien():
    """1 mois de best strike quotidien = 21 fixings, les jours ouvrés après le strike, avant la 1re observation."""
    tableau = calendrier_autocall(phoenix(lookback_period=1 / 12, lookback_frequency="daily"), STRIKE, AVANT)
    fixings = tableau[tableau["Événement"] == "Fixing best strike"]["Date"]
    assert len(fixings) == 21
    assert fixings.iloc[0] == date(2026, 12, 10)
    assert all(d.weekday() < 5 for d in fixings)
    assert len(tableau) == 1 + 21 + 8
    assert tableau["Date"].is_monotonic_increasing


def test_best_strike_mensuel():
    tableau = calendrier_autocall(phoenix(lookback_period=2 / 12, lookback_frequency="monthly",
                                          observation_frequency=2, no_call_periods=0), STRIKE, AVANT)
    fixings = tableau[tableau["Événement"] == "Fixing best strike"]["Date"].tolist()
    assert fixings == [date(2027, 1, 11), date(2027, 2, 9)]  # 9/1/2027 est un samedi -> lundi 11


def test_jour_ouvre_suivant():
    assert jour_ouvre_suivant(date(2026, 12, 12)) == date(2026, 12, 14)  # samedi -> lundi
    assert jour_ouvre_suivant(date(2026, 12, 13)) == date(2026, 12, 14)  # dimanche -> lundi
    assert jour_ouvre_suivant(STRIKE) == STRIKE


def test_strike_un_samedi():
    tableau = calendrier_autocall(phoenix(lookback_period=1 / 12), date(2026, 12, 12), AVANT)
    assert tableau["Date"].iloc[0] == date(2026, 12, 14)
    assert tableau["Date"].iloc[1] == date(2026, 12, 15)  # 1er fixing le lendemain du strike décalé
    assert tableau["Date"].is_unique


def test_export_csv():
    texte = en_csv(calendrier_autocall(phoenix(), STRIKE, AVANT)).decode("utf-8-sig")
    lignes = texte.splitlines()
    assert lignes[0].startswith("Date;Événement;Barrière de rappel (%)")
    assert lignes[1].startswith("09/12/2026;Strike")
    assert "100,00" in texte  # virgule décimale, pour Excel en français


def test_export_excel():
    tableau = calendrier_autocall(phoenix(), STRIKE, AVANT)
    relu = pd.read_excel(BytesIO(en_excel(tableau)))
    assert relu.columns.tolist() == tableau.columns.tolist()
    assert len(relu) == len(tableau)
    assert relu["Date"].iloc[0] == pd.Timestamp(STRIKE)  # une vraie date, pas du texte



# --- Étape 9d : calendrier calé sur le best strike ----------------------------------------
# Ancrage = max(dernière date de strike, aujourd'hui + 14 jours)

def test_ancrage_a_j_plus_14_si_le_strike_est_plus_proche():
    aujourd_hui = date(2026, 12, 9)
    ac = phoenix(maturity=1)
    assert date_ancrage(ac, aujourd_hui, aujourd_hui) == date(2026, 12, 23)  # strike aujourd'hui
    assert date_ancrage(ac, date(2026, 12, 16), aujourd_hui) == date(2026, 12, 23)  # strike dans 7 jours
    tableau = calendrier_autocall(ac, aujourd_hui, aujourd_hui)
    assert tableau["Date"].iloc[0] == aujourd_hui  # le strike reste aujourd'hui
    assert tableau["Date"].iloc[1] == date(2027, 3, 23)  # 1re observation : ancrage + 3 mois
    assert delai_ancrage(ac, aujourd_hui, aujourd_hui) == pytest.approx(14 / 365)


def test_ancrage_sur_le_dernier_fixing_du_best_strike():
    aujourd_hui = date(2026, 12, 9)
    ac = phoenix(lookback_period=2 / 12, lookback_frequency="monthly")
    # Fixings le 11/01/2027 (le 9 est un samedi) et le 09/02/2027 : ancrage le 09/02/2027
    assert date_ancrage(ac, aujourd_hui, aujourd_hui) == date(2027, 2, 9)
    observations = calendrier_autocall(ac, aujourd_hui, aujourd_hui)
    observations = observations[observations["Événement"].str.startswith(("Observation", "Maturité"))]
    assert observations["Date"].iloc[0] == date(2027, 5, 10)  # 09/05/2027 est un dimanche -> lundi 10
    assert delai_ancrage(ac, aujourd_hui, aujourd_hui) == pytest.approx(62 / 365)


def test_ancrage_sur_le_strike_s_il_est_apres_j_plus_14():
    assert date_ancrage(phoenix(), STRIKE, AVANT) == STRIKE
    assert delai_ancrage(phoenix(), STRIKE, AVANT) == 0.0


def test_dates_d_observation_et_maturite_depuis_l_ancrage():
    """Strike aujourd'hui, best strike quotidien d'un mois : observations = dernier fixing + 3, 6... mois."""
    aujourd_hui = date(2026, 12, 9)
    ac = phoenix(maturity=1, lookback_period=1 / 12, lookback_frequency="daily")
    tableau = calendrier_autocall(ac, aujourd_hui, aujourd_hui)
    dernier_fixing = tableau[tableau["Événement"] == "Fixing best strike"]["Date"].iloc[-1]
    assert dernier_fixing == date(2027, 1, 7)  # 21e jour ouvré après le 09/12/2026 (week-ends sautés)
    assert date_ancrage(ac, aujourd_hui, aujourd_hui) == dernier_fixing
    observations = tableau["Date"].iloc[-4:].tolist()
    assert observations == [date(2027, 4, 7), date(2027, 7, 7), date(2027, 10, 7), date(2028, 1, 7)]
    assert tableau["Événement"].iloc[-1] == "Maturité"  # maturité = ancrage + 1 an


def test_delai_jamais_avant_la_fin_du_best_strike_du_modele():
    """Les jours calendaires du best strike peuvent être un peu moins que lookback_period × 365."""
    aujourd_hui = date(2026, 12, 9)
    ac = phoenix(lookback_period=1 / 12, lookback_frequency="daily")
    assert delai_ancrage(ac, aujourd_hui, aujourd_hui) >= ac.lookback_period
    Autocall(**{**ac.__dict__, "calendar_start": delai_ancrage(ac, aujourd_hui, aujourd_hui)})  # accepté



# --- Étape 9e : jours fériés de la place de cotation et dates choisies -----------------------
PARIS = CalendrierBourse("XPAR", "Euronext Paris", debut=date(2026, 11, 1))


def test_noel_jamais_propose_en_fixing_quotidien_a_paris():
    ac = phoenix(lookback_period=1 / 12, lookback_frequency="daily")
    fixings = calendrier_autocall(ac, STRIKE, AVANT, PARIS)
    fixings = fixings[fixings["Événement"] == "Fixing best strike"]["Date"].tolist()
    assert len(fixings) == 21
    assert date(2026, 12, 25) not in fixings
    assert date(2026, 12, 24) in fixings and date(2026, 12, 28) in fixings


def test_observation_un_samedi_decalee_au_lundi():
    ac = phoenix(maturity=1, no_call_periods=0)
    tableau = calendrier_autocall(ac, date(2027, 2, 11), AVANT, PARIS)  # + 7 mois = samedi 11/09/2027
    observations = calendrier_autocall(replace(ac, observation_frequency=12), date(2027, 2, 11), AVANT, PARIS)
    assert date(2027, 9, 13) in observations["Date"].tolist()  # samedi 11/09 -> lundi 13/09
    assert all(PARIS.est_ouvert(d) for d in tableau["Date"])


def test_observation_un_jour_ferie_decalee():
    """Observation le lundi 25/12/2028 : Noël et le 26 sont fermés à Paris -> mercredi 27/12."""
    ac = phoenix(maturity=1, no_call_periods=0)
    tableau = calendrier_autocall(ac, date(2028, 9, 25), date(2028, 8, 1), PARIS)
    assert tableau["Date"].iloc[1] == date(2028, 12, 27)
    sans_feries = calendrier_autocall(ac, date(2028, 9, 25), date(2028, 8, 1))
    assert sans_feries["Date"].iloc[1] == date(2028, 12, 25)  # week-ends seulement : pas de décalage


def test_strike_un_jour_ferie_decale():
    tableau = calendrier_autocall(phoenix(), date(2026, 12, 25), AVANT, PARIS)
    assert tableau["Date"].iloc[0] == date(2026, 12, 28)


def test_toutes_les_dates_sont_des_jours_de_bourse():
    ac = phoenix(maturity=10, observation_frequency=12, lookback_period=6 / 12, lookback_frequency="daily")
    tableau = calendrier_autocall(ac, STRIKE, AVANT, PARIS)
    assert all(PARIS.est_ouvert(d) for d in tableau["Date"])
    assert tableau["Date"].is_monotonic_increasing and tableau["Date"].is_unique


def test_dates_choisies_dans_le_tableau_et_l_ancrage():
    """Les dates cochées passent au modèle en années, et reviennent identiques dans le tableau."""
    choisies = [date(2026, 12, 15), date(2027, 1, 4), date(2027, 1, 20)]
    ac = phoenix(lookback_frequency="custom", lookback_dates=tuple(en_annees(STRIKE, d) for d in choisies))
    tableau = calendrier_autocall(ac, STRIKE, AVANT, PARIS)
    assert tableau[tableau["Événement"] == "Fixing best strike"]["Date"].tolist() == choisies
    assert date_ancrage(ac, STRIKE, AVANT, PARIS) == date(2027, 1, 20)  # dernière date choisie
    assert delai_ancrage(ac, STRIKE, AVANT, PARIS) == pytest.approx(42 / 365)
