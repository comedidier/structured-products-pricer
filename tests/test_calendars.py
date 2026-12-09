"""Tests des jours de bourse par place de cotation (étape 9e)."""

from datetime import date

import pytest

from pricer.calendars import WEEKENDS, CalendrierBourse, calendrier_du_ticker, place_du_ticker

PARIS = CalendrierBourse("XPAR", "Euronext Paris", debut=date(2026, 12, 1))
NEW_YORK = CalendrierBourse("XNYS", "New York", debut=date(2026, 12, 1))


def test_place_retrouvee_par_le_suffixe_du_ticker():
    assert place_du_ticker("AC.PA")[0] == "XPAR"
    assert place_du_ticker("VOD.L")[0] == "XLON"
    assert place_du_ticker("NESN.SW")[0] == "XSWX"
    assert place_du_ticker("SAP.DE")[0] == "XETR"
    assert place_du_ticker("AAPL")[0] == "XNYS"  # pas de suffixe : action américaine
    assert place_du_ticker("ABC.ZZ") == (None, None)  # place inconnue


def test_place_inconnue_week_ends_seulement():
    calendrier = calendrier_du_ticker("ABC.ZZ")
    assert calendrier is WEEKENDS
    assert calendrier.est_ouvert(date(2026, 12, 25))  # pas de jours fériés
    assert not calendrier.est_ouvert(date(2026, 12, 26))  # samedi


def test_jours_feries_de_paris():
    assert not PARIS.est_ouvert(date(2026, 12, 25))  # Noël
    assert not PARIS.est_ouvert(date(2028, 12, 26))  # lendemain de Noël (fermé à Paris)
    assert not PARIS.est_ouvert(date(2028, 5, 1))  # 1er mai
    assert PARIS.est_ouvert(date(2026, 12, 24))
    assert PARIS.raison_fermeture(date(2026, 12, 25)) == "férié"
    assert PARIS.raison_fermeture(date(2026, 12, 26)) == "week-end"
    assert PARIS.raison_fermeture(date(2026, 12, 24)) == ""


def test_chaque_place_a_ses_jours_feries():
    assert NEW_YORK.est_ouvert(date(2028, 12, 26))  # ouvert à New York, fermé à Paris
    assert not NEW_YORK.est_ouvert(date(2028, 7, 4))  # fête nationale américaine
    assert PARIS.est_ouvert(date(2028, 7, 4))


def test_jours_feries_jusqu_a_dix_ans():
    """Les produits durent jusqu'à 10 ans : les jours fériés sont connus bien au-delà d'un an."""
    assert not PARIS.est_ouvert(date(2036, 12, 25))
    assert not PARIS.est_ouvert(date(2036, 5, 1))


def test_jour_ouvre_suivant():
    assert PARIS.jour_ouvre_suivant(date(2026, 12, 25)) == date(2026, 12, 28)  # ven. férié -> lundi
    assert PARIS.jour_ouvre_suivant(date(2026, 12, 26)) == date(2026, 12, 28)  # samedi -> lundi
    assert PARIS.jour_ouvre_suivant(date(2028, 12, 25)) == date(2028, 12, 27)  # lun. 25 et mar. 26 fermés
    assert PARIS.jour_ouvre_suivant(date(2026, 12, 24)) == date(2026, 12, 24)


@pytest.mark.parametrize("ticker", ["AC.PA", "AAPL", "VOD.L", "NESN.SW"])
def test_jours_ouvres_apres_ne_proposent_jamais_un_jour_ferme(ticker):
    calendrier = calendrier_du_ticker(ticker)
    jours = calendrier.jours_ouvres_apres(date(2026, 12, 9), 126)  # 6 mois de fixings quotidiens
    assert len(jours) == 126
    assert all(calendrier.est_ouvert(j) for j in jours)
    assert all(j.weekday() < 5 for j in jours)
    assert jours == sorted(set(jours))
