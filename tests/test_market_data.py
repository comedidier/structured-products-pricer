"""
Tests des calculs de données de marché, sur des données fictives.
Aucun appel Internet : les tests passent hors ligne.
"""

from datetime import datetime
import urllib.request

import numpy as np
import pandas as pd
import pytest

from pricer import market_data as md


# ----------------------------------------------------------------------
# Volatilité historique
# ----------------------------------------------------------------------
def test_vol_nulle_si_rendement_constant():
    prix = 100 * np.exp(0.001 * np.arange(300))  # +0,1 % chaque jour, sans aléa
    assert md.historical_vol(prix) == pytest.approx(0.0, abs=1e-12)


def test_vol_calculee_a_la_main():
    # Rendements log alternés +1 % / -1 % : écart-type = 0,01 (à la correction ddof près)
    rendements = np.tile([0.01, -0.01], 50)
    prix = 100 * np.exp(np.concatenate([[0], np.cumsum(rendements)]))
    attendu = np.std(rendements, ddof=1) * np.sqrt(252)
    assert md.historical_vol(prix) == pytest.approx(attendu)


def test_vol_retrouve_la_vol_d_une_simulation():
    rng = np.random.default_rng(0)
    sigma = 0.25
    rendements = sigma / np.sqrt(252) * rng.standard_normal(252 * 20)
    prix = 100 * np.exp(np.concatenate([[0], np.cumsum(rendements)]))
    # Fenêtre de 20 ans pour que l'erreur d'échantillonnage soit faible
    assert md.historical_vol(prix, window=252 * 20) == pytest.approx(sigma, rel=0.03)


def test_vol_utilise_seulement_la_derniere_annee():
    calme = 100 * np.exp(np.concatenate([[0], np.cumsum(np.tile([0.001, -0.001], 200))]))
    agite = calme[-1] * np.exp(np.cumsum(np.tile([0.02, -0.02], 126)))
    prix = np.concatenate([calme, agite])  # 252 derniers rendements = période agitée
    assert md.historical_vol(prix) == pytest.approx(0.02 * np.sqrt(252), rel=0.01)


def test_vol_refuse_trop_peu_de_cours():
    with pytest.raises(ValueError):
        md.historical_vol([100, 101])


# ----------------------------------------------------------------------
# Dividende
# ----------------------------------------------------------------------
def dividendes(dates_montants):
    return pd.Series([m for _, m in dates_montants],
                     index=pd.to_datetime([d for d, _ in dates_montants]))


def test_dividende_somme_12_derniers_mois_et_taux_continu():
    divs = dividendes([("2025-05-10", 9.0),   # plus de 12 mois : exclu
                       ("2026-01-15", 1.0),
                       ("2026-06-15", 2.0)])
    q, total = md.dividend_yield(divs, spot=100.0, as_of=datetime(2026, 12, 8))
    assert total == pytest.approx(3.0)
    assert q == pytest.approx(np.log(1.03))  # rendement discret 3 % -> taux continu
    assert q < 0.03  # le taux continu est un peu plus petit que le rendement discret


def test_dividende_nul_sans_detachement():
    q, total = md.dividend_yield(dividendes([]), spot=50.0, as_of=datetime(2026, 12, 8))
    assert q == 0.0 and total == 0.0


# ----------------------------------------------------------------------
# Courbe des taux
# ----------------------------------------------------------------------
COURBE = {0.5: 0.02, 1: 0.025, 5: 0.03, 10: 0.035}


def test_interpolation_lineaire():
    assert md.interpolate_rate(COURBE, 1) == pytest.approx(0.025)  # pilier exact
    assert md.interpolate_rate(COURBE, 3) == pytest.approx(0.0275)  # entre 1 et 5 ans
    assert md.interpolate_rate(COURBE, 0.1) == pytest.approx(0.02)  # extrapolation plate
    assert md.interpolate_rate(COURBE, 30) == pytest.approx(0.035)


CSV_BCE = """KEY,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE
YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_6M,SR_6M,2026-12-07,2.84
YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_1Y,SR_1Y,2026-12-07,2.95
YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_5Y,SR_5Y,2026-12-07,3.02
"""


def test_lecture_csv_bce():
    courbe, date = md.parse_ecb_csv(CSV_BCE)
    assert date == "2026-12-07"
    assert courbe == {0.5: pytest.approx(0.0284), 1: pytest.approx(0.0295), 5: pytest.approx(0.0302)}


def test_lecture_csv_bce_vide():
    with pytest.raises(ValueError):
        md.parse_ecb_csv("KEY,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE\n")


def test_taux_par_defaut_si_bce_indisponible(monkeypatch):
    def pas_de_reseau(*args, **kwargs):
        raise OSError("pas de réseau")
    monkeypatch.setattr(urllib.request, "urlopen", pas_de_reseau)

    taux, source = md.risk_free_rate(5)
    assert taux == md.DEFAULT_RATE
    assert "défaut" in source


def test_taux_avec_courbe_fournie():
    taux, source = md.risk_free_rate(3, (COURBE, "2026-12-07"))
    assert taux == pytest.approx(0.0275)
    assert "2026-12-07" in source


# ----------------------------------------------------------------------
# Téléchargement Yahoo, avec un faux yfinance (sans Internet)
# ----------------------------------------------------------------------
class FauxTicker:
    """Imite yf.Ticker : 300 séances de cours, puis une dernière ligne sans cours (NaN)."""

    def __init__(self, ticker):
        pass

    def history(self, period, auto_adjust):
        dates = pd.bdate_range("2025-10-01", periods=301, tz="Europe/Paris")
        prix = 100 * np.exp(np.tile([0.01, -0.01], 151)[:301].cumsum())
        prix[-1] = np.nan  # séance du jour pas encore clôturée
        dividendes = np.zeros(301)
        dividendes[250] = 2.0
        return pd.DataFrame({"Close": prix, "Adj Close": prix, "Dividends": dividendes}, index=dates)


def test_telechargement_ignore_la_ligne_sans_cours(monkeypatch):
    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", FauxTicker)

    donnees = md.fetch_equity_data("FAUX.PA")
    attendu = FauxTicker("FAUX.PA").history("13mo", False).dropna()
    assert donnees["spot"] == pytest.approx(attendu["Close"].iloc[-1])
    assert donnees["date"] == attendu.index[-1].date().isoformat()
    assert np.isfinite(donnees["vol"]) and donnees["vol"] > 0
    assert donnees["dividendes_12m"] == pytest.approx(2.0)


# ----------------------------------------------------------------------
# Devises cotées en sous-unités (pence, cents...)
# ----------------------------------------------------------------------
def test_conversion_des_devises():
    assert md.normalize_currency("GBp") == ("GBP", 100)
    assert md.normalize_currency("ZAc") == ("ZAR", 100)
    assert md.normalize_currency("EUR") == ("EUR", 1)
    assert md.normalize_currency("USD") == ("USD", 1)


class FauxTickerLondres(FauxTicker):
    """Même historique que FauxTicker, mais coté en pence comme à Londres."""
    history_metadata = {"currency": "GBp"}


class FauxTickerParis(FauxTicker):
    history_metadata = {"currency": "EUR"}


def test_pence_convertis_en_livres(monkeypatch):
    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", FauxTickerParis)
    en_euros = md.fetch_equity_data("FAUX.PA")
    monkeypatch.setattr(yfinance, "Ticker", FauxTickerLondres)
    en_pence = md.fetch_equity_data("FAUX.L")

    assert en_pence["devise"] == "GBP" and en_pence["devise_cotation"] == "GBp"
    assert en_pence["spot"] == pytest.approx(en_euros["spot"] / 100)  # 100 pence = 1 livre
    assert en_pence["dividendes_12m"] == pytest.approx(en_euros["dividendes_12m"] / 100)
    # Vol et taux de dividende ne dépendent que de rapports : inchangés
    assert en_pence["vol"] == pytest.approx(en_euros["vol"])
    assert en_pence["div_yield"] == pytest.approx(en_euros["div_yield"])


# ----------------------------------------------------------------------
# Recherche de sous-jacents (résultats Yahoo fictifs)
# ----------------------------------------------------------------------
QUOTES = [
    {"symbol": "AAPL", "longname": "Apple Inc.", "shortname": "Apple Inc.", "quoteType": "EQUITY",
     "exchange": "NMS", "exchDisp": "NASDAQ"},
    {"symbol": "SAAPL=F", "shortname": "Apple futures", "quoteType": "FUTURE", "exchDisp": "CME"},
    {"symbol": "TTEQ", "shortname": "Tech ETF", "quoteType": "ETF", "exchDisp": "NASDAQ"},
    {"symbol": "VOD.L", "longname": None, "shortname": "VODAFONE GROUP PLC", "quoteType": "EQUITY",
     "exchange": "LSE", "exchDisp": "London"},
    {"symbol": "XYZ", "quoteType": "EQUITY", "exchange": "ABC"},  # nom et place manquants
]
DEVISES = {"AAPL": "USD", "VOD.L": "GBp"}


def test_recherche_garde_seulement_les_actions():
    resultats = md.format_search_results(QUOTES, DEVISES)
    assert [r["ticker"] for r in resultats] == ["AAPL", "VOD.L", "XYZ"]


def test_recherche_met_en_forme_les_resultats():
    apple, vodafone, xyz = md.format_search_results(QUOTES, DEVISES)
    assert apple == {"ticker": "AAPL", "nom": "Apple Inc.", "place": "NASDAQ",
                     "devise_cotation": "USD", "devise": "USD"}
    assert vodafone["nom"] == "VODAFONE GROUP PLC"  # pas de nom long : on prend le nom court
    assert vodafone["devise"] == "GBP" and vodafone["devise_cotation"] == "GBp"
    assert xyz["nom"] == "XYZ" and xyz["place"] == "ABC" and xyz["devise"] == "?"


def test_libelle_des_resultats():
    apple, vodafone, _ = md.format_search_results(QUOTES, DEVISES)
    assert md.result_label(apple) == "AAPL · NASDAQ · USD — Apple Inc."
    assert md.result_label(vodafone) == "VOD.L · London · GBP (cotée en GBp) — VODAFONE GROUP PLC"


def test_recherche_sans_internet(monkeypatch):
    """search_underlyings avec un faux yf.Search et un faux yf.Ticker."""
    import yfinance

    class FauxSearch:
        def __init__(self, requete, max_results):
            self.quotes = QUOTES

    class FauxTickerDevise:
        def __init__(self, ticker):
            self.fast_info = {"currency": DEVISES.get(ticker, "EUR")}

    monkeypatch.setattr(yfinance, "Search", FauxSearch)
    monkeypatch.setattr(yfinance, "Ticker", FauxTickerDevise)
    resultats = md.search_underlyings("apple")
    assert [(r["ticker"], r["devise"]) for r in resultats] == [("AAPL", "USD"), ("VOD.L", "GBP"), ("XYZ", "EUR")]
