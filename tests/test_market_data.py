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


# ----------------------------------------------------------------------
# Dernier cours (différé) ou dernière clôture
# ----------------------------------------------------------------------
from datetime import date as Date

HEURE = pd.Timestamp("2026-12-08 17:39", tz="Europe/Paris")
CLOTURE, DATE_CLOTURE = 49.38, Date(2026, 12, 7)


def test_spot_dernier_cours_si_disponible():
    assert md.choose_spot(49.90, HEURE, CLOTURE, DATE_CLOTURE) == (49.90, "dernier cours", HEURE)


@pytest.mark.parametrize("dernier", [None, np.nan, 0.0, -1.0])
def test_spot_cloture_si_dernier_cours_invalide(dernier):
    assert md.choose_spot(dernier, HEURE, CLOTURE, DATE_CLOTURE) == (CLOTURE, "clôture", None)


def test_spot_cloture_si_dernier_cours_perime():
    """Un « dernier cours » plus ancien que la dernière clôture est périmé : on prend la clôture."""
    ancien = pd.Timestamp("2026-12-03 17:35", tz="Europe/Paris")
    assert md.choose_spot(48.0, ancien, CLOTURE, DATE_CLOTURE) == (CLOTURE, "clôture", None)


def test_spot_dernier_cours_meme_sans_heure():
    assert md.choose_spot(49.90, None, CLOTURE, DATE_CLOTURE) == (49.90, "dernier cours", None)


def test_lecture_de_l_heure_du_dernier_echange():
    # En secondes depuis 1970 (UTC), converties dans le fuseau de la place
    secondes = int(pd.Timestamp("2026-12-08 16:39", tz="UTC").timestamp())  # 17:39 à Paris
    heure = md.parse_market_time(secondes, "Europe/Paris")
    assert heure == pd.Timestamp("2026-12-08 17:39", tz="Europe/Paris")
    assert str(heure.tz) == "Europe/Paris"
    # Déjà un Timestamp : inchangé
    assert md.parse_market_time(HEURE) == HEURE
    assert md.parse_market_time(None) is None


class FauxTickerAvecDernierCours(FauxTicker):
    """Historique de FauxTicker + dernier cours différé, comme le renvoie Yahoo en séance."""
    devise = "EUR"
    dernier = 123.45

    @property
    def fast_info(self):
        return {"last_price": self.dernier}

    @property
    def history_metadata(self):
        return {"currency": self.devise, "exchangeTimezoneName": "Europe/Paris",
                "regularMarketTime": pd.Timestamp("2026-12-08 15:12", tz="Europe/Paris")}


def test_telechargement_spot_dernier_cours_vol_et_dividendes_sur_clotures(monkeypatch):
    import yfinance
    monkeypatch.setattr(yfinance, "Ticker", FauxTickerParis)  # sans dernier cours
    sur_clotures = md.fetch_equity_data("FAUX.PA")
    monkeypatch.setattr(yfinance, "Ticker", FauxTickerAvecDernierCours)
    donnees = md.fetch_equity_data("FAUX.PA")

    assert donnees["spot"] == pytest.approx(123.45)
    assert donnees["source_spot"] == "dernier cours"
    assert donnees["heure_spot"] == "2026-12-08T15:12:00+01:00"
    # Clôture, vol et dividendes : identiques au calcul sur les seules clôtures
    assert donnees["cloture"] == pytest.approx(sur_clotures["spot"])
    assert donnees["vol"] == pytest.approx(sur_clotures["vol"])
    assert donnees["div_yield"] == pytest.approx(sur_clotures["div_yield"])


def test_telechargement_dernier_cours_en_pence(monkeypatch):
    import yfinance

    class FauxTickerLondresEnSeance(FauxTickerAvecDernierCours):
        devise = "GBp"
        dernier = 109.05  # pence

    monkeypatch.setattr(yfinance, "Ticker", FauxTickerLondresEnSeance)
    donnees = md.fetch_equity_data("FAUX.L")
    assert donnees["spot"] == pytest.approx(1.0905)
    assert donnees["devise"] == "GBP"


def test_telechargement_cloture_si_fast_info_echoue(monkeypatch):
    import yfinance

    class FauxTickerSansFastInfo(FauxTickerAvecDernierCours):
        @property
        def fast_info(self):
            raise KeyError("last_price")

    monkeypatch.setattr(yfinance, "Ticker", FauxTickerSansFastInfo)
    donnees = md.fetch_equity_data("FAUX.PA")
    assert donnees["source_spot"] == "clôture"
    assert donnees["spot"] == pytest.approx(donnees["cloture"])
    assert donnees["heure_spot"] is None


# ----------------------------------------------------------------------
# Étape 7 : courbes par devise et quanto
# ----------------------------------------------------------------------
TREASURY_CSV = (
    'Date,"1 Mo","1.5 Month","2 Mo","3 Mo","4 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr","20 Yr","30 Yr"\n'
    "12/07/2026,4.28,4.32,4.36,4.37,4.46,4.54,4.68,4.79,4.78,4.84,4.91,5.01,5.41,5.37\n"
    "12/08/2026,4.29,4.32,4.36,4.37,4.47,4.54,4.71,4.83,4.81,4.85,4.92,5.01,5.42,5.38\n"
)


def test_taux_semestriel_en_continu():
    # 4,85 % semestriel = (1 + 0,02425)^2 sur un an = e^(r) avec r = 2 ln(1,02425)
    assert md.semiannual_to_continuous(0.0485) == pytest.approx(2 * np.log(1.02425))
    assert md.semiannual_to_continuous(0.0485) < 0.0485  # le continu est toujours un peu plus bas
    assert md.semiannual_to_continuous(0.0) == 0.0


def test_lecture_courbe_du_tresor():
    curve, date = md.parse_treasury_csv(TREASURY_CSV)
    assert date == "2026-12-08"  # le jour le plus récent, même s'il n'est pas en tête du fichier
    assert curve[5] == pytest.approx(md.semiannual_to_continuous(0.0485))
    assert curve[0.25] == pytest.approx(md.semiannual_to_continuous(0.0437))
    assert len(curve) == 14
    assert md.interpolate_rate(curve, 4) == pytest.approx((curve[3] + curve[5]) / 2)


def test_courbe_du_tresor_vide_refusee():
    with pytest.raises(ValueError):
        md.parse_treasury_csv('Date,"1 Mo"\n')


def test_courbe_par_devise(monkeypatch):
    monkeypatch.setattr(md, "fetch_ecb_curve", lambda: ({1: 0.02}, "2026-12-07"))
    monkeypatch.setattr(md, "fetch_treasury_curve", lambda: ({1: 0.045}, "2026-12-08"))
    assert md.fetch_curve("EUR") == ({1: 0.02}, "2026-12-07", "courbe AAA de la BCE")
    assert md.fetch_curve("USD") == ({1: 0.045}, "2026-12-08", "courbe du Trésor américain")
    assert md.fetch_curve("GBP") is None and md.fetch_curve("CHF") is None  # taux à saisir à la main


def test_courbe_usd_secours_yahoo(monkeypatch):
    def tresor_en_panne():
        raise OSError("site du Trésor indisponible")
    monkeypatch.setattr(md, "fetch_treasury_curve", tresor_en_panne)
    monkeypatch.setattr(md, "fetch_yahoo_usd_curve", lambda: ({0.25: 0.042, 5: 0.047}, "2026-12-08"))
    assert md.fetch_curve("USD")[2] == "taux Yahoo ^IRX / ^FVX / ^TNX"


def test_sens_du_taux_de_change():
    """Apple (USD) payé en EUR : EUR par USD = USDEUR=X, l'inverse de EURUSD=X."""
    assert md.fx_ticker("USD", "EUR") == "USDEUR=X"
    assert md.fx_ticker("CHF", "EUR") == "CHFEUR=X"


def _series(valeurs, dates):
    return pd.Series(valeurs, index=pd.DatetimeIndex(dates))


def test_parametres_quanto_alignement_des_dates():
    """
    L'action et le change n'ont pas les mêmes jours ouvrés : seuls les jours communs comptent.
    Un jour où seul le change cote ne doit pas créer de rendement fictif.
    """
    rng = np.random.default_rng(0)
    jours = pd.bdate_range("2025-06-01", periods=300)
    r_fx = 0.005 * rng.standard_normal(300)
    r_action = 0.6 * r_fx / 0.005 * 0.01 + 0.008 * rng.standard_normal(300)  # corrélé au change
    change = _series(np.exp(np.cumsum(r_fx)), jours)
    action = _series(100 * np.exp(np.cumsum(r_action)), jours)
    # Jours fériés de la bourse : on retire 10 jours de l'action seulement
    action_feriee = action.drop(jours[100:110])
    rho, vol_fx, n = md.quanto_parameters(action_feriee, change)
    assert n == 252  # fenêtre d'un an sur les dates communes
    assert 0.4 < rho < 0.9
    assert vol_fx == pytest.approx(0.005 * np.sqrt(252), rel=0.15)


def test_parametres_quanto_fuseaux_horaires_differents():
    """Yahoo date l'action à New York et le change à Londres : on compare les dates, pas les heures."""
    jours = pd.bdate_range("2026-01-01", periods=60)
    rng = np.random.default_rng(1)
    r = 0.01 * rng.standard_normal(60)
    action = pd.Series(np.exp(np.cumsum(r)), index=jours.tz_localize("America/New_York"))
    change = pd.Series(np.exp(np.cumsum(r)), index=(jours + pd.Timedelta(hours=1)).tz_localize("Europe/London"))
    rho, _, n = md.quanto_parameters(action, change)
    assert n == 59 and rho == pytest.approx(1.0)


def test_parametres_quanto_trop_peu_de_dates():
    jours = pd.bdate_range("2026-01-01", periods=10)
    with pytest.raises(ValueError, match="dates communes"):
        md.quanto_parameters(_series(np.arange(1, 11.0), jours), _series(np.arange(1, 11.0), jours))


def test_dividende_quanto_drift():
    """Le drift en devise du produit vaut r_sous-jacent - q - rho × vol × vol_fx."""
    q, r_usd, r_eur, rho, vol, vol_fx = 0.005, 0.047, 0.025, 0.3, 0.25, 0.08
    q_quanto = md.quanto_div_yield(q, r_usd, r_eur, rho, vol, vol_fx)
    assert r_eur - q_quanto == pytest.approx(r_usd - q - rho * vol * vol_fx)


@pytest.mark.parametrize("rho, vol_fx", [(0.0, 0.08), (0.3, 0.0)])
def test_quanto_sans_correlation_ou_sans_vol_fx_seul_l_ecart_de_taux(rho, vol_fx):
    """Avec rho = 0 ou vol_fx = 0, seul l'écart de taux joue : q' = q + r_produit - r_sous-jacent."""
    assert md.quanto_div_yield(0.01, 0.047, 0.025, rho, 0.25, vol_fx) == pytest.approx(0.01 + 0.025 - 0.047)


def test_quanto_sens_de_la_correction():
    """
    rho > 0 : l'action monte quand le dollar s'apprécie contre l'euro. Payé en euros sans
    conversion, l'investisseur ne profite pas de ce change favorable : le drift BAISSE.
    """
    sans = md.quanto_div_yield(0.01, 0.047, 0.025, 0.0, 0.25, 0.08)
    positif = md.quanto_div_yield(0.01, 0.047, 0.025, 0.5, 0.25, 0.08)
    negatif = md.quanto_div_yield(0.01, 0.047, 0.025, -0.5, 0.25, 0.08)
    assert negatif < sans < positif  # q' plus grand = drift plus petit
