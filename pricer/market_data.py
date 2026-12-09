"""
Données de marché automatiques : spot, vol historique, dividende et taux.

Deux familles de fonctions :
  - les CALCULS (historical_vol, dividend_yield, interpolate_rate, parse_ecb_csv) :
    ils prennent des données en entrée et ne vont jamais sur Internet,
    ce qui permet de les tester hors ligne sur des données fictives ;
  - les TÉLÉCHARGEMENTS (fetch_equity_data, fetch_ecb_curve, risk_free_rate) :
    ils récupèrent les données puis appellent les calculs.

Sources :
  - actions : Yahoo Finance, via la librairie yfinance ;
  - taux : courbe des taux zéro-coupon de la BCE, construite sur les obligations
    d'État de la zone euro notées AAA (modèle de Svensson, taux en continu).
"""

import csv
import io
import urllib.request
from datetime import timedelta

import numpy as np

TRADING_DAYS = 252  # jours de bourse par an
DEFAULT_RATE = 0.025  # taux utilisé si l'API de la BCE ne répond pas

# Série BCE : YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_5Y = taux zéro-coupon 5 ans
#   B = quotidien, U2 = zone euro, G_N_A = obligations d'État notées AAA,
#   SV_C_YM = modèle de Svensson, taux composés en continu, SR = spot rate.
ECB_PILLARS = {"3M": 0.25, "6M": 0.5, "9M": 0.75, "1Y": 1, "2Y": 2, "3Y": 3, "4Y": 4,
               "5Y": 5, "6Y": 6, "7Y": 7, "8Y": 8, "9Y": 9, "10Y": 10, "15Y": 15}
ECB_URL = ("https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM."
           + "+".join("SR_" + p for p in ECB_PILLARS)
           + "?lastNObservations=1&format=csvdata")


# ----------------------------------------------------------------------
# Calculs (sans Internet)
# ----------------------------------------------------------------------
def historical_vol(prices, window=TRADING_DAYS):
    """
    Volatilité historique annualisée sur les `window` derniers rendements.

    vol = écart-type des rendements log quotidiens × √252
    C'est la vol RÉALISÉE dans le passé, pas la vol implicite cotée sur les options.
    """
    prices = np.asarray(prices, dtype=float)
    log_returns = np.diff(np.log(prices))[-window:]
    if len(log_returns) < 2:
        raise ValueError("Pas assez de cours pour calculer une volatilité")
    return float(log_returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def dividend_yield(dividends, spot, as_of):
    """
    Taux de dividende continu à partir des dividendes des 12 derniers mois.

    dividends : série pandas (index = dates de détachement, valeurs = montants par action)
    Rendement discret : D / S. Converti en taux continu : q = ln(1 + D / S),
    pour être cohérent avec la convention du pricer (S_T contient e^(-qT)).
    """
    debut = as_of - timedelta(days=365)
    total = dividends[(dividends.index > debut) & (dividends.index <= as_of)].sum()
    return float(np.log(1 + total / spot)), float(total)


def interpolate_rate(curve, maturity):
    """
    Taux de la courbe à une maturité donnée, par interpolation linéaire.

    curve : dictionnaire {maturité en années: taux}.
    Au-delà des maturités connues, on garde le taux le plus proche (extrapolation plate).
    """
    maturities = sorted(curve)
    return float(np.interp(maturity, maturities, [curve[m] for m in maturities]))


def parse_ecb_csv(text):
    """
    Lit la réponse CSV de l'API de la BCE.
    Renvoie ({maturité en années: taux décimal}, date de la courbe 'AAAA-MM-JJ').
    """
    curve, dates = {}, set()
    for ligne in csv.DictReader(io.StringIO(text)):
        pilier = ligne["DATA_TYPE_FM"].removeprefix("SR_")
        if pilier in ECB_PILLARS and ligne["OBS_VALUE"]:
            curve[ECB_PILLARS[pilier]] = float(ligne["OBS_VALUE"]) / 100  # la BCE publie en %
            dates.add(ligne["TIME_PERIOD"])
    if not curve:
        raise ValueError("Réponse de la BCE vide ou illisible")
    return curve, max(dates)


# Devises cotées en sous-unités sur Yahoo : (vraie devise, diviseur).
# Ex : Londres cote en pence (GBp) et non en livres (GBP) : 250 GBp = 2,50 GBP.
SUBUNIT_CURRENCIES = {
    "GBp": ("GBP", 100),  # pence (Londres)
    "GBX": ("GBP", 100),  # autre code des pence
    "ZAc": ("ZAR", 100),  # cents sud-africains (Johannesburg)
    "ILA": ("ILS", 100),  # agorot israéliens (Tel-Aviv)
}


def normalize_currency(currency):
    """
    Devise de cotation Yahoo -> (devise à utiliser, diviseur à appliquer aux prix).
    'GBp' -> ('GBP', 100) ; 'EUR' -> ('EUR', 1).
    """
    return SUBUNIT_CURRENCIES.get(currency, (currency, 1))


def format_search_results(quotes, currencies):
    """
    Met en forme les résultats de recherche Yahoo.

    quotes     : liste de dictionnaires renvoyés par yf.Search(...).quotes
    currencies : {ticker: devise de cotation Yahoo} (ex : {"VOD.L": "GBp"})
    Ne garde que les actions (quoteType EQUITY) : pas de futures, d'ETF ni d'indices.
    Renvoie une liste de dictionnaires {ticker, nom, place, devise_cotation, devise}.
    """
    resultats = []
    for quote in quotes:
        if quote.get("quoteType") != "EQUITY" or not quote.get("symbol"):
            continue
        ticker = quote["symbol"]
        devise_cotation = currencies.get(ticker) or "?"
        resultats.append({
            "ticker": ticker,
            "nom": quote.get("longname") or quote.get("shortname") or ticker,
            "place": quote.get("exchDisp") or quote.get("exchange") or "?",
            "devise_cotation": devise_cotation,
            "devise": normalize_currency(devise_cotation)[0],
        })
    return resultats


def result_label(resultat):
    """
    Libellé affiché dans la liste : 'VOD.L · London · GBP (cotée en GBp) — Vodafone Group'.
    Ticker, place et devise d'abord : la liste étant étroite, c'est la fin du nom qui est coupée.
    """
    devise = resultat["devise"]
    if resultat["devise_cotation"] != devise:
        devise += f" (cotée en {resultat['devise_cotation']})"
    return f"{resultat['ticker']} · {resultat['place']} · {devise} — {resultat['nom']}"


def parse_market_time(value, timezone=None):
    """
    Heure du dernier échange donnée par Yahoo -> pd.Timestamp avec fuseau horaire (ou None).
    Selon les versions, yfinance la donne déjà en Timestamp, ou en secondes depuis 1970 (UTC).
    """
    import pandas as pd

    if value is None:
        return None
    if isinstance(value, (int, float)):
        horodatage = pd.Timestamp(value, unit="s", tz="UTC")
        return horodatage.tz_convert(timezone) if timezone else horodatage
    return pd.Timestamp(value)


def choose_spot(last_price, last_time, close, close_date):
    """
    Choix du spot : le dernier cours s'il est disponible, sinon la dernière clôture.

    last_price : dernier cours Yahoo (différé d'environ 15 minutes), ou None
    last_time  : heure de ce dernier cours (pd.Timestamp), ou None si inconnue
    close, close_date : dernière clôture de l'historique et sa date
    Renvoie (spot, source, heure) avec source = "dernier cours" ou "clôture".

    On revient à la clôture si le dernier cours est absent, nul, NaN,
    ou plus ancien que la dernière clôture (donnée périmée).
    """
    valide = last_price is not None and np.isfinite(last_price) and last_price > 0
    if not valide:
        return close, "clôture", None
    if last_time is not None and last_time.date() < close_date:
        return close, "clôture", None
    return float(last_price), "dernier cours", last_time


# ----------------------------------------------------------------------
# Téléchargements
# ----------------------------------------------------------------------
def search_underlyings(query, max_results=10):
    """Recherche d'actions par nom ou ticker sur Yahoo Finance (ex : 'apple', 'TTE', 'Nestlé')."""
    import yfinance as yf

    quotes = yf.Search(query, max_results=max_results).quotes
    # La recherche ne donne pas la devise : on la demande pour chaque action trouvée.
    currencies = {}
    for quote in quotes:
        if quote.get("quoteType") == "EQUITY":
            try:
                currencies[quote["symbol"]] = yf.Ticker(quote["symbol"]).fast_info["currency"]
            except Exception:
                currencies[quote["symbol"]] = None  # devise inconnue : affichée « ? »
    return format_search_results(quotes, currencies)


def fetch_equity_data(ticker):
    """
    Spot, vol historique 1 an, dividende et devise d'une action, via Yahoo Finance.

    Spot = dernier cours (différé d'environ 15 minutes), sinon dernière clôture.
    Vol et dividendes sont calculés sur les clôtures.
    Les prix sont renvoyés dans la vraie devise (en GBP et non en pence pour Londres).
    Lève une exception si les données sont indisponibles (pas de réseau, ticker inconnu).
    """
    import yfinance as yf  # importé ici : les calculs ci-dessus n'en ont pas besoin

    action = yf.Ticker(ticker)
    histo = action.history(period="13mo", auto_adjust=False)
    # Yahoo renvoie parfois une dernière ligne sans cours (séance pas encore clôturée,
    # donnée corrigée) : on l'enlève, sinon le spot et la vol vaudraient NaN.
    histo = histo.dropna(subset=["Close", "Adj Close"])
    if histo.empty:
        raise ValueError(f"Aucune donnée Yahoo Finance pour {ticker}")

    # Devise de cotation, lue dans les métadonnées de l'historique (pas de requête en plus).
    # Les actions de Londres sont en pence (GBp) : on convertit cours et dividendes en livres.
    metadonnees = getattr(action, "history_metadata", None) or {}
    devise_cotation = metadonnees.get("currency") or "?"
    devise, diviseur = normalize_currency(devise_cotation)
    histo[["Close", "Adj Close", "Dividends"]] = histo[["Close", "Adj Close", "Dividends"]] / diviseur

    derniere_date = histo.index[-1]
    cloture = float(histo["Close"].iloc[-1])  # dernier cours de clôture
    # Vol sur les clôtures AJUSTÉES des dividendes : sinon chaque détachement
    # ressemblerait à une baisse du cours et gonflerait la vol.
    vol = historical_vol(histo["Adj Close"])
    q, total_div = dividend_yield(histo["Dividends"], cloture, derniere_date)

    # Dernier cours (différé), avec l'heure du dernier échange lue dans les métadonnées
    try:
        dernier_cours = action.fast_info["last_price"]
        dernier_cours = None if dernier_cours is None else float(dernier_cours) / diviseur
    except Exception:
        dernier_cours = None
    heure = parse_market_time(metadonnees.get("regularMarketTime"), metadonnees.get("exchangeTimezoneName"))
    spot, source_spot, heure_spot = choose_spot(dernier_cours, heure, cloture, derniere_date.date())

    return {
        "spot": spot,
        "source_spot": source_spot,  # "dernier cours" ou "clôture"
        "heure_spot": heure_spot.isoformat() if heure_spot is not None else None,
        "cloture": cloture,
        "vol": vol,
        "div_yield": q,
        "dividendes_12m": total_div,
        "date": derniere_date.date().isoformat(),
        "devise": devise,
        "devise_cotation": devise_cotation,
    }


def fetch_ecb_curve(timeout=10):
    """Courbe des taux AAA de la BCE : ({maturité: taux}, date)."""
    requete = urllib.request.Request(ECB_URL, headers={"Accept": "text/csv"})
    with urllib.request.urlopen(requete, timeout=timeout) as reponse:
        return parse_ecb_csv(reponse.read().decode("utf-8"))


def risk_free_rate(maturity, curve=None):
    """
    Taux sans risque à la maturité du produit.
    Renvoie (taux, source). Si la courbe n'est pas disponible : DEFAULT_RATE.
    """
    if curve is None:
        try:
            curve, date = fetch_ecb_curve()
        except Exception:
            return DEFAULT_RATE, "taux par défaut (API BCE indisponible)"
    else:
        curve, date = curve
    return interpolate_rate(curve, maturity), f"courbe AAA de la BCE du {date}"
