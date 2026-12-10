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


# Courbe du Trésor américain : taux « par » quotidiens, en %, base semestrielle (bond-equivalent)
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                "daily-treasury-rates.csv/{annee}/all?type=daily_treasury_yield_curve"
                "&field_tdr_date_value={annee}&page&_format=csv")
TREASURY_PILLARS = {"1 Mo": 1 / 12, "1.5 Month": 1.5 / 12, "2 Mo": 2 / 12, "3 Mo": 0.25, "4 Mo": 4 / 12,
                    "6 Mo": 0.5, "1 Yr": 1, "2 Yr": 2, "3 Yr": 3, "5 Yr": 5, "7 Yr": 7, "10 Yr": 10,
                    "20 Yr": 20, "30 Yr": 30}
# Secours Yahoo pour l'USD : rendements des T-bills 13 semaines, Treasuries 5 et 10 ans (en %)
YAHOO_USD_RATES = {"^IRX": 0.25, "^FVX": 5, "^TNX": 10}
# Devises avec une courbe téléchargée automatiquement ; les autres : taux saisi à la main
CURVE_SOURCES = {"EUR": "BCE — courbe AAA", "USD": "Trésor américain"}


# ----------------------------------------------------------------------
# Calculs (sans Internet)
# ----------------------------------------------------------------------
def choose_expiries(expiries, today, max_count=8, min_days=30, max_days=730):
    """
    Échéances d'options à télécharger : entre 1 mois et 2 ans, au plus max_count, réparties
    régulièrement (Yahoo liste beaucoup d'échéances proches, hebdomadaires, et peu de lointaines).
    """
    from datetime import date as Date

    jour = Date.fromisoformat(str(today)[:10])
    dans_la_fenetre = sorted(e for e in expiries
                             if min_days <= (Date.fromisoformat(str(e)[:10]) - jour).days <= max_days)
    if len(dans_la_fenetre) <= max_count:
        return dans_la_fenetre
    rangs = np.unique(np.round(np.linspace(0, len(dans_la_fenetre) - 1, max_count)).astype(int))
    return [dans_la_fenetre[i] for i in rangs]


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


def semiannual_to_continuous(rate):
    """Taux à composition semestrielle (convention des Treasuries) -> taux continu : 2 ln(1 + y/2)."""
    return 2 * np.log(1 + rate / 2)


def parse_treasury_csv(text):
    """
    CSV du Trésor américain -> ({maturité en années: taux continu}, date ISO) pour le jour le plus récent.
    Les taux publiés sont en %, à composition semestrielle : on les convertit en taux continus.
    """
    lignes = list(csv.DictReader(io.StringIO(text)))
    if not lignes:
        raise ValueError("courbe du Trésor vide")

    def date_iso(ligne):
        mois, jour, annee = ligne["Date"].split("/")
        return f"{annee}-{mois}-{jour}"

    derniere = max(lignes, key=date_iso)  # le fichier est trié, mais on ne s'y fie pas
    curve = {maturite: float(semiannual_to_continuous(float(derniere[colonne]) / 100))
             for colonne, maturite in TREASURY_PILLARS.items() if derniere.get(colonne)}
    if not curve:
        raise ValueError("courbe du Trésor sans taux")
    return curve, date_iso(derniere)


def fx_ticker(underlying_currency, product_currency):
    """
    Ticker Yahoo du taux de change exprimé en DEVISE DU PRODUIT PAR UNITÉ DE DEVISE DU SOUS-JACENT.
    Ex : Apple (USD) payé en EUR -> "USDEUR=X" = nombre d'euros pour 1 dollar (l'inverse de EURUSD=X).
    C'est ce sens qui entre dans la correction quanto : attention, c'est l'erreur classique.
    """
    return f"{underlying_currency}{product_currency}=X"


def quanto_parameters(stock_prices, fx_prices, window=TRADING_DAYS):
    """
    Corrélation et vol du change pour la correction quanto, sur les rendements log quotidiens.

    stock_prices : cours de l'action, en devise locale (pd.Series indexée par dates)
    fx_prices    : taux de change en devise du produit par unité de devise du sous-jacent
    Les deux marchés n'ont pas les mêmes jours fériés : on aligne d'abord les dates et on ne garde
    que les jours communs. Renvoie (rho, vol_fx, nombre de rendements utilisés).
    """
    import pandas as pd

    def par_date(series):
        series = series.dropna()
        index = series.index
        if getattr(index, "tz", None) is not None:
            index = index.tz_localize(None)
        series = pd.Series(series.to_numpy(), index=pd.DatetimeIndex(index).normalize())
        return series[~series.index.duplicated(keep="last")]

    communs = pd.concat([par_date(stock_prices), par_date(fx_prices)], axis=1, join="inner").tail(window + 1)
    rendements = np.log(communs).diff().dropna()
    if len(rendements) < 20:
        raise ValueError("pas assez de dates communes entre l'action et le change")
    rho = float(rendements.iloc[:, 0].corr(rendements.iloc[:, 1]))
    vol_fx = float(rendements.iloc[:, 1].std(ddof=1) * np.sqrt(TRADING_DAYS))
    return rho, vol_fx, len(rendements)


def historical_correlation(prices, window=TRADING_DAYS):
    """
    Matrice de corrélation des rendements log quotidiens de plusieurs actions, sur un an.

    prices : liste de pd.Series de cours (une par action, indexées par dates).
    Les places n'ont pas les mêmes jours fériés : on ne garde que les DATES COMMUNES à toutes.
    Renvoie (matrice numpy n × n, nombre de rendements utilisés).
    """
    import pandas as pd

    def par_date(series):
        series = series.dropna()
        index = series.index
        if getattr(index, "tz", None) is not None:
            index = index.tz_localize(None)
        series = pd.Series(series.to_numpy(), index=pd.DatetimeIndex(index).normalize())
        return series[~series.index.duplicated(keep="last")]

    communs = pd.concat([par_date(p) for p in prices], axis=1, join="inner").tail(window + 1)
    rendements = np.log(communs).diff().dropna()
    if len(rendements) < 20:
        raise ValueError("pas assez de dates communes entre les actions pour estimer la corrélation")
    return rendements.corr().to_numpy(), len(rendements)


def fetch_correlation(tickers):
    """Corrélation historique (1 an, dates communes) entre plusieurs actions, via Yahoo Finance."""
    import yfinance as yf

    cours = [yf.Ticker(t).history(period="13mo", auto_adjust=False)["Adj Close"] for t in tickers]
    for ticker, serie in zip(tickers, cours):
        if serie.dropna().empty:
            raise ValueError(f"historique indisponible pour {ticker}")
    return historical_correlation(cours)


def quanto_div_yield(div_yield, rate_underlying, rate_product, rho, vol, vol_fx):
    """
    Dividende « quanto-ajusté » q' pour pricer un produit quanto avec les formules habituelles.

    Dans la devise du produit, le drift du sous-jacent est r_sous-jacent - q - rho × vol × vol_fx,
    et les flux sont actualisés au taux de la devise du produit. Avec Market(rate=r_produit,
    div_yield=q'), le drift r_produit - q' vaut exactement ce drift si :
        q' = q + r_produit - r_sous-jacent + rho × vol × vol_fx
    """
    return div_yield + rate_product - rate_underlying + rho * vol * vol_fx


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


def est_limite_de_requetes(erreur) -> bool:
    """
    Vrai si Yahoo Finance a refusé la requête pour excès de demandes (« Too Many Requests », HTTP 429).
    Fréquent sur les serveurs partagés (Streamlit Community Cloud) : beaucoup d'apps passent par la même adresse.
    """
    texte = f"{type(erreur).__name__} {erreur}".lower()
    return any(motif in texte for motif in ("ratelimit", "rate limit", "too many requests", "429"))


def message_erreur_yahoo(erreur, quoi="Données Yahoo Finance") -> str:
    """Message clair à afficher quand Yahoo Finance ne répond pas, selon la cause de l'erreur."""
    if est_limite_de_requetes(erreur):
        return (f"{quoi} momentanément indisponibles : Yahoo Finance limite le nombre de requêtes depuis ce "
                f"serveur (« Too Many Requests »). Réessayez dans quelques minutes, ou saisissez les données "
                f"à la main dans le bandeau.")
    return f"{quoi} indisponibles ({erreur}). Saisissez les données à la main dans le bandeau."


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


def fetch_treasury_curve(timeout=10, today=None):
    """Courbe du Trésor américain : ({maturité: taux continu}, date). Début janvier : fichier de l'année d'avant."""
    from datetime import date as Date

    annee = (today or Date.today()).year
    for a in (annee, annee - 1):
        requete = urllib.request.Request(TREASURY_URL.format(annee=a), headers={"Accept": "text/csv"})
        with urllib.request.urlopen(requete, timeout=timeout) as reponse:
            texte = reponse.read().decode("utf-8")
        try:
            return parse_treasury_csv(texte)
        except ValueError:
            continue
    raise ValueError("courbe du Trésor indisponible")


def fetch_yahoo_usd_curve():
    """Secours USD : ^IRX (3 mois), ^FVX (5 ans), ^TNX (10 ans), en %, convertis en taux continus."""
    import yfinance as yf

    curve, date = {}, None
    for ticker, maturite in YAHOO_USD_RATES.items():
        histo = yf.Ticker(ticker).history(period="10d")["Close"].dropna()
        if not histo.empty:
            curve[maturite] = float(semiannual_to_continuous(histo.iloc[-1] / 100))
            date = histo.index[-1].date().isoformat()
    if not curve:
        raise ValueError("taux USD Yahoo indisponibles")
    return curve, date


def fetch_curve(currency):
    """
    Courbe de taux sans risque d'une devise : (courbe, date, source), ou None si aucune source
    automatique (GBP, CHF... : taux à saisir à la main).
    """
    if currency == "EUR":
        curve, date = fetch_ecb_curve()
        return curve, date, "courbe AAA de la BCE"
    if currency == "USD":
        try:
            curve, date = fetch_treasury_curve()
            return curve, date, "courbe du Trésor américain"
        except Exception:
            curve, date = fetch_yahoo_usd_curve()
            return curve, date, "taux Yahoo ^IRX / ^FVX / ^TNX"
    return None


def fetch_quanto_data(ticker, underlying_currency, product_currency):
    """Corrélation action / change et vol du change, sur 1 an de clôtures (pour un produit quanto)."""
    import yfinance as yf

    action = yf.Ticker(ticker).history(period="13mo", auto_adjust=False)["Adj Close"]
    paire = fx_ticker(underlying_currency, product_currency)
    change = yf.Ticker(paire).history(period="13mo")["Close"]
    if action.dropna().empty or change.dropna().empty:
        raise ValueError(f"historique indisponible pour {ticker} ou {paire}")
    rho, vol_fx, n_jours = quanto_parameters(action, change)
    return {"rho": rho, "vol_fx": vol_fx, "jours": n_jours, "paire": paire,
            "date": change.dropna().index[-1].date().isoformat()}


def fetch_option_chain(ticker, today=None, max_expiries=8):
    """
    Chaînes d'options cotées sur Yahoo : {"chaine": {échéance: (calls, puts)}, "spot", "date"}.
    Yahoo n'a pas les options des actions européennes (vérifié sur AC.PA, MC.PA, TTE.PA, SAP.DE) :
    on lève alors une ValueError, et l'app garde la vol historique.
    """
    from datetime import date as Date

    import yfinance as yf

    jour = today or Date.today()
    titre = yf.Ticker(ticker)
    echeances = choose_expiries(titre.options, jour, max_expiries)
    if not echeances:
        raise ValueError(f"pas d'options cotées sur Yahoo Finance pour {ticker}")
    chaine, spot = {}, None
    for echeance in echeances:
        options = titre.option_chain(echeance)
        chaine[echeance] = (options.calls, options.puts)
        spot = spot or (options.underlying or {}).get("regularMarketPrice")
    return {"chaine": chaine, "spot": spot, "date": Date.fromisoformat(str(jour)[:10]).isoformat()}
