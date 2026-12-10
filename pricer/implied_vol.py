"""
Volatilité implicite : on inverse Black-Scholes sur les prix des options cotées.

La vol historique mesure les variations passées du cours. La vol implicite est celle que
le marché « met » dans le prix des options aujourd'hui : c'est elle qu'un desk utilise.
Elle dépend du strike (le « smile », ou « skew » pour les actions : les puts loin sous le
spot sont plus chers) et de la maturité (la structure par terme).

Fonctions pures (pas d'Internet) : le téléchargement des chaînes d'options est dans
market_data.fetch_option_chain.
"""

from datetime import date as Date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from pricer.black_scholes import bs_price

VOL_MIN, VOL_MAX = 0.001, 3.0  # bornes de recherche de la vol : 0,1 % à 300 %

# Filtres sur les options cotées
ECART_MAX = 0.30  # écart bid-ask maximum, en part du milieu
JOURS_MIN = 7  # pas d'option à moins de 7 jours de l'échéance (prix trop bruités)
MONEYNESS_MIN, MONEYNESS_MAX = 0.5, 1.5  # strikes entre 50 % et 150 % du spot


def implied_vol(prix, S, K, T, r, q, option_type="call"):
    """
    Vol σ telle que bs_price(S, K, T, r, q, σ) = prix, ou None si elle n'existe pas.

    Un prix d'option a des bornes de non-arbitrage. Un call vaut au moins sa valeur intrinsèque
    actualisée, max(S e^(-qT) - K e^(-rT), 0), et au plus S e^(-qT) (l'action elle-même).
    Un put vaut au moins max(K e^(-rT) - S e^(-qT), 0) et au plus K e^(-rT).
    Hors de ces bornes, aucune vol ne donne ce prix : on renvoie None plutôt qu'une valeur fausse.
    Entre les deux, le prix Black-Scholes croît avec σ : on cherche la racine avec brentq.
    """
    if prix is None or not np.isfinite(prix) or T <= 0 or S <= 0 or K <= 0:
        return None
    actions, cash = S * np.exp(-q * T), K * np.exp(-r * T)
    if option_type == "call":
        plancher, plafond = max(actions - cash, 0.0), actions
    else:
        plancher, plafond = max(cash - actions, 0.0), cash
    if not plancher < prix < plafond:
        return None

    def ecart(sigma):
        return bs_price(S, K, T, r, q, sigma, option_type) - prix

    # Prix possible en théorie, mais il faudrait une vol hors de [0,1 % ; 300 %]
    if ecart(VOL_MIN) > 0 or ecart(VOL_MAX) < 0:
        return None
    return float(brentq(ecart, VOL_MIN, VOL_MAX, xtol=1e-12, maxiter=200))


def _taux(r, T):
    """r peut être un taux fixe ou une fonction de la maturité (la courbe interpolée)."""
    return float(r(T)) if callable(r) else float(r)


def options_retenues(options, S, T, forward, option_type):
    """
    Filtre une liste d'options d'une échéance (DataFrame Yahoo : strike, bid, ask, volume,
    openInterest) et renvoie celles qu'on garde, avec leur prix milieu.

    - prix = milieu (bid + ask) / 2 : le dernier prix peut dater de plusieurs jours ;
    - pas de bid, ask ≤ bid, ou écart bid-ask > 30 % du milieu : prix peu fiable ;
    - ni volume ni open interest : personne ne traite cette option ;
    - strike hors de 50 % à 150 % du spot ;
    - hors de la monnaie seulement : puts sous le forward, calls au-dessus. Ce sont les plus
      liquides, et pour des options américaines (actions US), la prime d'exercice anticipé y est
      faible : Black-Scholes reste une bonne approximation.
    """
    if options is None or len(options) == 0:
        return pd.DataFrame(columns=["strike", "prix"])
    o = options.copy()
    for colonne in ("bid", "ask", "volume", "openInterest"):
        o[colonne] = pd.to_numeric(o.get(colonne, 0), errors="coerce").fillna(0.0)
    o["prix"] = (o["bid"] + o["ask"]) / 2
    garde = (o["bid"] > 0) & (o["ask"] > o["bid"])
    garde &= (o["ask"] - o["bid"]) <= ECART_MAX * o["prix"]
    garde &= (o["volume"] > 0) | (o["openInterest"] > 0)
    garde &= o["strike"].between(MONEYNESS_MIN * S, MONEYNESS_MAX * S)
    garde &= (o["strike"] < forward) if option_type == "put" else (o["strike"] >= forward)
    return o.loc[garde, ["strike", "prix"]]


def build_smile(chain, S, r, q, date):
    """
    Smile de vol implicite à partir des chaînes d'options.

    chain : {échéance (date ou "AAAA-MM-JJ") : (calls, puts)}, DataFrames au format Yahoo.
    r : taux continu, fixe ou fonction de la maturité (courbe) ; q : dividende continu ;
    date : date du calcul. Temps = jours calendaires jusqu'à l'échéance / 365.

    Renvoie un DataFrame trié (échéance, strike) : echeance, T, type, strike, moneyness (K/S),
    forward, prix, vol. Les options dont la vol n'existe pas (prix hors bornes) sont retirées.
    """
    aujourd_hui = Date.fromisoformat(str(date)[:10])
    lignes = []
    for echeance, (calls, puts) in chain.items():
        jour = Date.fromisoformat(str(echeance)[:10])
        jours = (jour - aujourd_hui).days
        if jours < JOURS_MIN:
            continue
        T = jours / 365
        taux = _taux(r, T)
        forward = S * np.exp((taux - q) * T)
        for option_type, options in (("put", puts), ("call", calls)):
            for K, prix in options_retenues(options, S, T, forward, option_type).itertuples(index=False):
                vol = implied_vol(prix, S, K, T, taux, q, option_type)
                if vol is not None:
                    lignes.append({"echeance": jour, "T": T, "type": option_type, "strike": float(K),
                                   "moneyness": float(K) / S, "forward": forward, "prix": float(prix), "vol": vol})
    colonnes = ["echeance", "T", "type", "strike", "moneyness", "forward", "prix", "vol"]
    smile = pd.DataFrame(lignes, columns=colonnes)
    return smile.sort_values(["echeance", "strike"]).reset_index(drop=True)
