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


# ----------------------------------------------------------------------
# 14b : nappe de vol (interpolation entre strikes et échéances)
# ----------------------------------------------------------------------
SOURCES_VOL = ("historique", "monnaie", "barriere")


class NappeDeVol:
    """
    Nappe de vol implicite σ(T, K) construite à partir du smile coté (build_smile).

    - Pour une échéance cotée : vol linéaire en log-moneyness k = ln(K / F), F le forward de
      l'échéance ; plate au-delà du premier et du dernier strike coté.
    - Entre deux échéances : interpolation linéaire de la **variance totale** w = σ² T à k fixé.
      La variance totale doit croître avec la maturité (sinon il y aurait un arbitrage de
      calendrier) ; l'interpoler directement préserve cette propriété, ce que ne fait pas
      toujours une interpolation de la vol.
    - Avant la première échéance et après la dernière : **vol plate** (celle de l'échéance la
      plus proche). Un autocall 5 ans dépasse souvent les options cotées (2 ans au plus ici) :
      l'app le signale (`est_extrapolee`).
    """

    def __init__(self, smile):
        if smile is None or len(smile) == 0:
            raise ValueError("pas d'options exploitables pour construire une nappe de vol")
        self.echeances = []  # (T, log-moneyness triés, vols)
        for _, groupe in smile.groupby("T", sort=True):
            if len(groupe) < 2:  # une seule option : pas de smile, on ignore l'échéance
                continue
            k = np.log(groupe["strike"].to_numpy() / groupe["forward"].to_numpy())
            ordre = np.argsort(k)
            self.echeances.append((float(groupe["T"].iloc[0]), k[ordre], groupe["vol"].to_numpy()[ordre]))
        if not self.echeances:
            raise ValueError("pas assez d'options par échéance pour construire une nappe de vol")

    @property
    def premiere_echeance(self):
        return self.echeances[0][0]

    @property
    def derniere_echeance(self):
        return self.echeances[-1][0]

    def est_extrapolee(self, T):
        """Vrai si T est au-delà de la dernière échéance cotée (vol prolongée à plat)."""
        return T > self.derniere_echeance + 1e-12

    def _vol_echeance(self, i, k):
        _, ks, vols = self.echeances[i]
        return float(np.interp(k, ks, vols))  # linéaire entre strikes, plate au-delà

    def vol(self, T, K, forward):
        """Vol implicite pour la maturité T (années) et le strike K, F étant le forward à T."""
        if T <= 0 or K <= 0 or forward <= 0:
            raise ValueError("maturité, strike et forward doivent être positifs")
        k = np.log(K / forward)
        maturites = [e[0] for e in self.echeances]
        if T <= maturites[0]:
            return self._vol_echeance(0, k)
        if T >= maturites[-1]:
            return self._vol_echeance(len(maturites) - 1, k)
        j = int(np.searchsorted(maturites, T))  # maturites[j-1] < T < maturites[j] (ou égal)
        T1, T2 = maturites[j - 1], maturites[j]
        w1 = self._vol_echeance(j - 1, k) ** 2 * T1
        w2 = self._vol_echeance(j, k) ** 2 * T2
        w = w1 + (w2 - w1) * (T - T1) / (T2 - T1)
        return float(np.sqrt(max(w, 0.0) / T))

    def vol_monnaie(self, T, forward):
        """Vol à la monnaie forward (K = F)."""
        return self.vol(T, forward, forward)

    def structure_par_terme(self):
        """[(T, vol à la monnaie)] pour chaque échéance cotée."""
        return [(T, self._vol_echeance(i, 0.0)) for i, (T, _, _) in enumerate(self.echeances)]


def vol_selon_source(nappe, source, T, spot, forward, barriere=None):
    """
    Vol du pricing selon la source choisie :
    - "monnaie" : vol de la nappe à K = forward, à la maturité du produit ;
    - "barriere" : vol à K = barrière × spot (ex. 60 %), à la maturité du produit. Sans barrière
      (note à capital garanti), on reste à la monnaie.
    ("historique" ne passe pas par la nappe.)
    """
    if source not in ("monnaie", "barriere"):
        raise ValueError(f"source de vol inconnue : {source}")
    if source == "monnaie" or barriere is None:
        return nappe.vol_monnaie(T, forward)
    return nappe.vol(T, barriere * spot, forward)
