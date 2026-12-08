"""
Formules fermées de Black-Scholes pour les options européennes.

On travaille avec un taux de dividende continu q (le modèle de Merton) :
utile pour les actions et les indices qui versent des dividendes.

Notations utilisées dans tout le projet :
    S     : spot (prix actuel du sous-jacent)
    K     : strike
    T     : maturité en années (ex : 0.5 = 6 mois)
    r     : taux sans risque continu (ex : 0.03 = 3 %)
    q     : taux de dividende continu (ex : 0.02 = 2 %)
    sigma : volatilité annuelle (ex : 0.20 = 20 %)
"""

import numpy as np
from scipy.stats import norm


def _check_option_type(option_type):
    """Vérifie qu'on demande bien un call ou un put."""
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type doit être 'call' ou 'put', pas '{option_type}'")


def _d1_d2(S, K, T, r, q, sigma):
    """Calcule les deux termes d1 et d2 qui apparaissent dans toutes les formules."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, q, sigma, option_type="call"):
    """
    Prix Black-Scholes d'un call ou d'un put européen.

    Call = S e^(-qT) N(d1) - K e^(-rT) N(d2)
    Put  = K e^(-rT) N(-d2) - S e^(-qT) N(-d1)
    """
    _check_option_type(option_type)
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)

    # Facteurs d'actualisation
    df_r = np.exp(-r * T)  # actualisation au taux sans risque
    df_q = np.exp(-q * T)  # "actualisation" par les dividendes

    if option_type == "call":
        return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
    return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)


def bs_greeks(S, K, T, r, q, sigma, option_type="call"):
    """
    Greeks Black-Scholes d'un call ou d'un put européen.

    Les unités suivent les conventions des desks :
        delta : variation du prix pour +1 de spot
        gamma : variation du delta pour +1 de spot
        vega  : variation du prix pour +1 point de vol (20 % -> 21 %)
        theta : variation du prix pour 1 jour qui passe (année de 365 jours)
        rho   : variation du prix pour +1 point de taux (3 % -> 4 %)
    """
    _check_option_type(option_type)
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    df_r = np.exp(-r * T)
    df_q = np.exp(-q * T)
    pdf_d1 = norm.pdf(d1)  # densité de la loi normale en d1

    # Gamma et vega sont identiques pour le call et le put
    gamma = df_q * pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * df_q * pdf_d1 * np.sqrt(T)

    # Terme commun du theta : l'érosion liée à la volatilité
    theta_vol = -S * df_q * pdf_d1 * sigma / (2 * np.sqrt(T))

    if option_type == "call":
        delta = df_q * norm.cdf(d1)
        theta = theta_vol - r * K * df_r * norm.cdf(d2) + q * S * df_q * norm.cdf(d1)
        rho = K * T * df_r * norm.cdf(d2)
    else:
        delta = df_q * (norm.cdf(d1) - 1)
        theta = theta_vol + r * K * df_r * norm.cdf(-d2) - q * S * df_q * norm.cdf(-d1)
        rho = -K * T * df_r * norm.cdf(-d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega / 100,   # par point de vol
        "theta": theta / 365,  # par jour
        "rho": rho / 100,     # par point de taux
    }
