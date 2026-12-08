"""
Puts à barrière "down-and-in" : formules fermées.

Un put down-and-in n'existe que si le sous-jacent passe sous la barrière H.
Si la barrière n'est jamais touchée, il expire sans valeur.
C'est l'option que l'investisseur VEND dans une reverse convertible à barrière.

Deux façons d'observer la barrière :
  - européenne : on regarde seulement le niveau à maturité (S_T < H ?) ;
  - continue / quotidienne : on regarde tout le chemin (min(S_t) < H ?).
    Une barrière observée tout le temps est plus souvent touchée, donc le put vaut plus cher.
"""

import numpy as np
from scipy.stats import norm

from pricer.black_scholes import bs_price

# Constante de Broadie-Glasserman-Kou (1997) pour corriger une barrière observée
# de façon discrète (ex : chaque jour) quand on utilise la formule continue.
BGK_BETA = 0.5826


def european_down_and_in_put(S, K, H, T, r, q, sigma):
    """
    Put down-and-in avec barrière observée à maturité seulement.

    Payoff : (K - S_T) si S_T < H, sinon 0.
    Décomposition (pour H < K) :
        (K - S_T) × 1{S_T < H} = (H - S_T)⁺ + (K - H) × 1{S_T < H}
        = un put de strike H + (K - H) puts digitaux de strike H
    """
    if H >= K:
        # Le put ne paie que si S_T < K <= H : la barrière est alors forcément franchie
        return bs_price(S, K, T, r, q, sigma, "put")

    d2_H = (np.log(S / H) + (r - q - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    put_digital = np.exp(-r * T) * norm.cdf(-d2_H)  # vaut 1 si S_T < H, sinon 0
    return bs_price(S, H, T, r, q, sigma, "put") + (K - H) * put_digital


def down_and_in_put(S, K, H, T, r, q, sigma, monitoring_dt=None):
    """
    Put down-and-in avec barrière observée en continu.
    Formule de Reiner & Rubinstein (1991), présentée dans Hull ("Exotic Options").

    monitoring_dt : si la barrière n'est observée qu'à intervalles réguliers
    (1/252 = chaque jour de bourse), on applique la correction de
    Broadie-Glasserman-Kou : on décale la barrière vers le bas de exp(-0.5826 σ √dt).
    """
    if monitoring_dt is not None:
        H = H * np.exp(-BGK_BETA * sigma * np.sqrt(monitoring_dt))

    if H >= S or H >= K:
        # Barrière déjà touchée, ou au-dessus du strike : c'est un put classique
        return bs_price(S, K, T, r, q, sigma, "put")

    vol_T = sigma * np.sqrt(T)
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    x1 = np.log(S / H) / vol_T + lam * vol_T
    y = np.log(H**2 / (S * K)) / vol_T + lam * vol_T
    y1 = np.log(H / S) / vol_T + lam * vol_T
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)

    return (
        -S * df_q * norm.cdf(-x1)
        + K * df_r * norm.cdf(-x1 + vol_T)
        + S * df_q * (H / S) ** (2 * lam) * (norm.cdf(y) - norm.cdf(y1))
        - K * df_r * (H / S) ** (2 * lam - 2) * (norm.cdf(y - vol_T) - norm.cdf(y1 - vol_T))
    )
