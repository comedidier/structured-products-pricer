"""
Moteur Monte Carlo : simulation de trajectoires du sous-jacent.

Modèle : mouvement brownien géométrique (GBM) sous la probabilité risque-neutre.
    dS = (r - q) S dt + sigma S dW

Sa solution exacte, qu'on utilise pas à pas :
    S(t + dt) = S(t) * exp((r - q - sigma²/2) dt + sigma * sqrt(dt) * Z),  Z ~ N(0, 1)

Ce moteur servira pour tous les produits qui dépendent du chemin
(autocall, barrières...). Pour l'instant, on le valide sur des options
européennes dont on connaît le prix exact grâce à Black-Scholes.
"""

import numpy as np


def simulate_gbm(S0, r, q, sigma, T, n_steps, n_paths, seed=None):
    """
    Simule n_paths trajectoires du sous-jacent, chacune avec n_steps pas de temps.

    Renvoie un tableau de taille (n_paths, n_steps + 1) :
        - une ligne = une trajectoire
        - la colonne 0 = S0 (aujourd'hui), la dernière colonne = S(T) (maturité)
    """
    # Le seed rend les résultats reproductibles. On peut aussi passer directement
    # un générateur (np.random.Generator) pour simuler par paquets successifs.
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    # Tous les tirages aléatoires d'un coup (beaucoup plus rapide qu'une boucle)
    Z = rng.standard_normal((n_paths, n_steps))

    # Rendements logarithmiques sur chaque pas de temps
    log_returns = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    # On cumule les rendements pour obtenir le chemin, puis on ajoute S0 au début
    log_paths = np.cumsum(log_returns, axis=1)
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return S0 * np.exp(log_paths)


def simulate_gbm_on_grid(S0, r, q, sigma, times, n_paths, seed=None):
    """
    Comme simulate_gbm, mais sur une grille de dates QUELCONQUE (en années, croissantes, > 0).
    Utile quand les pas ne sont pas réguliers : ex. des clôtures quotidiennes pendant
    3 mois (best strike), puis une observation par trimestre.

    Renvoie un tableau (n_paths, len(times) + 1) ; la colonne 0 = S0 (aujourd'hui).
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=float)
    if np.any(np.diff(np.concatenate([[0.0], times])) <= 0):
        raise ValueError("les dates de la grille doivent être strictement croissantes et > 0")
    dts = np.diff(np.concatenate([[0.0], times]))  # durée de chaque pas

    Z = rng.standard_normal((n_paths, len(times)))
    log_returns = (r - q - 0.5 * sigma**2) * dts + sigma * np.sqrt(dts) * Z
    log_paths = np.cumsum(log_returns, axis=1)
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return S0 * np.exp(log_paths)


def mc_european_price(S0, K, T, r, q, sigma, option_type="call", n_paths=100_000, seed=None):
    """
    Prix Monte Carlo d'une option européenne.

    Renvoie (prix, erreur_standard). L'erreur standard mesure la précision :
    le vrai prix a ~95 % de chances d'être dans [prix ± 1.96 * erreur_standard].
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type doit être 'call' ou 'put', pas '{option_type}'")

    # Une option européenne ne dépend que de S(T) : un seul pas de temps suffit
    paths = simulate_gbm(S0, r, q, sigma, T, n_steps=1, n_paths=n_paths, seed=seed)
    S_T = paths[:, -1]

    # Payoff à maturité sur chaque trajectoire
    if option_type == "call":
        payoffs = np.maximum(S_T - K, 0.0)
    else:
        payoffs = np.maximum(K - S_T, 0.0)

    # Prix = moyenne des payoffs actualisée
    discounted = np.exp(-r * T) * payoffs
    price = discounted.mean()
    std_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    return price, std_error
