"""
Paniers de 1 à 3 actions : worst-of, best-of et panier pondéré.

Performance de chaque action : Pᵢ = Sᵢ / Sᵢ₀. Performance du panier :
    - worst-of : la plus mauvaise, min(Pᵢ) (format le plus vendu, coupons plus élevés) ;
    - best-of  : la meilleure, max(Pᵢ) ;
    - pondéré  : Σ wᵢ Pᵢ, poids positifs qui somment à 1 (équipondéré par défaut).
Avec une seule action, la performance du panier est celle de l'action.

Modèle : chaque action suit son propre GBM (spot, vol, dividende), avec des chocs corrélés.
On tire des normales indépendantes Z, puis Z_corr = Z Lᵀ, où L est la décomposition de
Cholesky de la matrice de corrélation (C = L Lᵀ) : les Z_corr ont bien la corrélation C.

Les tirages sont rangés (trajectoires, dates, actions) : avec une seule action, ce sont
exactement les mêmes nombres, dans le même ordre, que pour le produit sur une action.
"""

from dataclasses import dataclass, field, replace

import numpy as np

TYPES_PANIER = ("worst-of", "best-of", "pondere")
NB_ACTIONS_MAX = 3


def cholesky_correlation(correlation):
    """
    Décomposition de Cholesky L (triangulaire inférieure) d'une matrice de corrélation.
    Refuse une matrice mal formée ou qui n'est pas définie positive, avec un message clair.
    """
    c = np.asarray(correlation, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("la matrice de corrélation doit être carrée")
    if not np.allclose(c, c.T):
        raise ValueError("la matrice de corrélation doit être symétrique (ρ entre A et B = ρ entre B et A)")
    if not np.allclose(np.diag(c), 1.0):
        raise ValueError("la diagonale de la matrice de corrélation doit valoir 1")
    if np.any(np.abs(c) > 1 + 1e-12):
        raise ValueError("les corrélations doivent être entre -1 et 1")
    try:
        return np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        pass
    # Cas limite accepté : matrice semi-définie positive (ex. ρ = 1 entre deux actions, qui bougent alors
    # exactement ensemble). Cholesky « à la main », un pivot nul donnant une colonne nulle.
    if np.linalg.eigvalsh(c).min() < -1e-10:
        raise ValueError(
            "La matrice de corrélation n'est pas définie positive : ces corrélations sont incohérentes entre "
            "elles (ex. A très corrélée à B et à C, mais B et C décorrélées). Rapprochez-les."
        )
    n = len(c)
    L = np.zeros((n, n))
    for j in range(n):
        pivot = c[j, j] - L[j, :j] @ L[j, :j]
        L[j, j] = np.sqrt(max(pivot, 0.0))
        for i in range(j + 1, n):
            L[i, j] = (c[i, j] - L[i, :j] @ L[j, :j]) / L[j, j] if L[j, j] > 1e-12 else 0.0
    return L


@dataclass
class BasketMarket:
    """
    Données de marché d'un panier. Le taux et le spread sont communs (v1 : toutes les actions
    sont dans la devise du produit). `facteurs` multiplie les cours futurs de chaque action
    (1.01 = +1 %) : sert au delta par action, en gardant les mêmes tirages.
    """

    spots: tuple
    vols: tuple
    div_yields: tuple
    correlation: tuple  # matrice n × n
    rate: float
    funding_spread: float = 0.0
    kind: str = "worst-of"
    weights: tuple | None = None
    names: tuple | None = None
    facteurs: tuple | None = None
    cholesky: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        n = len(self.spots)
        if not 1 <= n <= NB_ACTIONS_MAX:
            raise ValueError(f"un panier contient de 1 à {NB_ACTIONS_MAX} actions")
        if len(self.vols) != n or len(self.div_yields) != n:
            raise ValueError("il faut un spot, une vol et un dividende par action")
        if self.kind not in TYPES_PANIER:
            raise ValueError(f"type de panier inconnu : {self.kind!r} (worst-of, best-of ou pondere)")
        if self.weights is None:
            self.weights = tuple([1 / n] * n)
        poids = np.asarray(self.weights, dtype=float)
        if len(poids) != n or np.any(poids < 0) or not np.isclose(poids.sum(), 1.0):
            raise ValueError("les poids doivent être positifs et sommer à 100 %")
        if self.facteurs is None:
            self.facteurs = tuple([1.0] * n)
        self.cholesky = cholesky_correlation(self.correlation)
        if self.cholesky.shape[0] != n:
            raise ValueError("la matrice de corrélation doit avoir une ligne par action")

    @property
    def n_assets(self):
        return len(self.spots)

    # Pour les formules qui ont besoin d'« une » vol (aucune ici) : on évite les confusions
    @property
    def vol(self):
        raise AttributeError("un panier n'a pas une vol unique : utiliser vols")

    def combine(self, perfs):
        """Performance du panier à partir des performances des actions (dernier axe = actions)."""
        perfs = np.asarray(perfs)
        if self.kind == "worst-of":
            return perfs.min(axis=-1)
        if self.kind == "best-of":
            return perfs.max(axis=-1)
        return perfs @ np.asarray(self.weights, dtype=float)

    # ------------------------------------------------------------------
    # Variantes pour les greeks (mêmes tirages, un paramètre décalé)
    # ------------------------------------------------------------------
    def avec_facteur(self, i, facteur):
        f = list(self.facteurs)
        f[i] = facteur
        return replace(self, facteurs=tuple(f))

    def avec_vol(self, i, decalage):
        v = list(self.vols)
        v[i] += decalage
        return replace(self, vols=tuple(v))

    def avec_correlations_decalees(self, decalage):
        """Toutes les corrélations (hors diagonale) décalées, plafonnées à ±0,99."""
        c = np.array(self.correlation, dtype=float)
        hors_diag = ~np.eye(len(c), dtype=bool)
        c[hors_diag] = np.clip(c[hors_diag] + decalage, -0.99, 0.99)
        return replace(self, correlation=tuple(map(tuple, c)))

    def correlation_moyenne(self):
        c = np.asarray(self.correlation, dtype=float)
        n = len(c)
        return float((c.sum() - n) / (n * (n - 1))) if n > 1 else 1.0


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
def _chocs_correles(rng, forme, market: BasketMarket):
    """Normales corrélées de forme (..., n_actions) : Z Lᵀ."""
    Z = rng.standard_normal(forme + (market.n_assets,))
    return Z @ market.cholesky.T


def simulate_basket_on_grid(market: BasketMarket, times, n_paths, seed=None):
    """
    Cours de chaque action (en multiples du cours initial) sur une grille de dates quelconque.
    Renvoie un tableau (n_paths, len(times), n_actions), facteurs appliqués (delta).
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=float)
    if np.any(np.diff(np.concatenate([[0.0], times])) <= 0):
        raise ValueError("les dates de la grille doivent être strictement croissantes et > 0")
    dts = np.diff(np.concatenate([[0.0], times]))[:, None]  # (dates, 1)
    vols = np.asarray(market.vols, dtype=float)
    divs = np.asarray(market.div_yields, dtype=float)
    Z = _chocs_correles(rng, (n_paths, len(times)), market)
    log_rendements = (market.rate - divs - 0.5 * vols**2) * dts + vols * np.sqrt(dts) * Z
    return np.exp(np.cumsum(log_rendements, axis=1)) * np.asarray(market.facteurs)


def simulate_basket_daily(market: BasketMarket, jours_par_periode, n_paths, seed=None, dt=1 / 252,
                          batch_size=20_000):
    """
    Simulation quotidienne, par paquets (la mémoire reste faible même pour 3 actions sur 10 ans).
    On ne garde que :
        fins    : cours de chaque action en fin de chaque période (n_paths, n_périodes, n_actions) ;
        plus_bas : plus bas de la performance DU PANIER sur tous les jours (n_paths,).
    Pour un worst-of, c'est chaque jour la plus mauvaise des actions.
    """
    rng = np.random.default_rng(seed)
    vols = np.asarray(market.vols, dtype=float)
    divs = np.asarray(market.div_yields, dtype=float)
    facteurs = np.asarray(market.facteurs, dtype=float)
    derive = (market.rate - divs - 0.5 * vols**2) * dt
    choc = vols * np.sqrt(dt)
    n_periodes = len(jours_par_periode)
    fins = np.empty((n_paths, n_periodes, market.n_assets))
    plus_bas = np.empty(n_paths)
    for debut in range(0, n_paths, batch_size):
        fin = min(debut + batch_size, n_paths)
        log_perf = np.zeros((fin - debut, market.n_assets))
        minimum = np.ones(fin - debut)  # au strike, la performance du panier vaut 1
        for i, n_jours in enumerate(jours_par_periode):
            chemin = log_perf[:, None, :] + np.cumsum(
                derive + choc * _chocs_correles(rng, (fin - debut, n_jours), market), axis=1)
            minimum = np.minimum(minimum, _plus_bas_du_panier(market, chemin, facteurs))
            log_perf = chemin[:, -1, :]
            fins[debut:fin, i, :] = np.exp(log_perf) * facteurs
        plus_bas[debut:fin] = minimum
    return fins, plus_bas


def _plus_bas_du_panier(market: BasketMarket, log_chemin, facteurs):
    """
    Plus bas, sur les jours de la période, de la performance du panier (log_chemin : log-cours,
    forme (paquet, jours, actions)). Worst-of et best-of : min et max se calculent sur les log
    (l'exponentielle est croissante), ce qui évite une exponentielle par jour et par action.
    """
    log_f = np.log(facteurs)
    if market.kind == "worst-of":
        return np.exp((log_chemin + log_f).min(axis=(1, 2)))
    if market.kind == "best-of":
        return np.exp((log_chemin + log_f).max(axis=2).min(axis=1))
    return market.combine(np.exp(log_chemin) * facteurs).min(axis=1)


# ----------------------------------------------------------------------
# Greeks d'un produit sur panier (bump & reprice, mêmes tirages)
# ----------------------------------------------------------------------
def greeks_panier(prix, market: BasketMarket):
    """
    prix : fonction BasketMarket -> prix (mêmes tirages à chaque appel : seed fixe).
    Renvoie delta et vega PAR ACTION, et la sensibilité à la corrélation :
        delta_i : variation du prix pour +1 % sur l'action i (ses cours futurs) ;
        vega_i  : variation du prix pour +1 point de vol de l'action i ;
        correlation : variation du prix si toutes les corrélations montent de 10 points.
    """
    p0 = prix(market)
    deltas, vegas = [], []
    for i in range(market.n_assets):
        f = market.facteurs[i]
        deltas.append((prix(market.avec_facteur(i, f * 1.01)) - prix(market.avec_facteur(i, f * 0.99))) / 2)
        vegas.append((prix(market.avec_vol(i, 0.01)) - prix(market.avec_vol(i, -0.01))) / 2)
    sensibilite = None
    if market.n_assets > 1:
        try:
            sensibilite = prix(market.avec_correlations_decalees(0.10)) - p0
        except ValueError:  # matrice décalée non définie positive
            sensibilite = None
    return {"prix": p0, "delta": deltas, "vega": vegas, "correlation": sensibilite}
