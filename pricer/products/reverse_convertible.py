"""
Reverse convertible à barrière (Barrier Reverse Convertible, BRC).

Fonctionnement, pour un nominal de 100 :
  - l'investisseur reçoit un coupon élevé, versé QUOI QU'IL ARRIVE ;
  - à maturité :
      * si la barrière (ex : 60 % du spot initial) n'a jamais été touchée,
        il récupère 100 ;
      * si elle a été touchée ET que le sous-jacent finit sous son niveau initial,
        il récupère 100 × S_T / S0 : il subit toute la baisse, comme s'il avait
        acheté l'action.

Décomposition (= comment la banque fabrique le produit) :
    BRC = zéro-coupon + coupons - (nominal / S0) puts down-and-in (strike S0, barrière H)

L'investisseur VEND un put à la banque. La prime de ce put finance le coupon élevé :
plus la vol est haute, plus le put est cher, plus le coupon est élevé.
C'est l'inverse de la note à capital garanti, où l'investisseur ACHÈTE des options.
"""

from dataclasses import dataclass

import numpy as np

from pricer.barriers import down_and_in_put, european_down_and_in_put
from pricer.basket import BasketMarket, simulate_basket_daily
from pricer.market import Market
from pricer.monte_carlo import simulate_gbm

TRADING_DAYS = 252  # jours de bourse par an, pour la barrière quotidienne


@dataclass
class BarrierReverseConvertible:
    maturity: float  # maturité en années
    coupon: float = 0.08  # coupon annuel (0.08 = 8 % par an), garanti
    barrier: float = 0.60  # barrière en % du spot initial
    barrier_type: str = "daily"  # "daily" (observée chaque jour) ou "european" (à maturité)
    coupon_frequency: int = 4  # nombre de coupons par an (4 = trimestriel)
    notional: float = 100.0
    n_paths: int = 100_000  # Monte Carlo du put sur panier (une action seule : formule fermée)
    seed: int | None = 0  # seed fixe : prix reproductible, greeks par bump sans bruit

    def __post_init__(self):
        """Vérifications faites automatiquement à la création du produit."""
        if self.barrier_type not in ("daily", "european"):
            raise ValueError("barrier_type doit être 'daily' ou 'european'")
        n = self.maturity * self.coupon_frequency
        if abs(n - round(n)) > 1e-9:
            raise ValueError("maturité × fréquence des coupons doit être un nombre entier")

    # ------------------------------------------------------------------
    # Échéancier
    # ------------------------------------------------------------------
    def coupon_dates(self):
        """Dates de paiement des coupons, en années (ex : 0.25, 0.5, 0.75, 1.0)."""
        n = round(self.maturity * self.coupon_frequency)
        return np.arange(1, n + 1) / self.coupon_frequency

    def n_steps(self):
        """Nombre de pas de simulation : 1 par jour de bourse si la barrière est quotidienne."""
        if self.barrier_type == "european":
            return 1
        return max(1, round(TRADING_DAYS * self.maturity))

    # ------------------------------------------------------------------
    # Pricing par décomposition
    # ------------------------------------------------------------------
    def zero_coupon_value(self, market: Market):
        """Remboursement du nominal, actualisé au taux de financement de l'émetteur."""
        return self.notional * np.exp(-(market.rate + market.funding_spread) * self.maturity)

    def annuity(self, market: Market):
        """Valeur des coupons pour un coupon de 100 % par an (sert à calculer le coupon au pair)."""
        dates = self.coupon_dates()
        df = np.exp(-(market.rate + market.funding_spread) * dates)
        return np.sum(self.notional / self.coupon_frequency * df)

    def coupons_value(self, market: Market):
        return self.coupon * self.annuity(market)

    def put_value(self, market: Market):
        """
        Valeur du put down-and-in vendu par l'investisseur, pour tout le nominal.
        Panier : Monte Carlo sur la performance du panier (pas de formule fermée).
        """
        if isinstance(market, BasketMarket):
            perf_T, touchee = self._simulate(market, self.n_paths, self.seed)
            perte = self.notional - self.redemption(perf_T, touchee, 1.0)
            return np.exp(-market.rate * self.maturity) * perte.mean()
        S0 = market.spot
        K, H = S0, self.barrier * S0
        params = (self.maturity, market.rate, market.div_yield, market.vol)

        if self.barrier_type == "european":
            valeur = european_down_and_in_put(S0, K, H, *params)
        else:
            dt = self.maturity / self.n_steps()
            valeur = down_and_in_put(S0, K, H, *params, monitoring_dt=dt)
        return self.notional / S0 * valeur

    def price(self, market: Market):
        """Prix = zéro-coupon + coupons - put down-and-in."""
        return self.zero_coupon_value(market) + self.coupons_value(market) - self.put_value(market)

    # ------------------------------------------------------------------
    # Monte Carlo
    # ------------------------------------------------------------------
    def redemption(self, S_T, knocked_in, S0):
        """Remboursement à maturité (hors coupons) pour chaque trajectoire."""
        perte = np.where(knocked_in, np.maximum(1 - S_T / S0, 0.0), 0.0)
        return self.notional * (1 - perte)

    def _simulate(self, market: Market, n_paths, seed, batch_size=20_000):
        """
        Simule les trajectoires et renvoie (S_T, barrière_touchée) pour chacune.

        On simule par paquets de 20 000 trajectoires : avec 252 pas par an,
        tout simuler d'un coup prendrait plusieurs Go de mémoire.
        On ne garde que ce dont on a besoin : le niveau final et si la barrière a été touchée.
        """
        if isinstance(market, BasketMarket):
            # Panier : performance du panier en fin de vie et plus bas de la performance du panier
            # (worst-of : chaque jour, la plus mauvaise des actions). Niveaux en multiples du départ.
            fins, plus_bas = simulate_basket_daily(market, [self.n_steps()], n_paths, seed,
                                                   dt=self.maturity / self.n_steps(), batch_size=batch_size)
            return market.combine(fins[:, -1, :]), plus_bas < self.barrier
        rng = np.random.default_rng(seed)
        H = self.barrier * market.spot
        S_T_list, knocked_list = [], []

        for debut in range(0, n_paths, batch_size):
            n = min(batch_size, n_paths - debut)
            paths = simulate_gbm(market.spot, market.rate, market.div_yield, market.vol,
                                 self.maturity, self.n_steps(), n, seed=rng)
            S_T_list.append(paths[:, -1])
            knocked_list.append(paths.min(axis=1) < H)  # le plus bas du chemin est-il sous H ?

        return np.concatenate(S_T_list), np.concatenate(knocked_list)

    def price_mc(self, market: Market, n_paths=200_000, seed=None):
        """
        Prix Monte Carlo. Renvoie (prix, erreur_standard).

        Les coupons et le nominal sont certains (hors défaut de l'émetteur),
        on garde leur valeur exacte. On simule seulement la perte liée au put.
        """
        S_T, knocked_in = self._simulate(market, n_paths, seed)
        S0 = 1.0 if isinstance(market, BasketMarket) else market.spot  # panier : en performance
        perte = self.notional - self.redemption(S_T, knocked_in, S0)
        perte_actualisee = np.exp(-market.rate * self.maturity) * perte

        prix = self.zero_coupon_value(market) + self.coupons_value(market) - perte_actualisee.mean()
        erreur_standard = perte_actualisee.std(ddof=1) / np.sqrt(n_paths)
        return prix, erreur_standard

    def risk_stats(self, market: Market, n_paths=200_000, seed=None):
        """
        Statistiques de risque pour l'investisseur.
        Attention : ce sont des probabilités RISQUE-NEUTRES, pas des probabilités réelles.
        """
        S_T, knocked_in = self._simulate(market, n_paths, seed)
        S0 = 1.0 if isinstance(market, BasketMarket) else market.spot
        remboursement = self.redemption(S_T, knocked_in, S0)
        en_perte = remboursement < self.notional
        return {
            "proba_barriere_touchee": knocked_in.mean(),
            "proba_perte_en_capital": en_perte.mean(),
            "remboursement_moyen_si_perte": remboursement[en_perte].mean() if en_perte.any() else np.nan,
        }

    # ------------------------------------------------------------------
    # Structuration : coupon au pair
    # ------------------------------------------------------------------
    def fair_coupon(self, market: Market, margin=0.0):
        """
        Coupon annuel qui fait valoir le produit exactement nominal × (1 - marge).

            zéro-coupon + coupon × annuité - put = nominal × (1 - marge)
            => coupon = (nominal × (1 - marge) - zéro-coupon + put) / annuité
        """
        cible = self.notional * (1 - margin)
        return (cible - self.zero_coupon_value(market) + self.put_value(market)) / self.annuity(market)
