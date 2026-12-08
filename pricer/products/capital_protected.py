"""
Note à capital garanti (capital protected note).

Fonctionnement, pour un nominal de 100 :
  - à maturité, l'investisseur récupère au minimum protection × 100
    (protection = 100 % : il ne peut pas perdre d'argent, hors défaut de l'émetteur) ;
  - en plus, il touche participation × la hausse du sous-jacent,
    éventuellement plafonnée par un cap.

Payoff à maturité :
    nominal × [ protection + participation × min( max(S_T / S0 - 1, 0), cap ) ]

Décomposition (= comment la banque fabrique le produit) :
  1. un zéro-coupon qui rembourse protection × nominal à maturité ;
  2. participation × (nominal / S0) calls de strike S0 ;
  3. s'il y a un cap : moins autant de calls de strike S0 × (1 + cap).
     Les points 2 et 3 forment un "call spread".

Point clé : le zéro-coupon est actualisé au taux de financement de l'émetteur
(r + spread). La banque emprunte l'argent de l'investisseur et paie son propre
coût de crédit. Plus ce taux est élevé, moins le zéro-coupon coûte cher,
et plus il reste de budget pour acheter des options.
"""

from dataclasses import dataclass

import numpy as np

from pricer.black_scholes import bs_price
from pricer.market import Market
from pricer.monte_carlo import simulate_gbm


@dataclass
class CapitalProtectedNote:
    maturity: float  # maturité en années
    participation: float = 1.0  # 1.0 = 100 % de la hausse
    protection: float = 1.0  # 1.0 = capital garanti à 100 %
    cap: float | None = None  # hausse max prise en compte (0.30 = +30 %) ; None = pas de cap
    notional: float = 100.0

    # ------------------------------------------------------------------
    # Payoff
    # ------------------------------------------------------------------
    def payoff(self, S_T, S0):
        """Ce que reçoit l'investisseur à maturité, pour un ou plusieurs S_T."""
        performance = S_T / S0 - 1
        hausse = np.maximum(performance, 0.0)  # on ne garde que la hausse
        if self.cap is not None:
            hausse = np.minimum(hausse, self.cap)  # plafonnée par le cap
        return self.notional * (self.protection + self.participation * hausse)

    # ------------------------------------------------------------------
    # Pricing par décomposition (formules fermées)
    # ------------------------------------------------------------------
    def zero_coupon_value(self, market: Market):
        """Valeur de la jambe garantie, actualisée au taux de financement de l'émetteur."""
        funding_rate = market.rate + market.funding_spread
        return self.notional * self.protection * np.exp(-funding_rate * self.maturity)

    def option_value_per_participation(self, market: Market):
        """Valeur de la jambe optionnelle pour une participation de 100 %."""
        S0 = market.spot
        params = (self.maturity, market.rate, market.div_yield, market.vol)

        valeur = bs_price(S0, S0, *params, "call")  # call à la monnaie
        if self.cap is not None:
            valeur -= bs_price(S0, S0 * (1 + self.cap), *params, "call")  # call vendu au cap

        # On achète nominal / S0 options pour être exposé sur tout le nominal
        return self.notional / S0 * valeur

    def price(self, market: Market):
        """Prix de la note = zéro-coupon + participation × options."""
        return self.zero_coupon_value(market) + self.participation * self.option_value_per_participation(market)

    # ------------------------------------------------------------------
    # Pricing Monte Carlo (pour vérifier la décomposition)
    # ------------------------------------------------------------------
    def price_mc(self, market: Market, n_paths=200_000, seed=None):
        """
        Prix Monte Carlo. Renvoie (prix, erreur_standard).

        La jambe garantie est certaine, on garde sa valeur exacte.
        On simule seulement la jambe optionnelle, actualisée au taux sans risque.
        """
        paths = simulate_gbm(market.spot, market.rate, market.div_yield, market.vol,
                             self.maturity, n_steps=1, n_paths=n_paths, seed=seed)
        S_T = paths[:, -1]

        jambe_option = self.payoff(S_T, market.spot) - self.notional * self.protection
        actualisee = np.exp(-market.rate * self.maturity) * jambe_option

        prix = self.zero_coupon_value(market) + actualisee.mean()
        erreur_standard = actualisee.std(ddof=1) / np.sqrt(n_paths)
        return prix, erreur_standard

    # ------------------------------------------------------------------
    # Structuration : pricing au pair
    # ------------------------------------------------------------------
    def fair_participation(self, market: Market, margin=0.0):
        """
        Participation qui fait valoir la note exactement nominal × (1 - marge).

        C'est le raisonnement d'un structureur :
            budget options = nominal × (1 - marge) - zéro-coupon
            participation  = budget options / prix d'une participation de 100 %
        """
        budget = self.notional * (1 - margin) - self.zero_coupon_value(market)
        if budget <= 0:
            raise ValueError(
                "Le zéro-coupon coûte plus que le nominal : impossible de garantir "
                "ce niveau de capital avec ces taux (cas des taux négatifs)."
            )
        return budget / self.option_value_per_participation(market)
