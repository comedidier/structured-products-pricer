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

Coupons (optionnels), sur un échéancier de `coupon_frequency` dates par an
(tᵢ = i / fréquence, la dernière à maturité). Taux annuels : un coupon de
période vaut nominal × taux / fréquence.
  4. coupons garantis : les `n_guaranteed` premiers, versés quoi qu'il arrive.
     Flux certains, actualisés à r + spread comme le zéro-coupon ;
  5. coupons conditionnels (type Phoenix) aux dates suivantes : versés si
     S(tᵢ) >= barrière × S0. Sans mémoire, chacun est un call digital
     (formule fermée) ; avec mémoire, les coupons manqués sont rattrapés au
     prochain coupon versé : le flux dépend du chemin, d'où un Monte Carlo.
     Comme la jambe optionnelle, ils sont actualisés à r.
Les coupons consomment du budget : on résout soit la participation (coupons
fixés), soit le taux du coupon conditionnel (participation fixée).
"""

from dataclasses import dataclass

import numpy as np

from scipy.stats import norm

from pricer.black_scholes import bs_price
from pricer.basket import BasketMarket, simulate_basket_on_grid
from pricer.market import Market
from pricer.monte_carlo import simulate_gbm


@dataclass
class CapitalProtectedNote:
    maturity: float  # maturité en années
    participation: float = 1.0  # 1.0 = 100 % de la hausse
    protection: float = 1.0  # 1.0 = capital garanti à 100 %
    cap: float | None = None  # hausse max prise en compte (0.30 = +30 %) ; None = pas de cap
    notional: float = 100.0
    coupon_frequency: int = 1  # dates de coupon par an : 1, 2 ou 4
    guaranteed_coupon: float = 0.0  # taux annuel du coupon garanti (0.02 = 2 % par an)
    n_guaranteed: int = 0  # nombre de coupons garantis : les N premiers de l'échéancier
    conditional_coupon: float = 0.0  # taux annuel du coupon conditionnel ; 0 = pas de coupon conditionnel
    coupon_barrier: float = 0.8  # barrière du coupon conditionnel, en % du niveau initial
    memory: bool = False  # effet mémoire sur le coupon conditionnel
    n_paths: int = 100_000  # Monte Carlo du coupon à mémoire
    seed: int | None = 0  # seed fixe : prix reproductible (et greeks par bump sans bruit)

    def __post_init__(self):
        a_des_coupons = self.n_guaranteed > 0 or self.conditional_coupon > 0
        if a_des_coupons and self.coupon_frequency not in (1, 2, 4):
            raise ValueError("fréquence des coupons : 1 (annuel), 2 (semestriel) ou 4 (trimestriel)")
        if a_des_coupons and abs(self.maturity * self.coupon_frequency
                                 - round(self.maturity * self.coupon_frequency)) > 1e-9:
            raise ValueError("la maturité doit tomber sur une date de coupon")
        if not 0 <= self.n_guaranteed <= len(self.coupon_dates()):
            raise ValueError(f"nombre de coupons garantis entre 0 et {len(self.coupon_dates())} "
                             f"(nombre de dates de coupon)")
        if self.guaranteed_coupon < 0 or self.conditional_coupon < 0:
            raise ValueError("les taux de coupon doivent être positifs")
        if self.coupon_barrier <= 0:
            raise ValueError("la barrière du coupon conditionnel doit être positive")

    # ------------------------------------------------------------------
    # Échéancier des coupons
    # ------------------------------------------------------------------
    def coupon_dates(self):
        """Dates de coupon en années (ex. 1, 2, ..., 5 en annuel) ; vide si fréquence nulle."""
        n = round(self.maturity * self.coupon_frequency) if self.coupon_frequency else 0
        return np.arange(1, n + 1) / self.coupon_frequency if n else np.array([])

    def conditional_dates(self):
        """Dates des coupons conditionnels : celles qui suivent les coupons garantis."""
        return self.coupon_dates()[self.n_guaranteed:]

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
        """
        Valeur de la jambe optionnelle pour une participation de 100 %.
        Panier : Monte Carlo sur la performance du panier à maturité (formule fermée : action seule).
        """
        if isinstance(market, BasketMarket):
            perf_T = market.combine(simulate_basket_on_grid(market, [self.maturity], self.n_paths, self.seed)[:, -1, :])
            hausse = np.maximum(perf_T - 1, 0.0)
            if self.cap is not None:
                hausse = np.minimum(hausse, self.cap)
            return self.notional * np.exp(-market.rate * self.maturity) * hausse.mean()
        S0 = market.spot
        params = (self.maturity, market.rate, market.div_yield, market.vol)

        valeur = bs_price(S0, S0, *params, "call")  # call à la monnaie
        if self.cap is not None:
            valeur -= bs_price(S0, S0 * (1 + self.cap), *params, "call")  # call vendu au cap

        # On achète nominal / S0 options pour être exposé sur tout le nominal
        return self.notional / S0 * valeur

    def guaranteed_coupons_value(self, market: Market):
        """Coupons garantis : flux certains, actualisés au taux de financement (r + spread)."""
        if self.n_guaranteed == 0 or self.guaranteed_coupon == 0:
            return 0.0
        t = self.coupon_dates()[:self.n_guaranteed]
        funding_rate = market.rate + market.funding_spread
        return self.notional * self.guaranteed_coupon / self.coupon_frequency * np.exp(-funding_rate * t).sum()

    def conditional_value_per_rate(self, market: Market):
        """
        Valeur des coupons conditionnels pour un taux annuel de 100 % (la valeur est proportionnelle
        au taux : prix = taux × cette valeur). Sans mémoire : formule fermée ; avec : Monte Carlo.
        """
        t = self.conditional_dates()
        if len(t) == 0:
            return 0.0
        if self.memory or isinstance(market, BasketMarket):  # panier : pas de formule fermée
            return self.conditional_coupons_mc(market, coupon=1.0)[0]
        # Call digital : versé si S(t) >= B × S0, probabilité risque-neutre N(d2)
        d2 = (np.log(1 / self.coupon_barrier) + (market.rate - market.div_yield - market.vol ** 2 / 2) * t) \
            / (market.vol * np.sqrt(t))
        return self.notional / self.coupon_frequency * (np.exp(-market.rate * t) * norm.cdf(d2)).sum()

    def conditional_coupons_value(self, market: Market):
        """Valeur des coupons conditionnels (actualisés à r, comme la jambe optionnelle)."""
        if self.conditional_coupon == 0:
            return 0.0
        return self.conditional_coupon * self.conditional_value_per_rate(market)

    def conditional_coupons_mc(self, market: Market, coupon=None, n_paths=None, seed="defaut"):
        """
        Monte Carlo des coupons conditionnels, aux dates de coupon. Renvoie (valeur, erreur_standard).
        Avec mémoire, un coupon versé rattrape les coupons conditionnels manqués depuis le dernier versé.
        """
        coupon = self.conditional_coupon if coupon is None else coupon
        n_paths = n_paths or self.n_paths
        seed = self.seed if seed == "defaut" else seed
        dates = self.coupon_dates()
        if len(dates) == 0 or self.n_guaranteed == len(dates):
            return 0.0, 0.0
        if isinstance(market, BasketMarket):  # performance du panier à chaque date de coupon
            niveaux = market.combine(simulate_basket_on_grid(market, dates, n_paths, seed))[:, self.n_guaranteed:]
        else:
            trajectoires = simulate_gbm(market.spot, market.rate, market.div_yield, market.vol,
                                        dates[-1], n_steps=len(dates), n_paths=n_paths, seed=seed)
            niveaux = trajectoires[:, 1 + self.n_guaranteed:] / market.spot  # aux dates conditionnelles
        t = self.conditional_dates()
        coupon_periode = self.notional * coupon / self.coupon_frequency
        flux_actualises = np.zeros(n_paths)
        en_attente = np.zeros(n_paths)  # coupons manqués (mémoire)
        for i in range(len(t)):
            au_dessus = niveaux[:, i] >= self.coupon_barrier
            en_attente += 1
            verses = np.where(au_dessus, en_attente if self.memory else 1.0, 0.0)
            flux_actualises += verses * coupon_periode * np.exp(-market.rate * t[i])
            en_attente = np.where(au_dessus | (not self.memory), 0.0, en_attente)
        return flux_actualises.mean(), flux_actualises.std(ddof=1) / np.sqrt(n_paths)

    def coupons_value(self, market: Market):
        """Valeur de tous les coupons (garantis + conditionnels)."""
        return self.guaranteed_coupons_value(market) + self.conditional_coupons_value(market)

    def price(self, market: Market):
        """Prix de la note = zéro-coupon + coupons + participation × options."""
        return (self.zero_coupon_value(market) + self.coupons_value(market)
                + self.participation * self.option_value_per_participation(market))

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

        prix = self.zero_coupon_value(market) + self.coupons_value(market) + actualisee.mean()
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
        budget -= self.coupons_value(market)  # les coupons consomment du budget
        if budget <= 0:
            raise ValueError("Les coupons coûtent plus que le budget disponible : baissez leur taux "
                             "ou leur nombre (la participation au pair serait négative).")
        return budget / self.option_value_per_participation(market)

    def fair_conditional_coupon(self, market: Market, margin=0.0):
        """
        Taux annuel du coupon conditionnel qui fait valoir la note nominal × (1 - marge),
        à participation fixée :
            budget = nominal × (1 - marge) - zéro-coupon - coupons garantis - participation × options
            taux   = budget / valeur des coupons conditionnels pour un taux de 100 %
        """
        if len(self.conditional_dates()) == 0:
            raise ValueError("Pas de date de coupon conditionnel : tous les coupons sont garantis.")
        budget = (self.notional * (1 - margin) - self.zero_coupon_value(market)
                  - self.guaranteed_coupons_value(market)
                  - self.participation * self.option_value_per_participation(market))
        if budget <= 0:
            raise ValueError("Pas de budget pour un coupon conditionnel : baissez la participation "
                             "ou les coupons garantis.")
        return budget / self.conditional_value_per_rate(market)
