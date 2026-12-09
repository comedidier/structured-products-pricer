"""
Autocalls : Phoenix (avec effet mémoire) et Athena.

C'est le produit structuré le plus vendu en France. Pour un nominal de 100,
à chaque date d'observation (ex : tous les trimestres), on compare le
sous-jacent à son niveau initial :

  1. Coupon : si perf >= barrière de coupon (ex : 70 %), l'investisseur touche
     un coupon. Avec l'effet MÉMOIRE, il récupère aussi les coupons non versés
     aux dates précédentes.
  2. Rappel anticipé (autocall) : si perf >= barrière de rappel (ex : 100 %),
     le produit s'arrête et l'investisseur récupère 100 (+ le coupon du jour).
     Options : une période de non-rappel (pas de rappel aux N premières dates,
     les coupons restent observés) et une barrière de rappel dégressive (step-down).
  3. À maturité, si le produit n'a jamais été rappelé :
       - perf >= barrière de protection (ex : 60 %) : il récupère 100 ;
       - sinon : il récupère 100 × perf (il subit toute la baisse depuis 100).
     Barrière de protection européenne par défaut : seule la date finale compte.
     Option « airbag » : sous la barrière, la perte se calcule depuis la barrière
     et non depuis 100 : 100 × perf / barrière (fin à 45 %, barrière à 60 % -> 75).
     Le remboursement devient continu : plus de saut à la barrière.
     Barrière de protection quotidienne (protection_barrier_type="daily") : elle est
     activée si UNE clôture depuis le strike passe sous la barrière. À maturité :
       - barrière activée et perf finale < 100 % : 100 × perf ;
       - sinon : 100.
     Une fin à 80 % peut alors faire perdre de l'argent, contrairement au cas européen.

Date de strike dans le futur (« forward start », strike_delay > 0) : tout est en %
du niveau initial, qui sera fixé plus tard. Dans le modèle (GBM), les performances
après le strike ne dépendent pas du niveau au strike : seule l'actualisation change.
L'investisseur paie le nominal à la date de strike.

Best strike (lookback_period > 0) : le niveau initial est le PLUS BAS entre le cours
du jour de strike et les cours observés pendant la période de lookback (clôtures
quotidiennes, mensuelles, ou à des dates choisies : lookback_frequency="custom" et
lookback_dates = délais en années depuis le strike).

Calendrier (calendar_start) : les observations partent d'une date d'ancrage, et non du
strike : ancrage + 1 période, ancrage + 2 périodes... ; maturité = ancrage + durée du
produit. calendar_start est le délai (en années) entre le strike et l'ancrage ; par
défaut, la fin du best strike (le strike lui-même sans best strike). L'application le
calcule avec la règle ancrage = max(dernière date de strike, aujourd'hui + 14 jours),
voir pricer/schedule.py. Conséquence : pendant le best strike, l'investisseur a payé le
nominal sans toucher de coupon ; un best strike plus long peut donc AUGMENTER le coupon
au pair, alors qu'à calendrier identique, il le fait baisser.

Athena (coupon_type="athena") : pas de coupon périodique. Le coupon n'est versé
qu'AU MOMENT DU RAPPEL, multiplié par le nombre de périodes écoulées (effet
« boule de neige ») :
  - rappel à la i-ème date : 100 + i × coupon de la période ;
  - à maturité, si jamais rappelé :
       perf >= barrière de coupon finale : 100 + n × coupon ;
       protection <= perf < barrière finale : 100 ;
       perf < protection : 100 × perf.
Sans période de non-rappel, un Athena est exactement un Phoenix à mémoire dont
la barrière de coupon est égale à la barrière de rappel (voir les tests).

Pas de formule fermée ici : on price par Monte Carlo. Comme tout est observé
à des dates précises, il suffit de simuler le sous-jacent à ces dates-là.

Actualisation : tous les flux (coupons et remboursement) sont payés par
l'émetteur, on les actualise à son taux de financement (r + spread).
La dynamique du sous-jacent reste, elle, au taux sans risque (r - q).
"""

from dataclasses import dataclass, replace

import numpy as np

from pricer.basket import BasketMarket, greeks_panier, simulate_basket_daily, simulate_basket_on_grid
from pricer.market import Market
from pricer.monte_carlo import simulate_gbm, simulate_gbm_on_grid


COUPON_TYPES = ("phoenix", "athena")
LOOKBACK_PAR_AN = {"daily": 252, "monthly": 12}  # observations du best strike par an


@dataclass
class Autocall:
    maturity: float = 5.0  # en années
    coupon: float = 0.08  # coupon annuel (0.08 = 8 % par an)
    observation_frequency: int = 4  # observations par an (4 = trimestriel)
    # Barrière de rappel : un niveau (1.00 = 100 %) ou une liste, un niveau par date
    # d'observation (barrière dégressive, « step-down »). Le niveau de la dernière date
    # n'est pas utilisé : à maturité, il n'y a plus de rappel, seulement la protection.
    autocall_barrier: float | list[float] = 1.00
    coupon_barrier: float = 0.70  # barrière de versement du coupon (Phoenix)
    protection_barrier: float = 0.60  # barrière de protection du capital (à maturité)
    memory: bool = True  # effet mémoire sur les coupons (Phoenix)
    notional: float = 100.0
    no_call_periods: int = 0  # pas de rappel aux N premières dates d'observation
    coupon_type: str = "phoenix"  # "phoenix" (coupon périodique) ou "athena" (coupon au rappel)
    # Athena : barrière du coupon à maturité. None = barrière de rappel de la dernière date.
    final_coupon_barrier: float | None = None
    # Airbag : sous la protection, remboursement de 100 × perf / barrière au lieu de 100 × perf.
    # Réservé à la barrière européenne (la seule disponible pour l'instant).
    airbag: bool = False
    # Observation de la barrière de protection : "european" (à maturité seulement)
    # ou "daily" (chaque clôture depuis le strike)
    protection_barrier_type: str = "european"
    # Date de strike dans le futur : délai en années entre aujourd'hui et le strike (0 = aujourd'hui)
    strike_delay: float = 0.0
    # Best strike : durée de la période de lookback (en années, ex. 0.25 = 3 mois) et fréquence
    lookback_period: float = 0.0
    lookback_frequency: str = "daily"  # "daily" (clôtures quotidiennes), "monthly" ou "custom"
    # Best strike sur dates choisies (lookback_frequency="custom") : délais en années depuis le strike.
    # lookback_period est alors fixé automatiquement à la dernière date.
    lookback_dates: tuple[float, ...] | None = None
    # Délai (en années) entre la date de strike et l'ancrage du calendrier d'observations.
    # None = fin du best strike (lookback_period), c'est-à-dire le strike sans best strike.
    calendar_start: float | None = None

    def __post_init__(self):
        n = self.maturity * self.observation_frequency
        if abs(n - round(n)) > 1e-9:
            raise ValueError("maturité × fréquence d'observation doit être un nombre entier")
        if not np.isscalar(self.autocall_barrier) and len(self.autocall_barrier) != round(n):
            raise ValueError(f"la barrière de rappel doit avoir un niveau par date d'observation "
                             f"({round(n)} dates), pas {len(self.autocall_barrier)}")
        if self.no_call_periods < 0:
            raise ValueError("le nombre de dates de non-rappel doit être positif ou nul")
        if self.protection_barrier_type not in ("european", "daily"):
            raise ValueError("protection_barrier_type doit être 'european' ou 'daily'")
        if self.airbag and self.protection_barrier_type == "daily":
            raise ValueError("l'effet airbag n'est possible qu'avec une barrière de protection européenne "
                             "(observée à maturité) : choisissez l'un ou l'autre")
        if self.protection_barrier_type == "daily" and abs(252 / self.observation_frequency
                                                         - round(252 / self.observation_frequency)) > 1e-9:
            raise ValueError("barrière quotidienne : 252 doit être divisible par la fréquence d'observation")
        if self.strike_delay < 0:
            raise ValueError("la date de strike ne peut pas être dans le passé (strike_delay < 0)")
        if self.lookback_frequency == "custom":
            dates = np.asarray(self.lookback_dates if self.lookback_dates is not None else [], dtype=float)
            if len(dates) == 0 or dates[0] <= 0 or np.any(np.diff(dates) <= 0):
                raise ValueError("best strike sur dates choisies : il faut au moins une date, après le strike, "
                                 "dans l'ordre et sans doublon")
            self.lookback_dates = tuple(float(t) for t in dates)
            self.lookback_period = self.lookback_dates[-1]  # fin du best strike = dernière date choisie
        elif self.lookback_frequency not in LOOKBACK_PAR_AN:
            raise ValueError("lookback_frequency doit être 'daily', 'monthly' ou 'custom'")
        elif self.lookback_dates is not None:
            raise ValueError("lookback_dates n'est utilisé qu'avec lookback_frequency='custom'")
        n_lookback = (0 if self.lookback_frequency == "custom"
                      else self.lookback_period * LOOKBACK_PAR_AN[self.lookback_frequency])
        if self.lookback_period < 0 or abs(n_lookback - round(n_lookback)) > 1e-9:
            raise ValueError("la période de lookback doit contenir un nombre entier d'observations "
                             "(ex. 0.25 an = 63 jours ou 3 mois)")
        if self.calendar_start is not None and self.calendar_start < self.lookback_period - 1e-9:
            raise ValueError("le calendrier d'observations ne peut pas commencer avant la fin du best strike "
                             "(calendar_start < lookback_period)")
        if self.lookback_period > 0 and self.protection_barrier_type == "daily":
            raise ValueError("le best strike n'est possible qu'avec une barrière de protection européenne "
                             "(observée à maturité)")
        if self.coupon_type not in COUPON_TYPES:
            raise ValueError(f"type de coupon inconnu : {self.coupon_type!r} (choix : phoenix, athena)")

    def start_offset(self):
        """Temps (en années, depuis aujourd'hui) de la date de strike, où commence le calendrier."""
        return self.strike_delay

    def anchor_offset(self):
        """Délai (en années) entre la date de strike et l'ancrage du calendrier d'observations."""
        return self.lookback_period if self.calendar_start is None else self.calendar_start

    def lookback_times(self):
        """Dates d'observation du best strike, depuis la date de strike (vide sans lookback)."""
        if self.lookback_frequency == "custom":
            return np.array(self.lookback_dates)
        n = round(self.lookback_period * LOOKBACK_PAR_AN[self.lookback_frequency])
        return np.arange(1, n + 1) / LOOKBACK_PAR_AN[self.lookback_frequency]

    def observation_dates(self):
        """
        Dates d'observation en années, depuis l'ancrage du calendrier (ex : 0.25, 0.5, ..., 5.0).
        Depuis le strike, ajouter anchor_offset() ; depuis aujourd'hui, ajouter aussi strike_delay.
        """
        n = round(self.maturity * self.observation_frequency)
        return np.arange(1, n + 1) / self.observation_frequency

    def autocall_levels(self):
        """
        Barrière de rappel à chaque date d'observation.
        Pendant la période de non-rappel, la barrière est infinie : le rappel est impossible.
        """
        n = len(self.observation_dates())
        niveaux = np.broadcast_to(np.asarray(self.autocall_barrier, dtype=float), (n,)).copy()
        niveaux[:self.no_call_periods] = np.inf
        return niveaux

    def final_coupon_level(self):
        """Athena : barrière du coupon à maturité (par défaut, la barrière de rappel de la dernière date)."""
        if self.final_coupon_barrier is not None:
            return self.final_coupon_barrier
        return float(np.atleast_1d(self.autocall_barrier)[-1])

    def final_redemption(self, perf, path_min=None):
        """
        Remboursement du capital à maturité (hors coupon), si le produit n'a pas été rappelé.

        Barrière européenne :
            perf >= protection : 100
            perf <  protection : 100 × perf (sans airbag) ou 100 × perf / protection (avec airbag)
        Barrière quotidienne (path_min = plus bas de la trajectoire, en perf) :
            barrière activée (path_min < protection) et perf < 100 % : 100 × perf
            sinon : 100
        """
        perf = np.asarray(perf, dtype=float)
        if self.protection_barrier_type == "daily":
            if path_min is None:
                raise ValueError("barrière quotidienne : il faut le plus bas de chaque trajectoire (path_min)")
            activee = np.asarray(path_min) < self.protection_barrier
            return np.where(activee & (perf < 1.0), self.notional * perf, self.notional)
        perte = perf / self.protection_barrier if self.airbag else perf
        return np.where(perf >= self.protection_barrier, self.notional, self.notional * perte)

    # ------------------------------------------------------------------
    # Le cœur du produit : les flux sur chaque trajectoire
    # ------------------------------------------------------------------
    def cash_flows(self, perfs, market: Market, path_min=None):
        """
        Calcule, pour chaque trajectoire, la valeur actuelle de tous les flux reçus.

        perfs : tableau (n_trajectoires, n_observations) des performances S_t / S0
                aux dates d'observation.
        path_min : plus bas de chaque trajectoire (en perf), utile seulement pour la
                barrière quotidienne.
        Renvoie un dictionnaire :
            "pv"         : valeur actuelle des flux, trajectoire par trajectoire
            "fin"        : date à laquelle le produit s'arrête (rappel ou maturité)
            "rappele"    : True si le produit a été rappelé avant maturité
            "remboursement_final" : remboursement à maturité (nan si rappelé avant)
        """
        n_paths = perfs.shape[0]
        dates = self.observation_dates()
        coupon_periode = self.notional * self.coupon / self.observation_frequency
        barrieres_rappel = self.autocall_levels()
        funding_rate = market.rate + market.funding_spread

        vivant = np.ones(n_paths, dtype=bool)  # le produit n'a pas encore été rappelé
        coupons_en_retard = np.zeros(n_paths)  # coupons non versés (pour l'effet mémoire)
        pv = np.zeros(n_paths)
        # float(...) : si la maturité est un entier (5), np.full créerait un tableau
        # d'entiers et les dates de rappel (0.25, 0.5...) seraient arrondies à 0 !
        fin = np.full(n_paths, float(self.maturity))
        remboursement_final = np.full(n_paths, np.nan)

        athena = self.coupon_type == "athena"

        for i, t in enumerate(dates):
            perf = perfs[:, i]
            df = np.exp(-funding_rate * (self.start_offset() + self.anchor_offset() + t))  # depuis aujourd'hui
            derniere_date = i == len(dates) - 1
            nb_periodes = i + 1  # périodes écoulées depuis le départ

            # 1. Coupon périodique (Phoenix seulement)
            if not athena:
                paye_coupon = vivant & (perf >= self.coupon_barrier)
                nb_coupons = 1 + coupons_en_retard if self.memory else 1
                pv += np.where(paye_coupon, coupon_periode * nb_coupons * df, 0.0)
                # Si coupon payé : le compteur repart à 0. Sinon (et produit vivant) : +1
                coupons_en_retard = np.where(paye_coupon, 0, coupons_en_retard + vivant)

            if not derniere_date:
                # 2. Rappel anticipé : 100, plus (Athena) tous les coupons accumulés
                rappel = vivant & (perf >= barrieres_rappel[i])
                montant = self.notional + (coupon_periode * nb_periodes if athena else 0.0)
                pv += np.where(rappel, montant * df, 0.0)
                fin[rappel] = t
                vivant &= ~rappel
            else:
                # 3. Remboursement à maturité (barrière de protection)
                remboursement = self.final_redemption(perf, path_min)
                pv += np.where(vivant, remboursement * df, 0.0)
                remboursement_final = np.where(vivant, remboursement, np.nan)
                if athena:
                    # Coupon final « boule de neige » si la perf est au-dessus de la barrière finale
                    paye = vivant & (perf >= self.final_coupon_level())
                    pv += np.where(paye, coupon_periode * nb_periodes * df, 0.0)

        return {"pv": pv, "fin": fin, "rappele": fin < self.maturity,
                "remboursement_final": remboursement_final}

    # ------------------------------------------------------------------
    # Simulation et prix
    # ------------------------------------------------------------------
    def simulate_perfs(self, market: Market, n_paths=200_000, seed=None):
        """Simule les performances S_t / S0 aux seules dates d'observation."""
        if self.anchor_offset() > 0:  # calendrier décalé : grille ancrage + 1 période, + 2 périodes...
            grille = self.anchor_offset() + self.observation_dates()
            return simulate_gbm_on_grid(1.0, market.rate, market.div_yield, market.vol,
                                        grille, n_paths, seed)[:, 1:]
        n_obs = len(self.observation_dates())
        paths = simulate_gbm(1.0, market.rate, market.div_yield, market.vol,
                             self.maturity, n_obs, n_paths, seed=seed)
        return paths[:, 1:]  # on enlève la colonne de départ (= 1)

    def simulate(self, market: Market, n_paths=200_000, seed=None, batch_size=20_000):
        """
        Simule ce dont le produit a besoin. Renvoie (perfs, path_min) :
            perfs    : performances aux dates d'observation, (n_paths, n_observations)
            path_min : plus bas de chaque trajectoire sur sa vie (barrière quotidienne),
                       None pour la barrière européenne (inutile).

        Barrière quotidienne : 252 pas par an. Pour limiter la mémoire, on simule par
        paquets de `batch_size` trajectoires, et une période d'observation à la fois :
        on ne garde que la perf en fin de période et le minimum courant.
        """
        if isinstance(market, BasketMarket):
            return self._to_perfs_panier(self._simulate_levels_panier(market, n_paths, seed, batch_size), market)
        return self._to_perfs(self._simulate_levels(market, n_paths, seed, batch_size))

    # ------------------------------------------------------------------
    # Panier (worst-of, best-of, pondéré) : mêmes règles, appliquées à la performance du panier
    # ------------------------------------------------------------------
    def _simulate_levels_panier(self, market: BasketMarket, n_paths, seed, batch_size=20_000):
        """
        Cours simulés de chaque action, en multiples de son cours au strike : (obs, lookback, path_min).
        obs (n, n_obs, n_actions) ; lookback (n, n_fixings, n_actions) ou None ;
        path_min : plus bas de la performance du panier (barrière quotidienne), ou None.
        """
        if self.strike_delay > 0:
            # Strike dans le futur : le niveau initial bouge avec le spot, le delta est nul (comme une action seule)
            market = replace(market, facteurs=None)
        if self.lookback_period > 0:
            t_lookback = self.lookback_times()
            grille = np.concatenate([t_lookback, self.anchor_offset() + self.observation_dates()])
            chemins = simulate_basket_on_grid(market, grille, n_paths, seed)
            return chemins[:, len(t_lookback):, :], chemins[:, :len(t_lookback), :], None
        if self.protection_barrier_type == "european":
            grille = self.anchor_offset() + self.observation_dates()
            return simulate_basket_on_grid(market, grille, n_paths, seed), None, None
        jours_par_obs = round(252 / self.observation_frequency)
        jours_ancrage = round(self.anchor_offset() * 252)
        jours = [jours_par_obs + (jours_ancrage if i == 0 else 0) for i in range(len(self.observation_dates()))]
        obs, plus_bas = simulate_basket_daily(market, jours, n_paths, seed, batch_size=batch_size)
        return obs, None, plus_bas

    @staticmethod
    def _to_perfs_panier(niveaux, market: BasketMarket):
        """
        Performance du panier aux dates d'observation. Best strike : chaque action a son propre niveau
        de référence, son plus bas entre le strike (1) et ses fixings.
        """
        obs, lookback, path_min = niveaux
        reference = 1.0
        if lookback is not None:
            reference = np.minimum(1.0, lookback.min(axis=1))[:, None, :]
        return market.combine(obs / reference), path_min

    def _to_perfs(self, niveaux, choc=0.0):
        """
        Niveaux simulés -> (perfs, path_min) par rapport au niveau initial du produit.

        niveaux : (obs, lookback, path_min), en multiples du cours à la date de strike.
        choc    : décalage du spot d'aujourd'hui (+0.01 = +1 %), pour les greeks.
            - Strike aujourd'hui : le cours du jour est déjà fixé, seuls les cours
              futurs bougent avec le spot.
            - Strike dans le futur : le niveau initial bouge AUSSI avec le spot ;
              les performances ne changent pas (delta nul avant le strike).
        """
        obs, lookback, path_min = niveaux
        if self.strike_delay > 0:
            choc = 0.0  # tout est multiplié par (1 + choc), y compris le niveau initial : ça se simplifie
        facteur = 1 + choc
        reference = 1.0
        if lookback is not None:
            # Best strike : le plus bas entre le cours du strike (1) et les cours du lookback
            reference = np.minimum(1.0, (lookback * facteur).min(axis=1))[:, None]
        perfs = obs * facteur / reference
        plus_bas = None if path_min is None else path_min * facteur
        return perfs, plus_bas

    def _simulate_levels(self, market: Market, n_paths, seed, batch_size=20_000):
        """Cours simulés (en multiples du cours au strike) : (obs, lookback, path_min)."""
        if self.lookback_period > 0:
            # Grille irrégulière : dates du lookback, puis dates d'observation
            t_lookback = self.lookback_times()
            grille = np.concatenate([t_lookback, self.anchor_offset() + self.observation_dates()])
            chemins = simulate_gbm_on_grid(1.0, market.rate, market.div_yield, market.vol,
                                           grille, n_paths, seed)[:, 1:]
            return chemins[:, len(t_lookback):], chemins[:, :len(t_lookback)], None
        if self.protection_barrier_type == "european":
            return self.simulate_perfs(market, n_paths, seed), None, None

        rng = np.random.default_rng(seed)
        n_obs = len(self.observation_dates())
        jours_par_obs = round(252 / self.observation_frequency)
        jours_ancrage = round(self.anchor_offset() * 252)  # jours entre le strike et l'ancrage
        dt = 1 / 252
        derive = (market.rate - market.div_yield - 0.5 * market.vol**2) * dt
        choc = market.vol * np.sqrt(dt)

        perfs = np.empty((n_paths, n_obs))
        path_min = np.empty(n_paths)
        for debut in range(0, n_paths, batch_size):
            fin = min(debut + batch_size, n_paths)
            log_perf = np.zeros(fin - debut)  # log(S / S0), au départ 0
            plus_bas = np.ones(fin - debut)
            for i in range(n_obs):
                # Les jours de la période : chemin = log-perf de départ + rendements cumulés.
                # 1re période : on ajoute les jours entre le strike et l'ancrage (barrière observée dès le strike).
                n_jours = jours_par_obs + (jours_ancrage if i == 0 else 0)
                chemin = log_perf[:, None] + np.cumsum(
                    derive + choc * rng.standard_normal((fin - debut, n_jours)), axis=1)
                plus_bas = np.minimum(plus_bas, np.exp(chemin.min(axis=1)))
                log_perf = chemin[:, -1]
                perfs[debut:fin, i] = np.exp(log_perf)
            path_min[debut:fin] = plus_bas
        return perfs, None, path_min

    def _pv(self, market, n_paths, seed):
        perfs, path_min = self.simulate(market, n_paths, seed)
        return self.cash_flows(perfs, market, path_min)["pv"]

    def price_mc(self, market: Market, n_paths=200_000, seed=None):
        """Prix Monte Carlo. Renvoie (prix, erreur_standard)."""
        pv = self._pv(market, n_paths, seed)
        return pv.mean(), pv.std(ddof=1) / np.sqrt(n_paths)

    # ------------------------------------------------------------------
    # Structuration : coupon au pair
    # ------------------------------------------------------------------
    def fair_coupon(self, market: Market, margin=0.0, n_paths=200_000, seed=42):
        """
        Coupon annuel qui fait valoir le produit nominal × (1 - marge).
        Le nominal est payé à la date de strike : avec un strike dans le futur, la
        condition de pair porte sur la valeur à cette date (actualisée jusqu'à aujourd'hui).

        Astuce : sur une trajectoire donnée, la valeur du produit est une fonction
        affine du coupon (prix = A × coupon + B). On price donc deux fois sur les
        MÊMES trajectoires (coupon = 0 et coupon = 1) et on résout l'équation.
        Utiliser les mêmes tirages ("common random numbers") supprime le bruit
        entre les deux pricings.
        """
        perfs, path_min = self.simulate(market, n_paths, seed)
        B = replace(self, coupon=0.0).cash_flows(perfs, market, path_min)["pv"].mean()
        A = replace(self, coupon=1.0).cash_flows(perfs, market, path_min)["pv"].mean() - B
        df_strike = np.exp(-(market.rate + market.funding_spread) * self.strike_delay)
        return (self.notional * (1 - margin) * df_strike - B) / A

    # ------------------------------------------------------------------
    # Greeks par bump & reprice
    # ------------------------------------------------------------------
    def greeks(self, market: Market, n_paths=200_000, seed=42):
        """
        Greeks pour l'INVESTISSEUR (qui détient le produit), par bump & reprice :
        on décale un paramètre de marché, on repricé sur les mêmes tirages, on compare.

            delta : variation du prix pour +1 % de spot
            gamma : variation du delta pour +1 % de spot
            vega  : variation du prix pour +1 point de vol
        """
        def prix(m):
            return self.price_mc(m, n_paths, seed)[0]

        if isinstance(market, BasketMarket):
            # Panier : delta et vega par action, sensibilité à la corrélation (mêmes tirages)
            return greeks_panier(prix, market)

        # Le prix du produit dépend du spot seulement via les performances.
        # Bumper le spot de 1 % revient à multiplier les cours futurs par 1.01
        # (voir _to_perfs pour le best strike et le strike futur). On simule une seule fois.
        niveaux = self._simulate_levels(market, n_paths, seed)

        def prix_spot(choc):
            perfs, plus_bas = self._to_perfs(niveaux, choc)
            return self.cash_flows(perfs, market, plus_bas)["pv"].mean()

        p0, p_up, p_down = prix_spot(0.0), prix_spot(0.01), prix_spot(-0.01)
        vega = (prix(replace(market, vol=market.vol + 0.01)) - prix(replace(market, vol=market.vol - 0.01))) / 2
        return {
            "delta": (p_up - p_down) / 2,
            "gamma": p_up - 2 * p0 + p_down,
            "vega": vega,
        }

    # ------------------------------------------------------------------
    # Statistiques pour l'investisseur
    # ------------------------------------------------------------------
    def risk_stats(self, market: Market, n_paths=200_000, seed=42):
        """Probabilités (risque-neutres) des différents scénarios."""
        perfs, path_min = self.simulate(market, n_paths, seed)
        res = self.cash_flows(perfs, market, path_min)
        dates = self.observation_dates()
        fin, rappele = res["fin"], res["rappele"]
        final = res["remboursement_final"]
        en_perte = ~rappele & (final < self.notional)
        return {
            "proba_rappel_par_date": {t: np.mean(rappele & np.isclose(fin, t)) for t in dates[:-1]},
            "proba_rappel_total": rappele.mean(),
            "duree_de_vie_moyenne": self.anchor_offset() + fin.mean(),  # depuis le strike
            "proba_perte_en_capital": en_perte.mean(),
            "remboursement_moyen_si_perte": final[en_perte].mean() if en_perte.any() else np.nan,
        }


# Ancien nom, gardé pour ne rien casser : un Autocall est un Phoenix par défaut.
PhoenixAutocall = Autocall


def step_down_barriers(dates, initial=1.00, step_per_year=0.0):
    """
    Barrière de rappel dégressive (step-down) : un niveau par date d'observation.

    Le niveau baisse de `step_per_year` chaque année : ex. 100 % la 1re année,
    98 % la 2e, 96 % la 3e... pour initial = 1.00 et step_per_year = 0.02.
    """
    annee = np.ceil(np.asarray(dates) - 1e-9) - 1  # 0 pour la 1re année, 1 pour la 2e...
    return list(initial - step_per_year * annee)
