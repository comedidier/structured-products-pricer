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

from pricer.market import Market
from pricer.monte_carlo import simulate_gbm


COUPON_TYPES = ("phoenix", "athena")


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
        if self.coupon_type not in COUPON_TYPES:
            raise ValueError(f"type de coupon inconnu : {self.coupon_type!r} (choix : phoenix, athena)")

    def observation_dates(self):
        """Dates d'observation en années (ex : 0.25, 0.5, ..., 5.0)."""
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
            df = np.exp(-funding_rate * t)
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
        if self.protection_barrier_type == "european":
            return self.simulate_perfs(market, n_paths, seed), None

        rng = np.random.default_rng(seed)
        n_obs = len(self.observation_dates())
        jours_par_obs = round(252 / self.observation_frequency)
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
                # Les jours de la période : chemin = log-perf de départ + rendements cumulés
                chemin = log_perf[:, None] + np.cumsum(
                    derive + choc * rng.standard_normal((fin - debut, jours_par_obs)), axis=1)
                plus_bas = np.minimum(plus_bas, np.exp(chemin.min(axis=1)))
                log_perf = chemin[:, -1]
                perfs[debut:fin, i] = np.exp(log_perf)
            path_min[debut:fin] = plus_bas
        return perfs, path_min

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

        Astuce : sur une trajectoire donnée, la valeur du produit est une fonction
        affine du coupon (prix = A × coupon + B). On price donc deux fois sur les
        MÊMES trajectoires (coupon = 0 et coupon = 1) et on résout l'équation.
        Utiliser les mêmes tirages ("common random numbers") supprime le bruit
        entre les deux pricings.
        """
        perfs, path_min = self.simulate(market, n_paths, seed)
        B = replace(self, coupon=0.0).cash_flows(perfs, market, path_min)["pv"].mean()
        A = replace(self, coupon=1.0).cash_flows(perfs, market, path_min)["pv"].mean() - B
        return (self.notional * (1 - margin) - B) / A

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

        # Le prix du produit dépend du spot seulement via la performance S/S0.
        # Bumper le spot de 1 % revient à démarrer les trajectoires à 1.01 au lieu de 1
        # (le plus bas de la trajectoire bouge de la même façon). On simule une seule fois.
        perfs, path_min = self.simulate(market, n_paths, seed)

        def prix_spot(choc):
            plus_bas = None if path_min is None else path_min * (1 + choc)
            return self.cash_flows(perfs * (1 + choc), market, plus_bas)["pv"].mean()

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
            "duree_de_vie_moyenne": fin.mean(),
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
