"""
Jours de bourse de la place de cotation du sous-jacent (librairie exchange_calendars).

Une date de strike, de fixing ou d'observation ne peut tomber qu'un jour où la bourse
du sous-jacent est ouverte : sinon, elle est décalée au jour de bourse suivant.
Exemple : à Paris (Euronext, calendrier XPAR), le 25 décembre et le 1er mai sont fermés ;
à New York (XNYS), le 26 décembre est ouvert mais le 4 juillet est fermé.

La place est retrouvée grâce au suffixe du ticker Yahoo : AC.PA -> Paris (XPAR),
VOD.L -> Londres (XLON), NESN.SW -> Suisse (XSWX), pas de suffixe -> États-Unis (XNYS).
Place inconnue : seuls les week-ends sont fermés (calendrier « week-ends seulement »).
"""

from datetime import date, timedelta
from functools import lru_cache

# Suffixe du ticker Yahoo -> (code du calendrier exchange_calendars, nom de la place)
PLACES = {
    "PA": ("XPAR", "Euronext Paris"),
    "AS": ("XAMS", "Euronext Amsterdam"),
    "BR": ("XBRU", "Euronext Bruxelles"),
    "LS": ("XLIS", "Euronext Lisbonne"),
    "IR": ("XDUB", "Euronext Dublin"),
    "MI": ("XMIL", "Borsa Italiana (Milan)"),
    "DE": ("XETR", "Xetra (Francfort)"),
    "F": ("XFRA", "Bourse de Francfort"),
    "MC": ("XMAD", "Bourse de Madrid"),
    "L": ("XLON", "Bourse de Londres"),
    "SW": ("XSWX", "SIX Swiss Exchange"),
    "ST": ("XSTO", "Nasdaq Stockholm"),
    "CO": ("XCSE", "Nasdaq Copenhague"),
    "HE": ("XHEL", "Nasdaq Helsinki"),
    "OL": ("XOSL", "Bourse d'Oslo"),
    "VI": ("XWBO", "Bourse de Vienne"),
    "TO": ("XTSE", "Bourse de Toronto"),
    "T": ("XTKS", "Bourse de Tokyo"),
    "HK": ("XHKG", "Bourse de Hong Kong"),
    "AX": ("XASX", "Bourse australienne"),
}
ETATS_UNIS = ("XNYS", "New York (NYSE / Nasdaq)")  # tickers sans suffixe (AAPL, MSFT...)

ANNEES_COUVERTES = 13  # maturité max 10 ans + délai de strike + best strike, avec de la marge


def place_du_ticker(ticker: str):
    """(code du calendrier, nom de la place) d'après le suffixe du ticker Yahoo ; (None, None) si inconnue."""
    if "." not in ticker:
        return ETATS_UNIS
    return PLACES.get(ticker.rsplit(".", 1)[1].upper(), (None, None))


class CalendrierBourse:
    """
    Jours d'ouverture d'une bourse. code=None : week-ends seulement (aucun jour férié).
    Les jours de bourse sont calculés une fois pour toutes, d'un mois avant `debut`
    jusqu'à ANNEES_COUVERTES ans après ; au-delà, seuls les week-ends sont fermés.
    """

    def __init__(self, code: str | None = None, nom: str | None = None, debut: date | None = None):
        self.code = code
        self.nom = nom or "week-ends seulement (place non reconnue)"
        self.seances = None  # ensemble des jours d'ouverture
        if code is not None:
            import exchange_calendars as xc  # importé ici : inutile pour le calendrier « week-ends »
            debut = debut or date.today()
            self.debut = debut - timedelta(days=31)
            self.fin = date(debut.year + ANNEES_COUVERTES, 12, 31)
            calendrier = xc.get_calendar(code, start=self.debut.isoformat(), end=self.fin.isoformat())
            self.seances = {s.date() for s in calendrier.sessions}

    def est_ouvert(self, jour: date) -> bool:
        if jour.weekday() >= 5:  # 5 = samedi, 6 = dimanche
            return False
        if self.seances is None or not (self.debut <= jour <= self.fin):
            return True
        return jour in self.seances

    def raison_fermeture(self, jour: date) -> str:
        """« » si la bourse est ouverte, sinon « week-end » ou « férié »."""
        if self.est_ouvert(jour):
            return ""
        return "week-end" if jour.weekday() >= 5 else "férié"

    def jour_ouvre_suivant(self, jour: date) -> date:
        """Le jour même s'il est ouvert, sinon le prochain jour de bourse."""
        while not self.est_ouvert(jour):
            jour += timedelta(days=1)
        return jour

    def jours_ouvres_apres(self, jour: date, n: int) -> list[date]:
        """Les n jours de bourse qui suivent `jour` (exclu)."""
        jours = []
        while len(jours) < n:
            jour += timedelta(days=1)
            if self.est_ouvert(jour):
                jours.append(jour)
        return jours


WEEKENDS = CalendrierBourse()  # par défaut : week-ends seulement


class CalendrierPanier(CalendrierBourse):
    """
    Calendrier d'un panier d'actions cotées sur plusieurs places : un jour n'est ouvert que si TOUTES
    les places le sont. Une date fermée sur l'une d'elles passe au jour suivant où elles le sont toutes.
    Ex. Paris + New York : le 26 décembre (fermé à Paris) et le 4 juillet (fermé à New York) sont sautés.
    """

    def __init__(self, calendriers):
        uniques = list({c.code: c for c in calendriers}.values())  # une fois par place
        self.calendriers = uniques
        self.code = "+".join(str(c.code) for c in uniques)
        self.nom = " + ".join(c.nom for c in uniques)

    def est_ouvert(self, jour: date) -> bool:
        return all(c.est_ouvert(jour) for c in self.calendriers)


@lru_cache(maxsize=32)
def _calendrier(code, nom, debut):
    return CalendrierBourse(code, nom, debut)


def calendrier_du_ticker(ticker: str) -> CalendrierBourse:
    """Calendrier de la bourse du ticker (mis en cache), ou week-ends seulement si la place est inconnue."""
    code, nom = place_du_ticker(ticker)
    if code is None:
        return WEEKENDS
    return _calendrier(code, nom, date.today())


def calendrier_du_panier(tickers) -> CalendrierBourse:
    """Calendrier commun aux places des tickers (une seule place : son propre calendrier)."""
    calendriers = [calendrier_du_ticker(t) for t in tickers]
    if len({c.code for c in calendriers}) == 1:
        return calendriers[0]
    return CalendrierPanier(calendriers)
