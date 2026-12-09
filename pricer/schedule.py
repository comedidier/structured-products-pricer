"""
Calendrier d'un autocall sous forme de tableau (une ligne par événement), comme dans un
term sheet ou un fichier Excel de desk.

Les dates du pricer sont des fractions d'année (0.25, 0.5...).
Ici, on les convertit en vraies dates calendaires :
  - ancrage du calendrier = max(dernière date de strike, aujourd'hui + 14 jours), où la dernière
    date de strike est le dernier fixing du best strike, ou la date de strike sans best strike ;
  - observations : ancrage + 3, 6, 9... mois (selon la fréquence) ; maturité : ancrage + durée ;
  - best strike quotidien : les N jours de bourse qui suivent le strike (N = 21 par mois,
    comme dans la simulation qui compte 252 jours par an) ;
  - best strike mensuel : date de strike + 1, 2... mois ;
  - best strike sur dates choisies : les dates cochées par l'utilisateur.

Jours de bourse : toutes les dates (strike, fixings, observations, maturité) sont décalées
au jour de bourse suivant si elles tombent un jour de fermeture de la place de cotation
(week-end ou jour férié, voir pricer/calendars.py). Sans calendrier précisé : week-ends seulement.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from pricer.calendars import WEEKENDS, CalendrierBourse

DELAI_MINIMUM = timedelta(days=14)  # le calendrier ne commence jamais avant aujourd'hui + 14 jours

COLONNES = ["Date", "Événement", "Barrière de rappel (%)", "Barrière de coupon (%)",
            "Coupon versé (%)", "Barrière de protection (%)", "Type de protection"]


def jour_ouvre_suivant(jour: date, calendrier: CalendrierBourse = WEEKENDS) -> date:
    """Jour de fermeture (week-end, férié) -> jour de bourse suivant ; un jour ouvert est inchangé."""
    return calendrier.jour_ouvre_suivant(jour)


def en_annees(date_strike: date, jour: date) -> float:
    """Délai entre le strike et une date, en années (jours calendaires / 365)."""
    return (jour - date_strike).days / 365


def depuis_annees(date_strike: date, t: float) -> date:
    """Inverse de en_annees : date située t années (× 365 jours) après le strike."""
    return date_strike + timedelta(days=round(t * 365))


def ajouter_mois(jour: date, mois: int) -> date:
    """Date + N mois (le 31 janvier + 1 mois donne le 28 ou 29 février)."""
    return (pd.Timestamp(jour) + pd.DateOffset(months=mois)).date()


def dates_fixings_best_strike(ac, date_strike: date, calendrier: CalendrierBourse = WEEKENDS) -> list[date]:
    """Dates de fixing du best strike (vide sans best strike)."""
    n = len(ac.lookback_times())
    if n == 0:
        return []
    if ac.lookback_frequency == "custom":
        # Dates choisies : le modèle les connaît en années depuis le strike (voir en_annees)
        return [depuis_annees(date_strike, t) for t in ac.lookback_times()]
    if ac.lookback_frequency == "monthly":
        return [jour_ouvre_suivant(ajouter_mois(date_strike, k), calendrier) for k in range(1, n + 1)]
    # Quotidien : les n jours de bourse après le strike (lui-même décalé s'il tombe un jour de fermeture)
    return calendrier.jours_ouvres_apres(jour_ouvre_suivant(date_strike, calendrier), n)


def date_ancrage(ac, date_strike: date, aujourd_hui: date | None = None,
                 calendrier: CalendrierBourse = WEEKENDS) -> date:
    """
    Date d'ancrage du calendrier d'observations : max(dernière date de strike, aujourd'hui + 14 jours).
    Dernière date de strike : dernier fixing du best strike, ou la date de strike (décalée au jour de bourse).
    """
    aujourd_hui = aujourd_hui or date.today()
    fixings = dates_fixings_best_strike(ac, date_strike, calendrier)
    derniere_date_strike = fixings[-1] if fixings else jour_ouvre_suivant(date_strike, calendrier)
    return max(derniere_date_strike, aujourd_hui + DELAI_MINIMUM)


def delai_ancrage(ac, date_strike: date, aujourd_hui: date | None = None,
                  calendrier: CalendrierBourse = WEEKENDS) -> float:
    """
    Délai (en années) entre la date de strike et l'ancrage, à passer au modèle (Autocall.calendar_start).
    Jamais avant la fin du best strike du modèle (les fixings sont comptés en jours ouvrés dans le tableau
    et en 1/252 d'année dans le modèle : les deux peuvent différer d'un jour ou deux).
    """
    jours = (date_ancrage(ac, date_strike, aujourd_hui, calendrier) - date_strike).days
    return max(jours / 365, ac.lookback_period)


def calendrier_autocall(ac, date_strike: date, aujourd_hui: date | None = None,
                        calendrier: CalendrierBourse = WEEKENDS) -> pd.DataFrame:
    """
    Tableau du calendrier de l'autocall `ac`, à partir de sa date de strike.
    Les observations partent de la date d'ancrage (voir date_ancrage).

    Colonnes (niveaux en % du niveau initial ; coupon en % du nominal ; vide = sans objet) :
      - Barrière de rappel : vide pendant le non-rappel et à maturité (plus de rappel) ;
      - Barrière de coupon : Phoenix, à chaque observation ; Athena, seulement à maturité
        (barrière finale des coupons accumulés) ;
      - Coupon versé : Phoenix, coupon d'une période si le sous-jacent est au-dessus de la
        barrière (hors effet mémoire) ; Athena, i × coupon de la période, versé en cas de rappel
        à la i-ème date (ou à maturité au-dessus de la barrière finale) ;
      - Barrière de protection et son type : uniquement à maturité.
    """
    athena = ac.coupon_type == "athena"
    lignes = [{"Date": d, "Événement": "Fixing best strike"}
              for d in dates_fixings_best_strike(ac, date_strike, calendrier)]
    lignes.insert(0, {"Date": jour_ouvre_suivant(date_strike, calendrier), "Événement": "Strike"})

    ancrage = date_ancrage(ac, date_strike, aujourd_hui, calendrier)
    dates = ac.observation_dates()
    niveaux = ac.autocall_levels()
    coupon_periode = 100 * ac.coupon / ac.observation_frequency
    for i, t in enumerate(dates):
        maturite = i == len(dates) - 1
        rappel_possible = not maturite and np.isfinite(niveaux[i])
        ligne = {"Date": jour_ouvre_suivant(ajouter_mois(ancrage, round(12 * t)), calendrier)}
        if maturite:
            ligne["Événement"] = "Maturité"
        elif rappel_possible:
            ligne["Événement"] = "Observation coupon + rappel"
        else:
            ligne["Événement"] = "Observation (non-rappel)" if athena else "Observation coupon"
        if rappel_possible:
            ligne["Barrière de rappel (%)"] = 100 * niveaux[i]
        if athena:
            if maturite:
                ligne["Barrière de coupon (%)"] = 100 * ac.final_coupon_level()
            if rappel_possible or maturite:
                ligne["Coupon versé (%)"] = (i + 1) * coupon_periode
        else:
            ligne["Barrière de coupon (%)"] = 100 * ac.coupon_barrier
            ligne["Coupon versé (%)"] = coupon_periode
        if maturite:
            ligne["Barrière de protection (%)"] = 100 * ac.protection_barrier
            ligne["Type de protection"] = ("quotidienne" if ac.protection_barrier_type == "daily"
                                           else "européenne (à maturité)")
        lignes.append(ligne)

    tableau = pd.DataFrame(lignes, columns=COLONNES)
    return tableau.sort_values("Date", kind="stable").reset_index(drop=True)


def en_csv(tableau: pd.DataFrame) -> bytes:
    """CSV lisible par Excel en français : séparateur « ; », virgule décimale, dates jj/mm/aaaa."""
    copie = tableau.assign(Date=pd.to_datetime(tableau["Date"]).dt.strftime("%d/%m/%Y"))
    return copie.to_csv(index=False, sep=";", decimal=",", float_format="%.2f").encode("utf-8-sig")


def en_excel(tableau: pd.DataFrame) -> bytes:
    """Fichier Excel (.xlsx) : les dates restent de vraies dates, les niveaux de vrais nombres."""
    from io import BytesIO
    tampon = BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl", date_format="DD/MM/YYYY",
                        datetime_format="DD/MM/YYYY") as fichier:
        tableau.assign(Date=pd.to_datetime(tableau["Date"])).to_excel(fichier, index=False, sheet_name="Calendrier")
        feuille = fichier.sheets["Calendrier"]
        for colonne, largeur in zip("ABCDEFG", [12, 28, 22, 22, 18, 26, 24]):
            feuille.column_dimensions[colonne].width = largeur
    return tampon.getvalue()
