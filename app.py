"""
Application Streamlit du pricer : un écran par produit structuré.

Lancement :
    streamlit run app.py

Mise en page (une seule page, sans barre latérale), de haut en bas :
  1. un bandeau : recherche du sous-jacent, puis ses données de marché, téléchargées (Yahoo Finance,
     BCE, Trésor US), mises en cache 1 heure et modifiables à la main ; les sources et les dates
     sont dans l'encadré dépliable « Sources des données » ;
  2. le choix du produit et ses paramètres ; le calcul ne se lance qu'au clic sur « Price » ;
  3. le résultat, puis (autocall) le calendrier en tableau.
"""

from datetime import date, datetime, timedelta

import html

import matplotlib.pyplot as plt
from dataclasses import replace

import numpy as np
import streamlit as st

from pricer import Market, CapitalProtectedNote, BarrierReverseConvertible
from pricer import market_data
from pricer.black_scholes import bs_greeks
from pricer.products.autocall import Autocall, step_down_barriers
from pricer.basket import BasketMarket, greeks_panier
from pricer.calendars import WEEKENDS, calendrier_du_panier, calendrier_du_ticker
from pricer.implied_vol import NappeDeVol, build_smile, vol_selon_source
from pricer.schedule import (ajouter_mois, calendrier_autocall, date_ancrage, delai_ancrage, derniere_date_best_strike,
                             en_annees, en_csv, en_excel, fixings_best_strike, parametres_best_strike)

N_PATHS = 50_000  # trajectoires Monte Carlo (compromis précision / vitesse)
# Panier à barrière quotidienne : chaque greek demande une nouvelle simulation jour par jour de toutes les
# actions (14 pour 3 actions). On les calcule sur moins de trajectoires, toujours avec les mêmes tirages.
N_PATHS_GREEKS_PANIER = 10_000
SPREAD_DEFAUT_BP = 50
MARGE_DEFAUT = 1.0  # en %
# Sans sous-jacent (ou si Yahoo Finance ne répond pas) : aucune donnée, les champs de marché restent vides.
# Pas de valeurs de secours inventées : l'utilisateur choisit une action ou saisit les données à la main.
ACTION_VIDE = {"spot": None, "vol": None, "div_yield": None, "dividendes_12m": None, "date": None}

st.set_page_config(page_title="Pricer de produits structurés", layout="wide")

# Interface compacte : tout ce qui précède le bouton Price doit tenir sur un écran de 13 pouces
# (fenêtre d'environ 1440 × 800). Marges, polices et espacements réduits ; grille de résultats compacte.
st.markdown("""<style>
.block-container {padding-top: 3.2rem; padding-bottom: 1rem;}
h1 {font-size: 1.45rem !important; padding: 0 0 0.2rem 0 !important;}
h3 {font-size: 1.05rem !important; padding: 0 !important;}
[data-testid="stVerticalBlock"] {gap: 0.45rem;}
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] {font-size: 0.78rem;}
[data-testid="stWidgetLabel"] {min-height: 1rem; margin-bottom: 0.1rem;}
[data-testid="stMarkdownContainer"] p {font-size: 0.88rem; margin-bottom: 0.2rem;}
input, [data-baseweb="select"] div {font-size: 0.85rem !important;}
[data-baseweb="input"], [data-baseweb="select"] > div {min-height: 2.1rem;}
[data-testid="stExpander"] summary {padding-top: 0.3rem; padding-bottom: 0.3rem;}
[data-testid="stSliderTickBar"] {display: none;}
.grille-resultat {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.15rem 0.8rem;}
.metrique {border-bottom: 1px solid rgba(128, 128, 128, 0.2); padding: 0.15rem 0; cursor: help;}
.metrique .libelle {font-size: 0.74rem; color: rgba(110, 110, 120, 1);}
.metrique .valeur {font-size: 1.02rem; font-weight: 600;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Petites fonctions d'affichage
# ----------------------------------------------------------------------
def pct(x, decimales=2):
    """0.0615 -> '6,15 %' (et '—' si la valeur n'existe pas)"""
    if x is None:
        return "—"
    return f"{100 * x:.{decimales}f} %".replace(".", ",")


def nombre(x, decimales=2):
    """1234.5 -> '1 234,50' (et '—' si la valeur n'existe pas, ex : aucun scénario de perte)"""
    if x is None or np.isnan(x):
        return "—"
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def horodatage_fr(iso):
    """'2026-12-08T17:39:00+01:00' -> '08/12 17:39 UTC+1' : heure de la place de cotation."""
    if not iso:
        return "—"
    moment = datetime.fromisoformat(iso)
    heures = moment.utcoffset().total_seconds() / 3600  # décalage horaire, ex : +1
    return moment.strftime("%d/%m %H:%M") + f" UTC{heures:+g}"


def date_fr(iso):
    """'2026-12-07' -> '07/12/2026'"""
    return date.fromisoformat(iso).strftime("%d/%m/%Y") if iso else "—"


def payoff_chart(perfs, courbes, barrieres, titre):
    """
    Graphique de payoff à maturité.
    courbes   : liste de (valeurs, libellé, style de ligne)
    barrieres : liste de (niveau en % du spot initial, libellé)
    """
    fig, ax = plt.subplots(figsize=(6, 3.1))  # petit : affiché à côté du résultat
    for valeurs, libelle, style in courbes:
        ax.plot(100 * perfs, valeurs, style, label=libelle, linewidth=1.8)
    for niveau, libelle in barrieres:
        ax.axvline(100 * niveau, color="grey", linestyle=":", linewidth=1)
        ax.text(100 * niveau, ax.get_ylim()[0], f" {libelle}", fontsize=8, va="bottom", rotation=90, color="grey")
    ax.axhline(100, color="black", linewidth=0.6)
    ax.set_xlabel("Sous-jacent à maturité (% du niveau initial)", fontsize=8)
    ax.set_ylabel("Remboursement (nominal 100)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(titre, fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def smile_chart(smile, nappe):
    """
    À gauche : smile de vol implicite (vol en fonction de K/S), une courbe par échéance (4 au plus,
    réparties de la plus courte à la plus longue). À droite : structure par terme de la vol à la monnaie.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 2.8))
    echeances = sorted(smile["echeance"].unique())
    choisies = [echeances[i] for i in np.unique(np.round(np.linspace(0, len(echeances) - 1, 4)).astype(int))]
    for echeance in choisies:
        points = smile[smile["echeance"] == echeance]
        ax1.plot(100 * points["moneyness"], 100 * points["vol"], "o-", markersize=2.5, linewidth=1.2,
                 label=f"{echeance:%d/%m/%Y}")
    ax1.axvline(100, color="grey", linestyle=":", linewidth=1)
    ax1.set_xlabel("Strike (% du spot)", fontsize=8)
    ax1.set_ylabel("Vol implicite (%)", fontsize=8)
    ax1.set_title("Smile par échéance", fontsize=9)
    ax1.legend(fontsize=7)
    termes = nappe.structure_par_terme()
    ax2.plot([t for t, _ in termes], [100 * v for _, v in termes], "o-", markersize=3, linewidth=1.2)
    ax2.set_xlabel("Maturité (années)", fontsize=8)
    ax2.set_title("Vol à la monnaie (forward)", fontsize=9)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def grille_de_metriques(items):
    """
    Grille compacte de résultats (3 par ligne), à la place des grosses st.metric.
    items = liste de (libellé, valeur, aide) ; l'aide s'affiche en infobulle au survol (attribut title).
    """
    cases = "".join(
        f'<div class="metrique" title="{html.escape(aide or "", quote=True)}">'
        f'<div class="libelle">{html.escape(libelle)}</div><div class="valeur">{html.escape(valeur)}</div></div>'
        for libelle, valeur, aide in items)
    st.markdown(f'<div class="grille-resultat">{cases}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Données de marché (mises en cache 1 heure)
# ----------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Téléchargement des cours (Yahoo Finance)…")
def donnees_action(ticker):
    return market_data.fetch_equity_data(ticker)


@st.cache_data(ttl=3600, show_spinner="Recherche sur Yahoo Finance…")
def recherche(requete):
    return market_data.search_underlyings(requete)


@st.cache_data(ttl=3600, show_spinner="Téléchargement de la courbe des taux…")
def courbe_devise(devise_courbe):
    """(courbe, date, source) de la devise, ou None si pas de source automatique (GBP, CHF...)."""
    return market_data.fetch_curve(devise_courbe)


@st.cache_data(ttl=3600, show_spinner="Corrélation entre les actions du panier…")
def correlation_panier(tickers):
    return market_data.fetch_correlation(list(tickers))


@st.cache_data(ttl=3600, show_spinner="Vol implicite : options cotées (Yahoo Finance)…")
def smile_action(ticker_options, div_yield, devise_taux, spot_secours):
    """
    Smile de vol implicite de l'action : (smile, date de la chaîne, spot). Lève une ValueError
    s'il n'y a pas d'options cotées (actions européennes sur Yahoo) ou pas de courbe de taux.
    """
    donnees = market_data.fetch_option_chain(ticker_options)
    courbe = courbe_devise(devise_taux)
    if courbe is None:
        raise ValueError(f"pas de courbe de taux {devise_taux} pour inverser les prix d'options")
    spot = donnees["spot"] or spot_secours
    smile = build_smile(donnees["chaine"], spot, lambda T: market_data.interpolate_rate(courbe[0], T),
                        div_yield, donnees["date"])
    return smile, donnees["date"], spot


@st.cache_data(ttl=3600, show_spinner="Corrélation action / change…")
def donnees_quanto(ticker_action, devise_sj, devise_prod):
    return market_data.fetch_quanto_data(ticker_action, devise_sj, devise_prod)


# ----------------------------------------------------------------------
# Bandeau du haut : le sous-jacent (ligne 1), puis ses données de marché
# ----------------------------------------------------------------------
st.title("Pricer de produits structurés")
bandeau = st.container(border=True)  # tout le bandeau, y compris les messages d'alerte
c_recherche, c_resultats, c_nombre, c_devise = bandeau.columns([2, 3, 1, 2])
requete = c_recherche.text_input("Sous-jacent", placeholder="rechercher : accor, apple, TTE, Nestlé...",
                                 key="requete", help="Nom de la société ou ticker Yahoo Finance.")
# La page entière s'affiche toujours, même sans sous-jacent : les champs de marché sont alors vides.
resultats = []
if requete.strip():
    try:
        resultats = recherche(requete.strip())
    except Exception as erreur:
        bandeau.error(market_data.message_erreur_yahoo(erreur, "Recherche Yahoo Finance et données"))
    else:
        if not resultats:
            bandeau.warning(f"Aucune action trouvée pour « {requete} ».")
# Sans résultat, un menu vide et grisé, sous une AUTRE clé : sinon Streamlit garderait en mémoire
# la valeur « aucun » et ne sélectionnerait pas le premier résultat de la recherche suivante.
choix = c_resultats.selectbox("Résultats", resultats, format_func=market_data.result_label,
                              key="choix_sous_jacent" if resultats else "choix_sous_jacent_vide",
                              disabled=not resultats, placeholder="aucun sous-jacent",
                              help="Actions uniquement (ni ETF, ni indices, ni futures).")
sous_jacent_choisi = choix is not None
nb_actions = c_nombre.selectbox("Actions", [1, 2, 3], key="nb_actions",
                                help="Une action, ou un panier de 2 ou 3 actions (worst-of, best-of ou pondéré).")
panier = nb_actions > 1


def choisir_action(k, colonne_recherche, colonne_resultats):
    """Recherche et choix de la k-ième action du panier (k = 2 ou 3). Renvoie le résultat choisi ou None."""
    texte = colonne_recherche.text_input(f"Action {k}", placeholder="rechercher...", key=f"requete_{k}")
    trouves = []
    if texte.strip():
        try:
            trouves = recherche(texte.strip())
        except Exception as erreur:
            bandeau.error(market_data.message_erreur_yahoo(erreur, f"Recherche de l'action {k}"))
        else:
            if not trouves:
                bandeau.warning(f"Aucune action trouvée pour « {texte} ».")
    return colonne_resultats.selectbox(f"Résultats {k}", trouves, format_func=market_data.result_label,
                                       key=f"choix_sous_jacent_{k}" if trouves else f"choix_sous_jacent_{k}_vide",
                                       disabled=not trouves, placeholder="aucune action")


autres_choix, type_panier = [], "worst-of"
if panier:
    for k in range(2, nb_actions + 1):
        c_rech_k, c_res_k, c_type_k = bandeau.columns([2, 3, 3])
        autres_choix.append(choisir_action(k, c_rech_k, c_res_k))
        if k == 2:
            type_panier = {"Worst-of": "worst-of", "Best-of": "best-of", "Pondéré": "pondere"}[c_type_k.radio(
                "Panier", ["Worst-of", "Best-of", "Pondéré"], horizontal=True, key="type_panier",
                help="Worst-of : la plus mauvaise performance (coupons plus élevés). Best-of : la meilleure. "
                     "Pondéré : moyenne des performances avec des poids (équipondéré par défaut).")]
if sous_jacent_choisi:
    nom, ticker, devise_attendue = choix["nom"], choix["ticker"], choix["devise"]
    place = choix.get("place") or "—"
else:
    nom, ticker, devise_attendue, place = None, None, "EUR", "—"

action = ACTION_VIDE | {"devise": devise_attendue, "devise_cotation": devise_attendue}
source_action = "—"
if sous_jacent_choisi:
    try:
        action = donnees_action(ticker)
        source_action = "Yahoo Finance"
    except Exception as erreur:
        source_action = "indisponible, à saisir à la main"
        bandeau.error(market_data.message_erreur_yahoo(erreur, f"Données Yahoo Finance de {ticker}"))
donnees_ok = action["spot"] is not None  # données de marché téléchargées

devise = action.get("devise") or devise_attendue

# Panier : données de chaque autre action ; v1, toutes dans la devise de la première (pas de quanto)
autres_actions = []  # (choix, données) des actions 2 et 3
panier_valide = panier
for k, choix_k in enumerate(autres_choix, start=2):
    donnees_k = ACTION_VIDE | {"devise": devise, "devise_cotation": devise}
    if choix_k is None:
        panier_valide = False
    else:
        try:
            donnees_k = donnees_action(choix_k["ticker"])
        except Exception as erreur:
            bandeau.error(market_data.message_erreur_yahoo(erreur, f"Données Yahoo Finance de {choix_k['ticker']}"))
        devise_k = donnees_k.get("devise") or choix_k["devise"]
        if sous_jacent_choisi and devise_k != devise:
            panier_valide = False
            bandeau.error(f"**Panier multi-devises pas encore géré** : {choix_k['nom']} est en {devise_k}, "
                          f"{nom} en {devise}. Toutes les actions du panier doivent être dans la même devise "
                          f"(les paniers multi-devises et quanto viendront plus tard).")
    autres_actions.append((choix_k, donnees_k))
if panier and not sous_jacent_choisi:
    panier_valide = False

# Devise du produit : celle du sous-jacent, ou l'euro (produit « quanto », sans risque de change).
# Panier : la devise des actions (pas de panier quanto pour l'instant).
if devise == "EUR" or panier:
    devise_produit = "EUR"
else:
    devise_produit = c_devise.radio(
        "Devise du produit", [devise, "EUR"], horizontal=True, key=f"devise_produit_{devise}",
        format_func=lambda d: d if d == devise else f"{d} (quanto)",
        help=f"{devise} : produit dans la devise du sous-jacent. EUR (quanto) : la performance est calculée "
             f"en {devise} et payée en euros, sans conversion : pas de risque de change pour l'investisseur.")
quanto = devise_produit != devise

# Panier : liste des actions (1re + autres) et corrélation historique sur les dates communes
actions_panier = []  # (nom, ticker, données)
correlation_estimee, source_correlation = None, "—"
if panier:
    actions_panier = [(nom, ticker, action)] + [
        (c["nom"] if c else None, c["ticker"] if c else None, d) for c, d in autres_actions]
    if panier_valide:
        try:
            correlation_estimee, n_rendements = correlation_panier(tuple(t for _, t, _ in actions_panier))
            source_correlation = f"Yahoo Finance — {n_rendements} rendements quotidiens communs"
        except Exception as erreur:
            bandeau.warning(market_data.message_erreur_yahoo(erreur, "Historique pour la corrélation du panier")
                            .replace("spot, vol et dividende", "les corrélations"))


def charger_courbe(devise_courbe):
    """(courbe, date, source) ou None. EUR : taux par défaut si l'API de la BCE ne répond pas."""
    try:
        return courbe_devise(devise_courbe)
    except Exception:
        if devise_courbe == "EUR":
            bandeau.warning(f"API de la BCE indisponible : taux par défaut de {pct(market_data.DEFAULT_RATE)}.")
            return {1: market_data.DEFAULT_RATE}, None, "taux par défaut (API BCE indisponible)"
        bandeau.warning(f"Courbe {devise_courbe} indisponible : saisissez le taux à la main.")
        return None


courbes = {d: charger_courbe(d) for d in {devise, devise_produit}}

if quanto:
    try:
        parametres_quanto = donnees_quanto(ticker, devise, devise_produit) | {"source": "Yahoo Finance"}
    except Exception as erreur:
        parametres_quanto = {"rho": None, "vol_fx": None, "jours": 0, "paire": market_data.fx_ticker(devise, devise_produit),
                             "date": None, "source": "indisponible, à saisir"}
        bandeau.warning(market_data.message_erreur_yahoo(erreur, "Historique du change (ρ, vol du change)"))


def taux_sans_risque(maturite, devise_taux=None):
    """(taux, source) à la maturité, depuis la courbe de la devise ; (None, ...) si aucune courbe."""
    courbe = courbes.get(devise_taux or devise_produit)
    if courbe is None:
        return None, f"pas de courbe {devise_taux or devise_produit} automatique"
    points, date_courbe, source = courbe
    return market_data.interpolate_rate(points, maturite), source + (f" du {date_courbe}" if date_courbe else "")


# Vol implicite (étape 14) : une seule action, avec des options cotées sur Yahoo (actions américaines).
# Sinon (actions européennes, paniers, données manuelles) : vol historique.
SOURCES_VOL = {"Historique": "historique", "Implicite à la monnaie": "monnaie",
               "Implicite à la barrière": "barriere"}
nappe, smile, date_chaine, raison_sans_options = None, None, None, None
if sous_jacent_choisi and not panier and donnees_ok:
    try:
        smile, date_chaine, _ = smile_action(ticker, action["div_yield"], devise, action["spot"])
        nappe = NappeDeVol(smile)
    except Exception as erreur:
        if market_data.est_limite_de_requetes(erreur):
            raison_sans_options = market_data.message_erreur_yahoo(erreur, "Options cotées")
        else:
            raison_sans_options = str(erreur)
info_vol = {}  # vol utilisée par le dernier pricing (rempli par construire_marche)


def valeur_source_vol(source):
    """
    Source de vol choisie et sa valeur, pour le bandeau. La vol exacte dépend de la maturité et de la
    barrière du produit (indiquées dans le résultat) : on montre ici 1 an et 5 ans.
    """
    if source == "historique":
        return f"**Vol historique : {pct(action['vol'])}** (champ Vol, 1 an de cours)."
    barriere_produit = {"Autocall": st.session_state.get("ac_prot", 60) / 100,
                        "Reverse convertible": st.session_state.get("brc_bar", 60) / 100}.get(
                            st.session_state.get("produit"))
    valeurs = []
    for T in (1, 5):
        taux_T = taux_sans_risque(T, devise)[0] or 0.0
        forward = action["spot"] * np.exp((taux_T - action["div_yield"]) * T)
        valeurs.append(f"{T} an{'s' if T > 1 else ''} {pct(vol_selon_source(nappe, source, T, action['spot'], forward, barriere_produit))}")
    ou = ("à la monnaie" if source == "monnaie" or barriere_produit is None
          else f"à la barrière ({pct(barriere_produit, 0)} du spot)")
    pourquoi = (" (la note à capital garanti n'a pas de barrière de protection)"
                if source == "barriere" and barriere_produit is None else "")
    return f"**Vol implicite {ou} : {' · '.join(valeurs)}**{pourquoi}."


# ----------------------------------------------------------------------
# Bandeau, suite : sources des données (encadré dépliable)
# ----------------------------------------------------------------------
def afficher_sources():
    """
    Encadré dépliable « Sources des données » : le sous-jacent, puis chaque donnée avec sa valeur,
    sa source et sa date, et les avertissements sur ces données.
    """
    with st.expander("Sources des données"):
        def ligne_taux(devise_taux):
            """(valeur, source, date) de la ligne « taux sans risque » d'une devise."""
            courbe = courbes.get(devise_taux)
            if courbe is None:
                return "à saisir dans le bandeau", f"pas de source automatique en {devise_taux}", "—"
            valeurs = " · ".join(f"{m}A {pct(taux_sans_risque(m, devise_taux)[0])}" for m in (1, 3, 5, 10))
            return valeurs, courbe[2], date_fr(courbe[1]) if courbe[1] else "—"

        lignes_taux = [(f"Taux sans risque {devise_produit}",) + ligne_taux(devise_produit)]
        if quanto:
            lignes_taux.append((f"Taux sans risque {devise}",) + ligne_taux(devise))
            pq = parametres_quanto
            date_q = date_fr(pq["date"]) if pq["date"] else "—"
            lignes_taux += [
                ("Corrélation action / change", nombre(pq["rho"], 2),
                 f"{pq['paire']} ({devise_produit}/{devise}), {pq['jours']} j", date_q),
                ("Vol du change", pct(pq["vol_fx"]), f"{pq['paire']}, 1 an", date_q),
            ]
        if not sous_jacent_choisi:
            # Pas d'action : seule la courbe de taux est téléchargée
            st.caption("Aucun sous-jacent choisi : spot, vol et dividende sont à saisir, ou recherchez une action.")
            st.dataframe({"Paramètre": [l[0] for l in lignes_taux], "Valeur": [l[1] for l in lignes_taux],
                          "Source": [l[2] for l in lignes_taux], "Date": [l[3] for l in lignes_taux]},
                         hide_index=True, use_container_width=True)
            return
        # Spot : dernier cours différé si Yahoo le fournit, sinon dernière clôture
        cloture = action.get("cloture", action["spot"])
        if action.get("source_spot") == "dernier cours":
            libelle_spot = "Spot — dernier cours (différé)"
            source_spot = f"{source_action} — différé ~15 min"
            date_spot = horodatage_fr(action.get("heure_spot"))
        else:
            libelle_spot = "Spot — dernière clôture"
            source_spot = f"{source_action} — dernier cours indisponible"
            date_spot = date_fr(action["date"])
        st.dataframe({
            "Paramètre": ["Sous-jacent", "Ticker", "Place de cotation", "Devise",
                          libelle_spot, "Dernière clôture", "Volatilité", "Dividende"]
                         + [l[0] for l in lignes_taux] + ["Spread émetteur"],
            "Valeur": [
                nom, ticker, place,
                devise + (f" (cotée en {action['devise_cotation']})"
                          if action.get("devise_cotation", devise) != devise else ""),
                f"{nombre(action['spot'])} {devise}",
                f"{nombre(cloture)} {devise}",
                pct(action["vol"]),
                f"{pct(action['div_yield'])} ({nombre(action['dividendes_12m'], 3)} {devise} sur 12 mois)",
            ] + [l[1] for l in lignes_taux] + [
                f"{SPREAD_DEFAUT_BP} bp",
            ],
            "Source": [
                "Yahoo Finance — recherche", "Yahoo Finance", "Yahoo Finance", "Yahoo Finance",
                source_spot,
                f"{source_action} — clôture",
                f"{source_action} — 1 an de clôtures",
                f"{source_action} — 12 mois / clôture",
            ] + [l[2] for l in lignes_taux] + [
                "saisie manuelle",
            ],
            "Date": ["—"] * 4 + [date_spot] + [date_fr(action["date"])] * 3 + [l[3] for l in lignes_taux] + ["—"],
        }, hide_index=True, use_container_width=True)
        st.warning(
            "**La volatilité est historique, pas implicite.** Elle mesure les variations passées "
            "du cours sur un an. Un desk utiliserait la volatilité implicite des options cotées, "
            "qui dépend du strike et de la maturité (smile) : les prix affichés ici sont indicatifs.",
            icon="⚠️",
        )
        st.caption(
            "Les cours Yahoo Finance sont **différés** (environ 15 minutes sur Euronext) : le dernier cours "
            "sert au pricing indicatif en séance. Pour un vrai produit, le strike est fixé sur le **cours de "
            "clôture officiel** de la date de strike."
        )
        if quanto:
            st.info(
                f"**Produit quanto** : la performance de {nom} est calculée en {devise} et payée en "
                f"{devise_produit}, sans conversion. Le drift du sous-jacent devient "
                f"r({devise}) − q − ρ·σ·σ_FX et les flux sont actualisés en {devise_produit}. ρ est la corrélation "
                f"entre l'action et le change exprimé en {devise_produit} par {devise} ({parametres_quanto['paire']}).",
                icon="💱",
            )
        if action.get("devise_cotation", devise) != devise:
            st.caption(f"Cotation Yahoo en {action['devise_cotation']} : cours et dividendes convertis en {devise}.")
        if panier:
            st.caption(f"Panier : le tableau ci-dessus décrit la 1re action ; les autres actions viennent aussi de "
                       f"Yahoo Finance (cours, vol et dividende calculés de la même façon). Corrélations : "
                       f"{source_correlation}, rendements log quotidiens sur les dates communes aux places.")
        st.caption("Vol : écart-type des rendements log quotidiens × √252. Dividende : dividendes des 12 derniers mois "
                   "/ spot, converti en taux continu. Taux EUR : courbe zéro-coupon BCE des obligations d'État AAA "
                   "de la zone euro. Taux USD : courbe du Trésor américain (taux « par », convertis en continu). "
                   "Taux interpolés à la maturité du produit. Toutes les valeurs sont modifiables "
                   "dans le bandeau.")


def saisie_action_unique(c1, c2, c3, version, arrondi):
    """Spot, vol et dividende d'une action seule (trois champs du bandeau)."""
    spot = c1.number_input(f"Spot ({devise})", min_value=0.01, value=arrondi(action["spot"]), placeholder="à saisir",
                           help="Pré-rempli avec le dernier cours différé (ou la dernière clôture).",
                           key=f"mkt_spot_{version}")
    if action.get("source_spot") == "dernier cours":
        c1.caption(f"Dernier cours (différé) : {horodatage_fr(action.get('heure_spot'))}")
    elif action.get("date"):
        c1.caption(f"Clôture du {date_fr(action['date'])}")
    else:
        c1.caption("Pas de données : à saisir" if sous_jacent_choisi else "Aucun sous-jacent")
    vol = c2.number_input("Vol (%)", 1.0, 150.0, arrondi(action["vol"], 100), 0.5, placeholder="à saisir",
                          key=f"mkt_vol_{version}", help="Volatilité historique : écart-type des rendements quotidiens sur un "
                                                       "an × √252.")
    div = c3.number_input("Dividende (%)", 0.0, 20.0, arrondi(action["div_yield"], 100), 0.1,
                          placeholder="à saisir",
                          key=f"mkt_div_{version}", help="Taux de dividende continu : dividendes des 12 derniers mois / spot.")
    return {"spot": spot, "vol": None if vol is None else vol / 100, "div": None if div is None else div / 100}


def saisie_panier():
    """
    Panier : un petit tableau (une ligne par action : spot, vol, dividende, poids si panier pondéré)
    et la matrice de corrélation. On modifie le triangle du haut ; celui du bas le recopie
    (la matrice reste symétrique), la diagonale vaut 1.
    """
    def arrondi(x, facteur=1):
        return None if x is None else round(facteur * x, 2)

    gauche, droite = st.columns([3, 2])
    lignes = []
    with gauche:
        # En-tête du tableau, puis une ligne par action (libellés des champs masqués, centrés sur la ligne)
        entete = st.columns([2, 1, 1, 1, 1])
        for colonne, titre in zip(entete, ["Action", f"Spot ({devise})", "Vol (%)", "Dividende (%)",
                                           "Poids (%)" if type_panier == "pondere" else ""]):
            colonne.caption(titre)
        masque = "collapsed"
        for k, (nom_k, ticker_k, donnees_k) in enumerate(actions_panier, start=1):
            version_k = f"{k}_{ticker_k}_{donnees_k.get('heure_spot') or donnees_k.get('date') or 'vide'}"
            cols = st.columns([2, 1, 1, 1, 1], vertical_alignment="center")
            cols[0].markdown(f"**{k}.** {nom_k or 'à choisir'}" + (f" · `{ticker_k}`" if ticker_k else ""))
            spot_k = cols[1].number_input(f"Spot ({devise})", min_value=0.01, value=arrondi(donnees_k["spot"]),
                                          placeholder="à saisir", key=f"mkt_spot_{version_k}", label_visibility=masque)
            vol_k = cols[2].number_input("Vol (%)", 1.0, 150.0, arrondi(donnees_k["vol"], 100), 0.5,
                                         placeholder="à saisir", key=f"mkt_vol_{version_k}", label_visibility=masque,
                                         help="Volatilité historique sur un an.")
            div_k = cols[3].number_input("Dividende (%)", 0.0, 20.0, arrondi(donnees_k["div_yield"], 100), 0.1,
                                         placeholder="à saisir", key=f"mkt_div_{version_k}", label_visibility=masque,
                                         help="Taux de dividende continu.")
            poids_k = None
            if type_panier == "pondere":
                poids_k = cols[4].number_input("Poids (%)", 0.0, 100.0, round(100 / nb_actions, 2), 5.0,
                                               key=f"mkt_poids_{k}_{nb_actions}", label_visibility=masque,
                                               help="Poids de l'action dans le panier ; total 100 %.")
            lignes.append((nom_k, ticker_k, spot_k, vol_k, div_k, poids_k))
    rho = {}
    with droite:
        noms_courts = [t or f"action {k}" for k, (_, t, _) in enumerate(actions_panier, start=1)]
        # Clé : toutes les actions + version de l'estimation, pour repartir de la nouvelle estimation
        # quand le panier change (sinon Streamlit garderait l'ancienne valeur, même vide)
        version_rho = "_".join(noms_courts) + f"_{source_correlation}"
        st.markdown("**Corrélations** (1 an, dates communes)",
                    help=f"Source : {source_correlation}. Modifiez le triangle du haut ; la matrice reste "
                         "symétrique. Elle doit être cohérente (définie positive).")
        entete = st.columns([1.3] + [1] * nb_actions)
        for j, n_j in enumerate(noms_courts):
            entete[j + 1].caption(n_j)
        for i, n_i in enumerate(noms_courts):
            ligne = st.columns([1.3] + [1] * nb_actions, vertical_alignment="center")
            ligne[0].caption(n_i)
            for j in range(nb_actions):
                if i == j:
                    ligne[j + 1].caption("1")
                elif j > i:
                    defaut = None if correlation_estimee is None else round(float(correlation_estimee[i][j]), 2)
                    rho[(i, j)] = ligne[j + 1].number_input(
                        f"ρ {n_i} / {noms_courts[j]}", -1.0, 1.0, defaut, 0.05, placeholder="ρ",
                        key=f"mkt_rho_{i}{j}_{version_rho}", label_visibility="collapsed")
                else:
                    valeur = rho.get((j, i))
                    ligne[j + 1].caption("—" if valeur is None else nombre(valeur, 2))
    return {"type": type_panier, "lignes": lignes, "rho": rho}


def saisie_marche():
    """
    Champs de marché du bandeau, pré-remplis avec les données téléchargées et communs aux trois produits.

    Streamlit garde la valeur d'un champ tant que sa clé ne change pas, même si la valeur par
    défaut change. La clé contient donc le ticker ET la version des données (heure du dernier
    cours, ou date de clôture) : quand on change de sous-jacent ou que les données sont
    rafraîchies, les champs repartent des nouvelles valeurs.
    """
    version = f"{ticker}_{action.get('heure_spot') or action.get('date') or 'vide'}"

    def arrondi(x, facteur=1):
        """Valeur pré-remplie, ou None (champ vide) sans données."""
        return None if x is None else round(facteur * x, 2)

    a_une_courbe = courbes.get(devise_produit) is not None
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    if panier:
        c1.caption(f"**Panier {type_panier}** de {nb_actions} actions : spot, vol et dividende de chaque action, "
                   f"et corrélations, ci-dessous.")
        saisie = {}
    else:
        saisie = saisie_action_unique(c1, c2, c3, version, arrondi)
    taux = c4.number_input(f"Taux {devise_produit} (%)", -2.0, 15.0, value=None, step=0.1, key="mkt_taux",
                           placeholder="courbe" if a_une_courbe else "à saisir",
                           help=f"Taux sans risque {devise_produit}. Laisser vide pour prendre la courbe à la "
                                f"maturité du produit." if a_une_courbe else
                                f"Pas de courbe {devise_produit} automatique : saisissez le taux sans risque.")
    spread = c5.number_input("Spread (bp)", 0, 500, SPREAD_DEFAUT_BP, 5, key="mkt_spread",
                             help="Spread de crédit de l'émetteur : les flux qu'il paie sont actualisés à taux + spread.")
    marge = c6.number_input("Marge (%)", 0.0, 5.0, MARGE_DEFAUT, 0.1, key="mkt_marge",
                            help="Le produit est structuré pour valoir 100 × (1 − marge).")
    saisie |= {"taux": None if taux is None else taux / 100, "spread": spread / 10_000, "marge": marge / 100}
    if panier:
        saisie["panier"] = saisie_panier()
    if quanto:
        c7, c8, c9, c10 = st.columns([1, 1, 1, 3])
        courbe_sj = courbes.get(devise) is not None
        taux_sj = c7.number_input(f"Taux {devise} (%)", -2.0, 15.0, value=None, step=0.1, key="mkt_taux_sj",
                                  placeholder="courbe" if courbe_sj else "à saisir",
                                  help=f"Quanto : taux sans risque {devise}, qui entre dans le drift du sous-jacent.")
        rho = c8.number_input("Corrélation ρ", -1.0, 1.0, arrondi(parametres_quanto["rho"]), 0.05,
                              placeholder="à saisir",
                              key=f"mkt_rho_{ticker}_{parametres_quanto['date']}",
                              help=f"Quanto : corrélation entre l'action et {parametres_quanto['paire']} "
                                   f"({devise_produit} par {devise}).")
        vol_fx = c9.number_input("Vol du change (%)", 0.0, 50.0, arrondi(parametres_quanto["vol_fx"], 100), 0.5,
                                 placeholder="à saisir",
                                 key=f"mkt_volfx_{ticker}_{parametres_quanto['date']}",
                                 help=f"Quanto : volatilité historique de {parametres_quanto['paire']} sur un an.")
        c10.caption(f"**Quanto** : performance calculée en {devise}, payée en {devise_produit} sans conversion. "
                    f"Drift du sous-jacent : r({devise}) − q − ρ·σ·σ_FX.")
        saisie |= {"taux_sj": None if taux_sj is None else taux_sj / 100, "rho": rho,
                   "vol_fx": None if vol_fx is None else vol_fx / 100}
    return saisie


def construire_marche(saisie, maturite, barriere=None, vol_forcee=None):
    """
    Market à partir du formulaire. Renvoie (market, source du taux).
    Vol : celle du bandeau (historique), ou la vol implicite de la nappe à la maturité du produit,
    à la monnaie ou au niveau de la barrière (source du bandeau, ou vol_forcee pour comparer).
    Quanto : le dividende est remplacé par le dividende « quanto-ajusté » (voir market_data.quanto_div_yield),
    pour que les formules habituelles donnent le bon drift et la bonne actualisation.
    """
    manquants = [libelle for cle, libelle in [("spot", "spot"), ("vol", "vol"), ("div", "dividende"),
                                               ("rho", "corrélation ρ"), ("vol_fx", "vol du change")]
                 if cle in saisie and saisie[cle] is None]
    if manquants:
        with zone_resultat:
            st.error(("**Choisissez un sous-jacent** dans le bandeau, ou saisissez à la main : "
                      if not sous_jacent_choisi else "**Données manquantes**, à saisir dans le bandeau : ")
                     + ", ".join(manquants) + ".")
        st.stop()

    def taux_ou_saisie(valeur_saisie, devise_taux):
        if valeur_saisie is not None:
            return valeur_saisie, "saisie manuelle"
        taux, source = taux_sans_risque(maturite, devise_taux)
        if taux is None:
            with zone_resultat:  # zone du résultat du produit affiché
                st.error(f"**Taux sans risque {devise_taux} manquant** : pas de courbe automatique en "
                         f"{devise_taux}, saisissez-le dans le bandeau.")
            st.stop()
        return taux, source

    if "panier" in saisie and not panier_valide:
        with zone_resultat:
            st.error(f"**Choisissez les {nb_actions} actions du panier** dans le bandeau, toutes dans la même devise.")
        st.stop()
    taux, source = taux_ou_saisie(saisie["taux"], devise_produit)
    if "panier" in saisie:
        return construire_panier(saisie, taux, source), source
    dividende = saisie["div"]
    taux_action = taux_ou_saisie(saisie["taux_sj"], devise)[0] if quanto else taux
    vol, source_choisie = saisie["vol"], vol_forcee or source_vol
    if source_choisie != "historique" and nappe is not None:
        forward = saisie["spot"] * np.exp((taux_action - saisie["div"]) * maturite)
        vol = vol_selon_source(nappe, source_choisie, maturite, saisie["spot"], forward, barriere)
    if vol_forcee is None:  # pricing principal : on garde la vol utilisée pour la légende du résultat
        info_vol.clear()
        info_vol.update({"source": source_choisie if nappe is not None else "historique", "vol": vol,
                         "maturite": maturite, "barriere": barriere, "vol_historique": saisie["vol"],
                         "extrapolee": nappe is not None and nappe.est_extrapolee(maturite),
                         "derniere_echeance": nappe.derniere_echeance if nappe is not None else None,
                         "date_chaine": date_chaine})
    if quanto:
        taux_sj, source_sj = taux_ou_saisie(saisie["taux_sj"], devise)
        dividende = market_data.quanto_div_yield(saisie["div"], taux_sj, taux, saisie["rho"],
                                                 vol, saisie["vol_fx"])
        source += (f" ; quanto : taux {devise} {pct(taux_sj, 3)} ({source_sj}), ρ {nombre(saisie['rho'], 2)}, "
                   f"vol change {pct(saisie['vol_fx'])}, dividende {pct(saisie['div'])} ajusté en {pct(dividende)}")
    marche = Market(spot=saisie["spot"], rate=taux, div_yield=dividende,
                    vol=vol, funding_spread=saisie["spread"])
    return marche, source


def construire_panier(saisie, taux, source):
    """BasketMarket à partir du bandeau ; message clair (et arrêt) si une donnée manque ou est incohérente."""
    p = saisie["panier"]
    lignes = p["lignes"]
    manquants = [f"{t} ({', '.join(n for n, v in (('spot', s), ('vol', v), ('dividende', d)) if v is None)})"
                 for _, t, s, v, d, _ in lignes if None in (s, v, d)]
    if any(r is None for r in p["rho"].values()):
        manquants.append("corrélations")
    erreur = None
    if manquants:
        erreur = "**Données manquantes**, à saisir dans le bandeau : " + ", ".join(manquants) + "."
    else:
        n = len(lignes)
        correlation = np.eye(n)
        for (i, j), r in p["rho"].items():
            correlation[i, j] = correlation[j, i] = r
        poids = None
        if p["type"] == "pondere":
            poids = tuple(l[5] / 100 for l in lignes)
            if abs(sum(poids) - 1) > 1e-6:
                erreur = f"**Poids du panier** : leur total doit faire 100 % (actuellement {nombre(100 * sum(poids))} %)."
        if erreur is None:
            try:
                return BasketMarket(spots=tuple(l[2] for l in lignes), vols=tuple(l[3] / 100 for l in lignes),
                                    div_yields=tuple(l[4] / 100 for l in lignes), correlation=correlation,
                                    rate=taux, funding_spread=saisie["spread"], kind=p["type"], weights=poids,
                                    names=tuple(l[0] for l in lignes))
            except ValueError as e:
                erreur = f"**Panier refusé** : {e}"
    with zone_resultat:
        st.error(erreur)
    st.stop()


NOMS_PANIER = {"worst-of": "Worst-of", "best-of": "Best-of", "pondere": "Panier pondéré"}


def description_marche(m):
    """Données de marché utilisées, pour la légende du résultat."""
    # hasattr plutôt qu'isinstance : un résultat gardé en session peut venir d'une version précédente
    # de la classe (rechargement du module après une mise à jour de l'app)
    if hasattr(m, "correlation"):
        actions = "; ".join(f"{n} : spot {nombre(s)} {devise}, vol {pct(v)}, dividende {pct(q)}"
                            + (f", poids {pct(w, 0)}" if m.kind == "pondere" else "")
                            for n, s, v, q, w in zip(m.names, m.spots, m.vols, m.div_yields, m.weights))
        return f"{NOMS_PANIER[m.kind]} — {actions}; corrélation moyenne {nombre(m.correlation_moyenne(), 2)}"
    return f"spot {nombre(m.spot)} {devise}, vol {pct(m.vol)}, dividende {pct(m.div_yield)}"


def greeks_par_action(g, m):
    """Lignes de la grille de résultats pour les greeks d'un panier : delta et vega par action, corrélation."""
    lignes = []
    for nom_k, delta_k, vega_k in zip(m.names, g["delta"], g["vega"]):
        lignes += [(f"Delta {nom_k}", nombre(delta_k, 3), f"Variation du prix pour +1 % sur {nom_k}."),
                   (f"Vega {nom_k}", nombre(vega_k, 3), f"Variation du prix pour +1 point de vol de {nom_k}.")]
    lignes.append(("Sensibilité corrélation", "—" if g["correlation"] is None else nombre(g["correlation"], 3),
                   "Variation du prix si toutes les corrélations montent de 10 points. Positive pour un "
                   "worst-of : l'investisseur est « long corrélation »."))
    return lignes


LIBELLES_SOURCE_VOL = {v: k for k, v in SOURCES_VOL.items()}


def description_vol(info):
    """Vol utilisée, pour la légende du résultat (vide si vol historique)."""
    if not info or info.get("source", "historique") == "historique":
        return ""
    ou = ("à la monnaie" if info["source"] == "monnaie" or info["barriere"] is None
          else f"au niveau de la barrière ({pct(info['barriere'], 0)} du spot)")
    texte = f"vol implicite {ou} à {nombre(info['maturite'], 1)} an(s) : {pct(info['vol'])}"
    if info["extrapolee"]:
        texte += f", prolongée à plat au-delà de la dernière échéance cotée ({nombre(info['derniere_echeance'], 1)} an)"
    return texte + f" (options du {date_fr(info['date_chaine'])}) · "


def resultat_par_source(resoudre, maturite_vol, barriere, sources, deja=None):
    """
    Même calcul au pair (coupon ou participation) avec d'autres sources de vol, pour comparer.
    resoudre(marché) -> valeur ; deja : {source: valeur} déjà calculées (pas de recalcul).
    """
    valeurs = dict(deja or {})
    for source in sources:
        if source not in valeurs:
            marche_source, _ = construire_marche(saisie, maturite_vol, barriere, vol_forcee=source)
            valeurs[source] = resoudre(marche_source)
    return valeurs


def ligne_fourchette(valeurs, libelle="Coupon"):
    """
    Fourchette approximative : vol à la monnaie partout (coupon plutôt sous-estimé : le put vendu,
    loin sous le spot, est trop bon marché sans le skew) et vol à la barrière partout (plutôt
    surestimé : la partie à la monnaie, rappel et coupons, est aussi valorisée avec une vol trop haute).
    """
    return (f"Fourchette {libelle.lower()}", f"{pct(valeurs['monnaie'])} → {pct(valeurs['barriere'])}",
            "Approximation : vol à la monnaie partout → vol à la barrière partout. Une seule vol ne peut pas "
            "reproduire tout le smile ; la vol à la monnaie sous-estime plutôt le coupon (put vendu trop bon "
            "marché), la vol à la barrière le surestime plutôt.")


def ligne_historique(valeurs, libelle="Coupon", suffixe=""):
    """Même résultat au pair avec la vol historique du bandeau, pour comparaison."""
    valeur = valeurs.get("historique")
    return (f"{libelle} vol historique", "—" if valeur is None else pct(valeur) + suffixe,
            f"Même calcul avec la vol historique du bandeau ({pct(saisie['vol'])}), pour comparaison.")


JOURS_SEMAINE = ["L", "M", "M", "J", "V", "S", "D"]
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def choisir_dates_fixing(calendrier, debut, fin):
    """
    Calendrier à cocher pour le best strike sur dates choisies : un onglet par mois, une case par jour,
    de `debut` à `fin` (inclus). Les jours où la bourse est fermée (week-end, férié) sont grisés et
    impossibles à cocher (case désactivée). Renvoie la liste triée des dates cochées.
    """
    import calendar as cal  # calendrier du mois (semaines du lundi au dimanche)
    mois = sorted({(d.year, d.month) for d in (debut + timedelta(days=i) for i in range((fin - debut).days + 1))})
    # Cases étroites (7 par ligne dans la colonne du formulaire) : numéro du jour sur une ligne, en plus petit.
    # Streamlit donne à chaque widget la classe CSS « st-key-<clé> », ce qui permet de ne viser que ces cases.
    st.markdown("<style>[class*='st-key-ac_fixing_'] label p {white-space: nowrap; font-size: 0.8rem;}"
                "[class*='st-key-ac_fixing_'] label > span {margin-right: 0.2rem;}</style>",
                unsafe_allow_html=True)
    st.caption(f"Cochez les dates de fixing (bourse : {calendrier.nom}). "
               "Jours grisés : bourse fermée (week-end ou jour férié).")
    choisies = []
    for onglet, (annee, numero) in zip(st.tabs([f"{MOIS[m - 1]} {a}" for a, m in mois]), mois):
        with onglet:
            for colonne, jour in zip(st.columns(7, gap="small"), JOURS_SEMAINE):
                colonne.caption(jour)
            for semaine in cal.Calendar().monthdatescalendar(annee, numero):
                for colonne, jour in zip(st.columns(7, gap="small"), semaine):
                    if jour.month != numero or not (debut <= jour <= fin):
                        continue  # case vide : hors du mois ou hors de la période du best strike
                    ferme = calendrier.raison_fermeture(jour)
                    coche = colonne.checkbox(
                        str(jour.day), key=f"ac_fixing_{calendrier.code}_{jour.isoformat()}", disabled=bool(ferme))
                    if coche and not ferme:
                        choisies.append(jour)
    st.caption(f"{len(choisies)} date(s) de fixing cochée(s).")
    return sorted(choisies)


def afficher_resultat(cle):
    """Encadré du dernier pricing du produit (gardé en mémoire entre deux clics)."""
    resultat = st.session_state.get(cle)
    if resultat is None:
        st.info("Renseignez les paramètres puis cliquez sur **Price**.")
        return
    with st.container(border=True):
        st.subheader(f"Résultat — {resultat['sous_jacent']}")
        m = resultat["marche"]
        st.caption(
            f"Pricé le {resultat['heure']} · {resultat['methode']} · "
            f"{description_vol(resultat.get('info_vol'))}"
            f"{description_marche(m)}, "
            f"taux {pct(m.rate, 3)} ({resultat['source_taux']}), spread {m.funding_spread * 10_000:.0f} bp, "
            f"marge {pct(resultat['marge'])}"
        )
        # Résultats à gauche, graphique du payoff (petit) à droite
        colonne_chiffres, colonne_graphique = st.columns([3, 2])
        with colonne_chiffres:
            grille_de_metriques(resultat["prix"] + resultat["greeks"] + resultat["stats"])
            if not resultat["greeks"]:
                st.caption("Greeks : pas encore disponibles pour ce produit dans le pricer.")
        colonne_graphique.pyplot(resultat["graphique"])
        if resultat.get("calendrier") is not None:
            afficher_calendrier(resultat["calendrier"], cle, resultat.get("calendrier_bourse"))


def afficher_calendrier(tableau, cle, bourse=None):
    """Calendrier de l'autocall : tableau (une ligne par événement) et boutons de téléchargement."""
    st.markdown("**Calendrier**")
    # Copie mise en forme pour l'écran (« 100,00 % », cases vides) ; les fichiers gardent de vrais nombres
    affichage = tableau.copy()
    affichage["Date"] = [d.strftime("%d/%m/%Y") for d in tableau["Date"]]
    for colonne in [c for c in tableau.columns if c.endswith("(%)")]:
        affichage[colonne] = ["" if np.isnan(x) else f"{nombre(x)} %" for x in tableau[colonne]]
    affichage = affichage.fillna("").rename(columns=lambda c: c.removesuffix(" (%)"))
    st.dataframe(affichage, hide_index=True, use_container_width=True)
    st.caption(f"Jours de bourse : {bourse or 'week-ends seulement'}. Une date qui tombe un jour de fermeture "
               "(week-end, jour férié) est décalée au jour de bourse suivant. "
               "Coupon versé : en % du nominal ; Phoenix, coupon d'une période hors effet mémoire ; "
               "Athena, coupons accumulés versés en cas de rappel à cette date.")
    c1, c2 = st.columns(2)
    c1.download_button("Télécharger en CSV", en_csv(tableau), file_name="calendrier_autocall.csv",
                       mime="text/csv", key=f"{cle}_csv", use_container_width=True)
    c2.download_button("Télécharger en Excel", en_excel(tableau), file_name="calendrier_autocall.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=f"{cle}_xlsx", use_container_width=True)


def entete_resultat(marche, source_taux, marge, methode):
    if isinstance(marche, BasketMarket):
        libelle = f"{NOMS_PANIER[marche.kind]} {' / '.join(marche.names)}"
    else:
        libelle = f"{nom} ({ticker})" if sous_jacent_choisi else "données saisies à la main"
    return {"sous_jacent": libelle, "heure": datetime.now().strftime("%d/%m/%Y à %H:%M:%S"),
            "marche": marche, "source_taux": source_taux, "marge": marge, "methode": methode,
            "info_vol": dict(info_vol)}


with bandeau:
    # Ligne 2 : identité du sous-jacent ; ligne 3 : données de marché modifiables ; puis les sources
    cotation = (f" (cotée en {action['devise_cotation']})"
                if action.get("devise_cotation", devise) != devise else "")
    if panier:
        st.markdown(f"**{NOMS_PANIER[type_panier]}** de {nb_actions} actions : "
                    + " · ".join(f"**{n}** `{t}`" if t else "à choisir" for n, t, _ in actions_panier)
                    + f" — produit en {devise_produit}, nominal 100 {devise_produit}, probabilités risque-neutres")
    elif sous_jacent_choisi:
        st.markdown(f"**{nom}** · `{ticker}` · {place} · {devise}{cotation} — produit en {devise_produit}"
                    + (" (quanto)" if quanto else "") + f", nominal 100 {devise_produit}, probabilités risque-neutres")
    else:
        st.markdown(f"**Aucun sous-jacent** — recherchez une action ci-dessus, ou saisissez spot, vol et dividende "
                    f"à la main. Produit en {devise_produit}, nominal 100, probabilités risque-neutres.")
    saisie = saisie_marche()
    source_vol = "historique"
    if nappe is not None:
        c_source, c_info_vol = st.columns([3, 4], vertical_alignment="center")
        source_vol = SOURCES_VOL[c_source.radio(
            "Vol du pricing", list(SOURCES_VOL), horizontal=True, key="source_vol",
            help="Historique : le champ Vol ci-dessus. Implicite : vol de la nappe des options cotées, à la "
                 "maturité du produit, à la monnaie (K = forward) ou au niveau de la barrière de protection "
                 "(K = barrière × spot). Les puts loin sous le spot sont cotés plus cher (skew) : avec la vol "
                 "à la monnaie, le put vendu par l'investisseur est trop bon marché et le coupon au pair "
                 "sous-estimé.")]
        c_info_vol.caption(valeur_source_vol(source_vol) + f" Nappe de vol implicite : {len(smile)} options de "
                           f"{len(nappe.echeances)} échéances (jusqu'à {nombre(nappe.derniere_echeance, 1)} an), "
                           f"options du {date_fr(date_chaine)} ; au-delà, vol prolongée à plat.")
        with st.expander("Smile de vol implicite et structure par terme"):
            colonne_graphique, colonne_texte = st.columns([3, 1])  # graphique compact
            colonne_graphique.pyplot(smile_chart(smile, nappe))
            colonne_texte.caption("Vol implicite recalculée à partir du prix milieu (bid + ask) / 2 des options hors de la "
                       "monnaie (puts sous le forward, calls au-dessus), par inversion de Black-Scholes. Options "
                       "américaines : la prime d'exercice anticipé, faible hors de la monnaie, est négligée.")
    elif sous_jacent_choisi and not panier and raison_sans_options:
        st.caption(f"Vol historique uniquement : {raison_sans_options} (Yahoo ne fournit pas les options "
                   "des actions européennes).")
    sans_courbe = [d for d in dict.fromkeys([devise_produit, devise]) if courbes.get(d) is None
                   and (d == devise_produit or quanto)]
    if sans_courbe:
        st.warning(
            f"**Pas de courbe de taux automatique en {' ni en '.join(sans_courbe)}** (Bank of England, BNS : "
            f"sources non automatisées). Saisissez le taux sans risque à la main ci-dessus : "
            f"le pricing est bloqué tant qu'il manque.",
            icon="💱",
        )
    afficher_sources()


# ----------------------------------------------------------------------
# Produit : choix, paramètres, bouton Price ; puis le résultat en dessous
# ----------------------------------------------------------------------
# Un sélecteur plutôt que des onglets (st.tabs) : les onglets reviennent au premier
# à chaque clic sur « Price », alors que le sélecteur garde le produit choisi.
PRODUITS = ["Note à capital garanti", "Reverse convertible", "Autocall"]
AIDE_PRICE = "Choisissez d'abord un sous-jacent dans le bandeau, ou remplissez spot, vol et dividende à la main."


def bouton_price():
    """Bouton « Price » du formulaire ; sans données de marché, il dit quoi faire avant de cliquer."""
    if not donnees_ok:
        st.caption(f"⚠️ {AIDE_PRICE}")
    return st.form_submit_button("Price", type="primary", use_container_width=True,
                                 help=None if donnees_ok else AIDE_PRICE)
produit = st.radio("Produit", PRODUITS, horizontal=True, key="produit", label_visibility="collapsed")


# ----------------------------------------------------------------------
# Produit 1 : note à capital garanti
# ----------------------------------------------------------------------
if produit == "Note à capital garanti":
    # Cases HORS du formulaire : elles font apparaître des champs, qui doivent s'afficher tout de suite
    o1, o2, o3 = st.columns(3)
    garantis = o1.checkbox("Ajouter des coupons garantis", key="cpn_ajout_garantis",
                           help="Les N premiers coupons de l'échéancier, versés quoi qu'il arrive.")
    conditionnel = o2.checkbox("Ajouter un coupon conditionnel (type Phoenix)", key="cpn_ajout_conditionnel",
                               help="Versé aux dates restantes si le sous-jacent est au-dessus de la barrière. "
                                    "Avec des coupons garantis : les N premiers sont garantis, les suivants "
                                    "conditionnels.")
    a_resoudre = "Participation"
    if conditionnel:
        a_resoudre = o3.radio("Paramètre à résoudre", ["Participation", "Coupon conditionnel"], horizontal=True,
                              key="cpn_resoudre",
                              help="Les coupons consomment du budget : on résout soit la participation (coupons "
                                   "fixés), soit le taux du coupon conditionnel (participation fixée).")
    resoudre_coupon = a_resoudre == "Coupon conditionnel"

    with st.form("form_cpn"):
        c1, c2, c3 = st.columns(3)
        maturite = c1.slider("Maturité (années)", 1, 10, 5, key="cpn_mat")
        protection = c2.slider("Protection du capital (%)", 80, 100, 100, key="cpn_prot") / 100
        cap = c3.number_input("Cap (hausse max, %)", 5, 200, value=None, step=5, key="cpn_cap",
                              placeholder="pas de cap", help="Laisser vide pour une note sans cap.")
        frequence_coupons, taux_garanti, nb_garantis = 1, 0.0, 0
        taux_conditionnel, barriere_coupon, memoire, participation_fixee = 0.0, 0.8, False, None
        if garantis or conditionnel:
            k1, k2, k3, k4, k5 = st.columns(5)
            frequence_coupons = {"Annuels": 1, "Semestriels": 2, "Trimestriels": 4}[k1.selectbox(
                "Coupons", ["Annuels", "Semestriels", "Trimestriels"], key="cpn_freq",
                help="Échéancier des coupons ; le dernier tombe à maturité.")]
            if garantis:
                taux_garanti = k2.number_input("Coupon garanti (% par an)", 0.0, 20.0, 1.0, 0.25,
                                               key="cpn_taux_garanti") / 100
                nb_garantis = k3.number_input("Nombre de coupons garantis", 1, 40, 2, 1, key="cpn_nb_garantis",
                                              help="Les N premiers coupons de l'échéancier.")
            if conditionnel:
                if resoudre_coupon:
                    participation_fixee = k4.number_input("Participation (%)", 0.0, 200.0, 30.0, 5.0,
                                                          key="cpn_participation") / 100
                else:
                    taux_conditionnel = k4.number_input("Coupon conditionnel (% par an)", 0.0, 30.0, 3.0, 0.25,
                                                        key="cpn_taux_cond") / 100
                barriere_coupon = k5.slider("Barrière de coupon (%)", 40, 120, 80, 5, key="cpn_barriere") / 100
                memoire = k5.checkbox("Effet mémoire", value=False, key="cpn_memoire",
                                      help="Un coupon versé rattrape les coupons conditionnels manqués. "
                                           "Pricé par Monte Carlo (le flux dépend du chemin).")
        price = bouton_price()
    zone_resultat = st.container()  # résultat (ou message d'erreur), sous le formulaire

    if price:
        cap = None if cap is None else cap / 100
        marche, source_taux = construire_marche(saisie, maturite)
        try:
            note = CapitalProtectedNote(
                maturity=maturite, protection=protection, cap=cap, coupon_frequency=frequence_coupons,
                guaranteed_coupon=taux_garanti, n_guaranteed=int(nb_garantis),
                conditional_coupon=taux_conditionnel if conditionnel else 0.0, coupon_barrier=barriere_coupon,
                memory=memoire, n_paths=N_PATHS)
            if resoudre_coupon:
                note.participation = participation_fixee
                note.conditional_coupon = note.fair_conditional_coupon(marche, saisie["marge"])
            else:
                note.participation = note.fair_participation(marche, saisie["marge"])
        except ValueError as erreur:
            st.session_state["res_cpn"] = None
            zone_resultat.error(str(erreur))
        else:
            participation = note.participation
            if isinstance(marche, BasketMarket):
                # Panier : greeks par bump sur le prix Monte Carlo (mêmes tirages), action par action
                S = 1.0  # graphique en performance du panier
                lignes_greeks = greeks_par_action(greeks_panier(note.price, marche), marche)
            else:
                S = marche.spot
                # Greeks de la jambe optionnelle (formules fermées) : participation × (nominal / S) × (call ATM - call au cap)
                params = (S, maturite, marche.rate, marche.div_yield, marche.vol)
                g = bs_greeks(S, S, *params[1:], "call")
                if cap is not None:
                    g_cap = bs_greeks(S, S * (1 + cap), *params[1:], "call")
                    g = {k: g[k] - g_cap[k] for k in g}
                quantite = participation * note.notional / S
                delta = quantite * g["delta"] * S * 0.01
                gamma = quantite * g["gamma"] * (S * 0.01) ** 2
                vega = quantite * g["vega"]
                if note.conditional_coupon > 0:
                    # Coupons conditionnels : greeks par bump (seed fixe pour le Monte Carlo à mémoire).
                    # Les coupons garantis ne dépendent ni du spot ni de la vol.
                    v = note.conditional_coupons_value
                    haut, bas, centre = v(replace(marche, spot=S * 1.01)), v(replace(marche, spot=S * 0.99)), v(marche)
                    delta += (haut - bas) / 2
                    gamma += haut - 2 * centre + bas
                    vega += (v(replace(marche, vol=marche.vol + 0.01)) - v(replace(marche, vol=marche.vol - 0.01))) / 2
                lignes_greeks = [
                    ("Delta", nombre(delta, 3), "Variation du prix pour +1 % de spot."),
                    ("Gamma", nombre(gamma, 4), "Variation du delta pour +1 % de spot."),
                    ("Vega", nombre(vega, 3), "Variation du prix pour +1 point de vol."),
                ]
            perfs = np.linspace(0.4, 2.0, 400)
            methode = (f"Monte Carlo ({nombre(note.n_paths, 0)} trajectoires corrélées)"
                       if isinstance(marche, BasketMarket) else "formules fermées Black-Scholes" + (
                f" + Monte Carlo ({N_PATHS:,} trajectoires) pour le coupon à mémoire".replace(",", " ")
                if note.memory and note.conditional_coupon > 0 else ""))
            prix = [
                ("Coupon conditionnel au pair", f"{pct(note.conditional_coupon)} / an",
                 "Taux annuel du coupon conditionnel qui fait valoir la note 100 × (1 - marge), "
                 f"à participation fixée ({pct(participation)}).") if resoudre_coupon else
                ("Participation au pair", pct(participation), "Participation qui fait valoir la note 100 × (1 - marge)."),
                ("Zéro-coupon", nombre(note.zero_coupon_value(marche)), "Jambe garantie, actualisée à taux + spread."),
                ("Options", nombre(participation * note.option_value_per_participation(marche)),
                 "Coût du call (ou call spread) pour la participation" + (" au pair." if not resoudre_coupon else ".")),
            ]
            if info_vol.get("source", "historique") != "historique":
                def resoudre_note(m):
                    try:
                        if resoudre_coupon:
                            return replace(note).fair_conditional_coupon(m, saisie["marge"])
                        return replace(note).fair_participation(m, saisie["marge"])
                    except ValueError:  # pas de solution avec cette vol
                        return None
                valeurs = resultat_par_source(resoudre_note, maturite, None, ["historique"])
                prix.append(ligne_historique(valeurs, "Coupon" if resoudre_coupon else "Participation",
                                             " / an" if resoudre_coupon else ""))
            stats = []
            if garantis or conditionnel:
                n_dates = len(note.coupon_dates())
                stats = [
                    ("Coupons garantis", nombre(note.guaranteed_coupons_value(marche)),
                     f"{note.n_guaranteed} coupon(s) de {pct(note.guaranteed_coupon)} par an, "
                     "actualisés à taux + spread."),
                    ("Coupons conditionnels", nombre(note.conditional_coupons_value(marche)),
                     f"{len(note.conditional_dates())} date(s), barrière {pct(note.coupon_barrier)}"
                     + (", avec mémoire" if note.memory else ", sans mémoire") + ", actualisés à taux."),
                    ("Dates de coupon", str(n_dates), f"{n_dates} dates sur {maturite} an(s)."),
                ]
            st.session_state["res_cpn"] = entete_resultat(marche, source_taux, saisie["marge"], methode) | {
                "prix": prix,
                "greeks": lignes_greeks,
                "stats": stats,
                "graphique": payoff_chart(perfs, [(note.payoff(perfs * S, S), "Note (hors coupons)", "-")],
                                          [(1 + cap, "cap")] if cap is not None else [], "Payoff à maturité"),
            }

    with zone_resultat:
        afficher_resultat("res_cpn")


# ----------------------------------------------------------------------
# Produit 2 : reverse convertible à barrière
# ----------------------------------------------------------------------
if produit == "Reverse convertible":
    with st.form("form_brc"):
        c1, c2, c3 = st.columns(3)
        maturite = c1.select_slider("Maturité (années)", [0.5, 1.0, 1.5, 2.0, 3.0], 1.0, key="brc_mat")
        barriere = c2.slider("Barrière (% du niveau initial)", 40, 95, 60, key="brc_bar") / 100
        type_barriere = c3.radio("Observation de la barrière", ["Quotidienne", "À maturité"],
                                 horizontal=True, key="brc_type")
        price = bouton_price()
    zone_resultat = st.container()  # résultat (ou message d'erreur), sous le formulaire

    if price:
        marche, source_taux = construire_marche(saisie, maturite, barriere)
        brc = BarrierReverseConvertible(maturity=maturite, barrier=barriere, n_paths=N_PATHS,
                                        barrier_type="daily" if type_barriere == "Quotidienne" else "european")
        brc.coupon = brc.fair_coupon(marche, saisie["marge"])
        comparaison_brc = []
        if info_vol.get("source", "historique") != "historique":
            valeurs = resultat_par_source(lambda m: brc.fair_coupon(m, saisie["marge"]), maturite, barriere,
                                          ["monnaie", "barriere", "historique"], {info_vol["source"]: brc.coupon})
            comparaison_brc += [ligne_fourchette(valeurs), ligne_historique(valeurs)]
        stats = brc.risk_stats(marche, n_paths=N_PATHS, seed=42)
        perfs = np.linspace(0.2, 1.5, 400)
        coupons_total = brc.notional * brc.coupon * maturite
        non_touchee = np.where(perfs >= barriere, brc.notional, np.nan) + coupons_total
        touchee = brc.redemption(perfs, True, 1.0) + coupons_total  # en performance du sous-jacent
        sur_panier = isinstance(marche, BasketMarket)
        greeks_brc = []
        if sur_panier:
            moins = replace(brc, n_paths=N_PATHS_GREEKS_PANIER) if brc.barrier_type == "daily" else brc
            greeks_brc = greeks_par_action(greeks_panier(moins.price, marche), marche)
        st.session_state["res_brc"] = entete_resultat(
            marche, source_taux, saisie["marge"],
            f"Monte Carlo ({nombre(brc.n_paths, 0)} trajectoires corrélées"
            + (f", greeks sur {nombre(N_PATHS_GREEKS_PANIER, 0)})" if brc.barrier_type == "daily" else ")")
            if sur_panier else
            f"prix en formule fermée, statistiques Monte Carlo ({nombre(N_PATHS, 0)} trajectoires)") | {
            "prix": [
                ("Coupon au pair", pct(brc.coupon), "Coupon annuel qui fait valoir le produit 100 × (1 - marge)."),
                ("Put vendu", nombre(brc.put_value(marche)), "Valeur du put down-and-in vendu par l'investisseur."),
                ("Zéro-coupon", nombre(brc.zero_coupon_value(marche)), "Remboursement du nominal, actualisé à taux + spread."),
            ] + comparaison_brc,
            "greeks": greeks_brc,
            "stats": [
                ("Barrière touchée", pct(stats["proba_barriere_touchee"], 1), "Probabilité risque-neutre."),
                ("Perte en capital", pct(stats["proba_perte_en_capital"], 1), "Probabilité risque-neutre."),
                ("Remboursement si perte", nombre(stats["remboursement_moyen_si_perte"]), "Moyenne, hors coupons."),
            ],
            "graphique": payoff_chart(
                perfs, [(non_touchee, "Barrière jamais touchée", "-"), (touchee, "Barrière touchée", "--")],
                [(barriere, "barrière")], "Remboursement + coupons à maturité"),
        }

    with zone_resultat:
        afficher_resultat("res_brc")


# ----------------------------------------------------------------------
# Produit 3 : autocall Phoenix
# ----------------------------------------------------------------------
if produit == "Autocall":
    # Choix du type HORS du formulaire : un st.form ne se met à jour qu'au clic sur Price,
    # or les champs affichés dépendent du type.
    c_options, c_strike = st.columns([1, 2])
    type_ac = c_options.radio(
        "Type d'autocall", ["Phoenix", "Athena"], horizontal=True, key="ac_type",
        help="Phoenix : coupon versé à chaque date où le sous-jacent est au-dessus de la barrière de coupon. "
             "Athena : pas de coupon périodique ; les coupons s'accumulent et sont versés d'un coup au rappel "
             "(effet « boule de neige »).")
    athena = type_ac == "Athena"
    with c_options:
        # Options HORS du formulaire, comme le type : le champ « Barrière finale » doit apparaître
        # dès qu'on coche la case, sans attendre un clic sur Price.
        oxygene = athena and st.checkbox(
            "Effet airbag / oxygène (barrière finale abaissée)", value=False, key="ac_oxygene",
            help="À maturité, l'Athena rembourse le capital ET tous les coupons accumulés si le sous-jacent "
                 "est au-dessus d'une barrière finale plus basse que la barrière de rappel (ex. rappel à 100 % "
                 "pendant la vie du produit, mais 70 % à maturité). Sans cette option, la barrière finale est "
                 "la dernière barrière de rappel.")
        barriere_finale = st.slider(
            "Barrière finale (%)", 40, 100, 70, 5, key="ac_barriere_finale",
            help="Niveau à maturité au-dessus duquel tous les coupons accumulés sont versés.") / 100 \
            if oxygene else None
        airbag = st.checkbox(
            "Airbag sur le capital (perte calculée depuis la barrière)", value=False, key="ac_airbag",
            help="Sous la barrière de protection, la perte se calcule depuis la barrière et non depuis 100 : "
                 "fin à 45 % avec une barrière à 60 % -> remboursement de 100 × 45/60 = 75 au lieu de 45. "
                 "Plus de saut à la barrière, mais un coupon plus bas.")

    # Strike, aussi HORS du formulaire : le calendrier des dates choisies dépend de la date de strike
    # et du mode de best strike, et doit s'afficher tout de suite.
    if panier and panier_valide:  # une date n'est retenue que si toutes les places sont ouvertes
        calendrier_bourse = calendrier_du_panier(tuple(t for _, t, _ in actions_panier))
    else:
        calendrier_bourse = calendrier_du_ticker(ticker) if sous_jacent_choisi else WEEKENDS
    with c_strike, st.container(border=True):
        st.markdown("**Strike**")
        c5, c6, c7 = st.columns(3)
        MODES_BEST_STRIKE = {"Aucun": None, "Mensuel": "monthly", "Quotidien": "daily", "Dates choisies": "custom"}
        best_strike = c5.selectbox(
            "Best strike", list(MODES_BEST_STRIKE), key="ac_best_strike",
            help="Niveau initial = plus bas des cours aux dates de fixing, d'aujourd'hui à la fin choisie. "
                 "Mensuel : de la fin vers aujourd'hui, un fixing par mois ; quotidien : chaque jour de bourse ; "
                 "dates choisies : les jours cochés. Le strike est le premier fixing. Deux effets opposés : "
                 "le niveau initial plus bas fait baisser le coupon, mais l'investisseur immobilise son capital "
                 "sans coupon pendant le best strike, ce qui peut le faire monter.")
        frequence_best_strike = MODES_BEST_STRIKE[best_strike]
        fixings, erreur_fixings = [], None
        if frequence_best_strike is None:
            date_strike = c6.date_input(
                "Date de strike", value=date.today(), min_value=date.today(), format="DD/MM/YYYY",
                key="ac_strike",
                help="Date où le niveau initial est fixé (décalée au jour de bourse suivant si la bourse est "
                     "fermée). Dans le futur (« forward start »), le produit se price dès aujourd'hui car tout "
                     "est exprimé en % de ce niveau. Le calendrier d'observations part de max(date de strike, "
                     "aujourd'hui + 14 jours).")
        else:
            limite = derniere_date_best_strike(calendrier_bourse)
            date_fin = c6.date_input(
                "Fin du best strike", value=min(ajouter_mois(date.today(), 2), limite), min_value=date.today(),
                max_value=limite, format="DD/MM/YYYY", key="ac_fin_best_strike",
                help="Dernière date de fixing, dans les 12 prochains mois. Le calendrier d'observations "
                     "part de max(dernier fixing, aujourd'hui + 14 jours).")
            dates_choisies = []
            if frequence_best_strike == "custom":
                with st.container():
                    dates_choisies = choisir_dates_fixing(calendrier_bourse, date.today(), date_fin)
            try:
                fixings = fixings_best_strike(date_fin, frequence_best_strike, calendrier_bourse,
                                              dates_choisies=dates_choisies)
                c7.caption(f"**{len(fixings)} fixing(s)** du {fixings[0]:%d/%m/%Y} au {fixings[-1]:%d/%m/%Y} "
                           f"(jours de bourse). Strike : {fixings[0]:%d/%m/%Y}.")
            except ValueError as erreur:
                erreur_fixings = str(erreur)
                c7.caption(erreur_fixings[0].upper() + erreur_fixings[1:] + ".")
            date_strike = fixings[0] if fixings else date.today()

    with st.form("form_ac"):
        # Quatre colonnes : durée | rappel | coupon et protection | options
        k1, k2, k3, k4 = st.columns(4)
        maturite = k1.slider("Maturité (années)", 1, 10, 5, key="ac_mat")
        frequence = k1.selectbox("Observations", ["Trimestrielles", "Semestrielles", "Annuelles"], key="ac_freq")
        rappel = k2.slider("Barrière de rappel (%)", 70, 120, 100, 5, key="ac_rappel") / 100
        c3, c4 = k2.columns(2)
        non_rappel = c3.number_input(
            "Non-rappel (dates)", 0, 40, 0, 1, key="ac_non_rappel",
            help="Pas de rappel aux N premières dates d'observation ; les coupons restent observés. "
                 "Ex : 4 dates trimestrielles = 1 an de non-rappel.")
        step_down = c4.number_input(
            "Step-down (pts/an)", 0.0, 10.0, 0.0, 0.5, key="ac_step_down",
            help="La barrière de rappel baisse de X points chaque année : ex. 100 %, 98 %, 96 %... pour 2 points.")
        if not athena:  # Athena : pas de barrière de coupon périodique (barrière finale réglée au-dessus)
            barriere_coupon = k3.slider("Barrière de coupon (%)", 40, 100, 70, 5, key="ac_coupon") / 100
        protection = k3.slider("Barrière de protection (%)", 30, 100, 60, 5, key="ac_prot") / 100
        type_protection = k4.radio(
            "Observation de la protection", ["À maturité", "Quotidienne"], horizontal=True, key="ac_prot_type",
            help="À maturité (européenne) : seul le niveau final compte. Quotidienne : la barrière est activée "
                 "si une seule clôture passe dessous ; une fin à 80 % peut alors faire perdre de l'argent.")
        memoire = True if athena else k4.checkbox("Effet mémoire", value=True, key="ac_mem")
        price = bouton_price()
    zone_resultat = st.container()  # résultat (ou message d'erreur), sous le formulaire

    quotidienne = price and type_protection == "Quotidienne"
    combinaison_refusee = False
    if price:
        frequence_par_an = {"Trimestrielles": 4, "Semestrielles": 2, "Annuelles": 1}[frequence]
        dates = np.arange(1, maturite * frequence_par_an + 1) / frequence_par_an
        barriere_rappel = rappel if step_down == 0 else step_down_barriers(dates, rappel, step_down / 100)
        # Strike et best strike : délai jusqu'au strike (1er fixing) et dates des fixings suivants
        parametres_strike = (parametres_best_strike(fixings) if fixings
                             else {"strike_delay": en_annees(date.today(), date_strike)})
        delai_strike = parametres_strike["strike_delay"]  # en années
        if athena:
            # Barrière finale : abaissée (case cochée) ou, par défaut, la dernière barrière de rappel
            derniere_barriere_rappel = float(np.atleast_1d(barriere_rappel)[-1])
            barriere_coupon = barriere_finale if oxygene else derniere_barriere_rappel
        try:
            if erreur_fixings:
                raise ValueError(erreur_fixings)
            if oxygene and barriere_finale > derniere_barriere_rappel:
                raise ValueError(f"la barrière finale ({pct(barriere_finale, 0)}) doit être plus basse que la "
                                 f"dernière barrière de rappel ({pct(derniere_barriere_rappel, 0)})")
            ac = Autocall(maturity=maturite, observation_frequency=frequence_par_an,
                          autocall_barrier=barriere_rappel, protection_barrier=protection,
                          no_call_periods=int(non_rappel), coupon_type=type_ac.lower(), memory=memoire,
                          airbag=airbag, protection_barrier_type="daily" if quotidienne else "european",
                          **parametres_strike,
                          **({"final_coupon_barrier": barriere_finale} if athena
                             else {"coupon_barrier": barriere_coupon}))
            # Calendrier ancré sur max(dernière date de strike, aujourd'hui + 14 jours) : voir pricer/schedule.py
            ac = replace(ac, calendar_start=delai_ancrage(ac, date_strike, calendrier=calendrier_bourse))
        except ValueError as erreur:
            # Combinaison refusée par le produit (airbag + barrière quotidienne, lookback trop long...)
            combinaison_refusee, price = True, False
            message = str(erreur)
            with zone_resultat:
                st.error(f"Paramètres incompatibles : {message[0].upper() + message[1:]}.")

    if price:
        # Taux lu sur la courbe à l'échéance réelle : délai avant le strike + délai avant l'ancrage + maturité
        maturite_reelle = delai_strike + ac.anchor_offset() + maturite
        marche, source_taux = construire_marche(saisie, maturite_reelle, protection)
        options_strike = (
            ([f"strike le {date_strike:%d/%m/%Y}"] if delai_strike > 0 else [])
            + ([f"best strike {best_strike.lower()} jusqu'au {fixings[-1]:%d/%m/%Y} ({len(fixings)} fixings)"]
               if fixings else [])
            + [f"calendrier à partir du {date_ancrage(ac, date_strike, calendrier=calendrier_bourse):%d/%m/%Y}"])
        niveaux = ac.autocall_levels()
        dates_rappel = dates[:-1][np.isfinite(niveaux[:-1])]  # dates où le rappel est possible
        premier_rappel = (f"{nombre(ac.anchor_offset() + dates_rappel[0], 2)} an" if len(dates_rappel) else "jamais")
        ac.coupon = ac.fair_coupon(marche, saisie["marge"], n_paths=N_PATHS)
        comparaison_ac = []
        if info_vol.get("source", "historique") != "historique":
            valeurs = resultat_par_source(lambda m: ac.fair_coupon(m, saisie["marge"], n_paths=N_PATHS),
                                          maturite_reelle, protection, ["monnaie", "barriere", "historique"],
                                          {info_vol["source"]: ac.coupon})
            comparaison_ac += [ligne_fourchette(valeurs), ligne_historique(valeurs)]
        panier_quotidien = isinstance(marche, BasketMarket) and quotidienne
        greeks = ac.greeks(marche, n_paths=N_PATHS_GREEKS_PANIER if panier_quotidien else N_PATHS)
        stats = ac.risk_stats(marche, n_paths=N_PATHS)
        perfs = np.linspace(0.2, 1.5, 400)
        if quotidienne:
            jamais_touchee = np.where(perfs >= protection, 100.0, np.nan)  # impossible de finir sous la barrière
            touchee = ac.final_redemption(perfs, path_min=np.zeros_like(perfs))
            remboursement = jamais_touchee
        else:
            remboursement = ac.final_redemption(perfs)
        # À maturité : Phoenix = dernier coupon ; Athena = tous les coupons accumulés (n périodes)
        nb_coupons_final = len(dates) if athena else 1
        dernier_coupon = np.where(perfs >= barriere_coupon,
                                  100.0 * ac.coupon / frequence_par_an * nb_coupons_final, 0.0)
        aide_coupon = ("Coupon annuel qui fait valoir le produit 100 × (1 - marge). "
                       + ("Athena : versé seulement au rappel ou à maturité, multiplié par le nombre de "
                          "périodes écoulées." if athena else "Phoenix : versé à chaque date au-dessus de la barrière."))
        st.session_state[f"res_ac_{type_ac}"] = entete_resultat(
            marche, source_taux, saisie["marge"],
            f"Autocall {type_ac} · protection {'quotidienne' if quotidienne else 'à maturité'} · "
            + (f"barrière finale abaissée à {pct(barriere_finale, 0)} · " if oxygene else "")
            + "".join(f"{o} · " for o in options_strike) + "Monte Carlo "
            f"({nombre(N_PATHS, 0)} trajectoires{', 252 pas par an' if quotidienne else ''}"
            + (f", greeks sur {nombre(N_PATHS_GREEKS_PANIER, 0)}" if panier_quotidien else "") + ")") | {
            "prix": [
                ("Coupon au pair", pct(ac.coupon), aide_coupon),
                ("Rappel anticipé", pct(stats["proba_rappel_total"], 1), "Probabilité risque-neutre d'un rappel avant maturité."),
                ("Durée de vie", f"{nombre(stats['duree_de_vie_moyenne'], 1)} ans", "Durée de vie moyenne du produit."),
            ] + comparaison_ac,
            "greeks": greeks_par_action(greeks, marche) if isinstance(marche, BasketMarket) else [
                ("Delta", nombre(greeks["delta"], 3), "Variation du prix pour +1 % de spot."),
                ("Gamma", nombre(greeks["gamma"], 4), "Variation du delta pour +1 % de spot."),
                ("Vega", nombre(greeks["vega"], 3), "Variation du prix pour +1 point de vol."),
            ],
            "stats": [
                ("Perte en capital", pct(stats["proba_perte_en_capital"], 1), "Probabilité risque-neutre."),
                ("Remboursement si perte", nombre(stats["remboursement_moyen_si_perte"]), "Moyenne, à maturité."),
                ("Premier rappel possible", premier_rappel,
                 "Première date d'observation où le rappel est possible, comptée depuis la date de strike."),
            ],
            "graphique": payoff_chart(
                perfs, [(remboursement + dernier_coupon,
                         "Remboursement + coupons accumulés" if athena else "Remboursement + dernier coupon", "-")]
                # Avec airbag, on montre aussi le remboursement sans airbag pour comparer
                + ([(replace(ac, airbag=False).final_redemption(perfs) + dernier_coupon, "Sans airbag", "--")]
                   if airbag else [])
                + ([(touchee + dernier_coupon, "Barrière touchée un jour", "--")] if quotidienne else []),
                [(protection, "protection"), (barriere_coupon, "coupon final" if athena else "coupon")],
                "À maturité, si le produit n'a pas été rappelé"
                + ("" if athena else " (hors coupons mémorisés)")),
            "calendrier": calendrier_autocall(ac, date_strike, calendrier=calendrier_bourse),
            "calendrier_bourse": (f"{calendrier_bourse.nom} ({calendrier_bourse.code})" if calendrier_bourse.code
                                  else calendrier_bourse.nom),
        }

    if not combinaison_refusee:  # pas d'ancien résultat sous le message d'erreur
        with zone_resultat:
            afficher_resultat(f"res_ac_{type_ac}")

