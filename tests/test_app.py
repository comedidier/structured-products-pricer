"""
Tests de l'application Streamlit.

AppTest exécute app.py sans navigateur, comme si un utilisateur l'ouvrait,
et permet de lire ce qui est affiché, de remplir le formulaire et de cliquer sur « Price ».

Les téléchargements (Yahoo Finance, BCE) sont remplacés par des données fictives :
les tests passent hors ligne et donnent toujours le même résultat.
"""

from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from pricer import market_data, Market, CapitalProtectedNote, BarrierReverseConvertible

# Chemin absolu de app.py, construit depuis l'emplacement de ce fichier (tests/ -> dossier du projet).
# Un simple "app.py" serait cherché dans tests/ par les versions récentes de Streamlit.
APP = str(Path(__file__).resolve().parent.parent / "app.py")

ACTION_FICTIVE = {"spot": 50.0, "vol": 0.25, "div_yield": 0.02, "dividendes_12m": 1.0, "date": "2026-12-07",
                  "devise": "EUR", "devise_cotation": "EUR"}
COURBE_FICTIVE = ({0.5: 0.02, 1: 0.025, 5: 0.03, 10: 0.035}, "2026-12-07")
RESULTAT_ACCOR = [{"ticker": "AC.PA", "nom": "Accor", "place": "Paris", "devise": "EUR", "devise_cotation": "EUR"}]


@pytest.fixture
def donnees_fictives(monkeypatch):
    monkeypatch.setattr(market_data, "fetch_equity_data", lambda ticker: dict(ACTION_FICTIVE))
    monkeypatch.setattr(market_data, "fetch_ecb_curve", lambda timeout=10: COURBE_FICTIVE)
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: RESULTAT_ACCOR)
    st.cache_data.clear()  # sinon le cache garderait les données d'un autre test


@pytest.fixture
def app(donnees_fictives):
    """L'app, avec Accor choisi dans la barre de recherche (données fictives)."""
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_input(key="requete").input("accor").run()
    return at


def champ(at, libelle):
    """
    Champ de marché du bandeau (commun aux trois produits), retrouvé par son libellé.
    (Sa clé contient l'heure des données de marché, qui change d'un test à l'autre.)
    """
    return next(n for n in at.number_input if n.key.startswith("mkt_") and n.label.startswith(libelle))


def metriques(at):
    """
    {libellé: valeur} de la grille de résultats (étape 11b : une grille HTML compacte, plus de st.metric).
    Vide tant que rien n'est pricé.
    """
    import html
    import re
    grilles = [m.value for m in at.markdown if 'class="grille-resultat"' in m.value]
    cases = re.findall(r'<div class="libelle">(.*?)</div><div class="valeur">(.*?)</div>', "".join(grilles))
    return {html.unescape(libelle): html.unescape(valeur) for libelle, valeur in cases}


def metrique(at, libelle):
    """Valeur affichée d'un résultat, retrouvée par son libellé."""
    return metriques(at)[libelle]


def en_nombre(texte):
    """'84,12 %' -> 0.8412"""
    return float(texte.replace(" %", "").replace(",", ".")) / 100


FORMULAIRES = {"form_cpn": "Note à capital garanti", "form_brc": "Reverse convertible",
               "form_ac": "Autocall"}


def cliquer_price(at, formulaire):
    """Choisit le produit puis clique sur « Price » dans son formulaire (form_cpn, form_brc ou form_ac)."""
    if at.radio(key="produit").value != FORMULAIRES[formulaire]:
        at.radio(key="produit").set_value(FORMULAIRES[formulaire]).run()
    bouton = next(b for b in at.button if b.form_id == formulaire)
    bouton.click().run()
    assert not at.exception


def test_app_se_lance_et_affiche_les_donnees(app):
    assert not app.exception
    assert app.radio(key="produit").options == ["Note à capital garanti", "Reverse convertible", "Autocall"]
    tableau = app.dataframe[0].value
    assert "50,00 EUR" in tableau["Valeur"].tolist()
    assert "Yahoo Finance" in tableau["Source"].iloc[0]
    assert "historique" in app.warning[0].value  # message vol historique / implicite


def test_pas_de_calcul_avant_le_clic(app):
    assert "Participation au pair" not in metriques(app)


def test_price_note_capital_garanti(app):
    cliquer_price(app, "form_cpn")
    # Même calcul que l'app : taux de la courbe à 5 ans = 3 %, spread 50 bp, marge 1 %
    marche = Market(spot=50.0, rate=0.03, div_yield=0.02, vol=0.25, funding_spread=0.005)
    attendu = CapitalProtectedNote(maturity=5).fair_participation(marche, margin=0.01)
    assert en_nombre(metrique(app, "Participation au pair")) == pytest.approx(attendu, abs=1e-4)


def test_taux_interpole_a_la_maturite(app):
    """Reverse convertible 1 an : le taux doit être celui de la courbe à 1 an (2,5 %)."""
    cliquer_price(app, "form_brc")
    marche = Market(spot=50.0, rate=0.025, div_yield=0.02, vol=0.25, funding_spread=0.005)
    attendu = BarrierReverseConvertible(maturity=1.0).fair_coupon(marche, margin=0.01)
    assert en_nombre(metrique(app, "Coupon au pair")) == pytest.approx(attendu, abs=1e-4)


def test_vol_saisie_a_la_main(app):
    """La vol modifiée dans le formulaire est bien utilisée : plus de vol, plus de coupon."""
    cliquer_price(app, "form_brc")
    coupon_avant = en_nombre(metrique(app, "Coupon au pair"))
    champ(app, "Vol (").set_value(40.0)
    cliquer_price(app, "form_brc")
    assert en_nombre(metrique(app, "Coupon au pair")) > coupon_avant


def test_autocall(app):
    cliquer_price(app, "form_ac")
    coupon = en_nombre(metrique(app, "Coupon au pair"))
    assert 0 < coupon < 0.5
    assert np.isfinite(float(metrique(app, "Delta").replace(",", ".")))


def test_calendrier_de_l_autocall_en_tableau(app):
    """Étape 9b : le calendrier est un tableau (plus un graphique), téléchargeable en CSV et en Excel."""
    app.radio(key="produit").set_value("Autocall").run()
    app.number_input(key="ac_non_rappel").set_value(4)
    cliquer_price(app, "form_ac")
    calendrier = next(d.value for d in app.dataframe if "Événement" in d.value.columns)
    assert len(calendrier) == 1 + 20  # strike + 5 ans d'observations trimestrielles
    assert calendrier["Événement"].tolist()[1:5] == ["Observation coupon"] * 4
    assert calendrier["Barrière de rappel"].iloc[1:5].tolist() == [""] * 4  # case vide, pas « None »
    assert calendrier["Barrière de rappel"].iloc[5] == "100,00 %"
    assert calendrier["Barrière de protection"].iloc[-1] == "60,00 %"
    assert app.get("download_button")[0].proto.label == "Télécharger en CSV"
    assert app.get("download_button")[1].proto.label == "Télécharger en Excel"


def test_app_fonctionne_sans_internet(monkeypatch):
    """
    Si Yahoo et la BCE ne répondent pas : l'app ne plante pas, les champs de marché restent vides
    (pas de valeurs inventées) et le pricing marche une fois spot, vol et dividende saisis à la main.
    """
    def erreur(*args, **kwargs):
        raise OSError("pas de réseau")
    monkeypatch.setattr(market_data, "fetch_equity_data", erreur)
    monkeypatch.setattr(market_data, "fetch_ecb_curve", erreur)
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: RESULTAT_ACCOR)
    st.cache_data.clear()

    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_input(key="requete").input("accor").run()
    assert not at.exception
    assert any("indisponible" in e.value for e in at.error)
    assert champ(at, "Spot").value is None
    cliquer_price(at, "form_cpn")
    assert any("Données manquantes" in e.value and "spot, vol, dividende" in e.value for e in at.error)
    assert not metriques(at)
    champ(at, "Spot").set_value(50.0)
    champ(at, "Vol").set_value(25.0)
    champ(at, "Dividende").set_value(2.0).run()
    cliquer_price(at, "form_cpn")
    assert metrique(at, "Participation au pair")


def test_le_produit_choisi_reste_affiche_apres_price(app):
    """Après « Price », on reste sur le produit choisi (bug des onglets st.tabs)."""
    cliquer_price(app, "form_ac")
    assert app.radio(key="produit").value == "Autocall"
    assert metrique(app, "Coupon au pair")


RESULTATS_FICTIFS = [
    {"ticker": "VOD.L", "nom": "Vodafone Group", "place": "London", "devise_cotation": "GBp", "devise": "GBP"},
    {"ticker": "VOD", "nom": "Vodafone Group", "place": "NASDAQ", "devise_cotation": "USD", "devise": "USD"},
]


def test_recherche_d_un_sous_jacent(app, monkeypatch):
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: RESULTATS_FICTIFS)
    monkeypatch.setattr(market_data, "fetch_equity_data",
                        lambda ticker: dict(ACTION_FICTIVE, spot=1.08, devise="GBP", devise_cotation="GBp"))
    app.text_input(key="requete").input("").run()
    assert not app.exception
    assert any("**Aucun sous-jacent**" in m.value for m in app.markdown)  # recherche vide : rien de choisi

    app.text_input(key="requete").input("vodafone").run()
    assert not app.exception
    assert app.selectbox(key="choix_sous_jacent").options == [
        "VOD.L · London · GBP (cotée en GBp) — Vodafone Group",
        "VOD · NASDAQ · USD — Vodafone Group",
    ]
    assert "1,08 GBP" in app.dataframe[0].value["Valeur"].tolist()
    # Sous-jacent en GBP, produit en GBP : pas de courbe automatique, le taux est à saisir
    assert any("Pas de courbe de taux automatique en GBP" in w.value for w in app.warning)
    cliquer_price(app, "form_cpn")
    assert any("Taux sans risque GBP manquant" in e.value for e in app.error)
    assert not metriques(app)
    assert [e.label for e in app.expander] == ["Sources des données"]  # le bandeau reste affiché
    app.number_input(key="mkt_taux").set_value(4.0)
    cliquer_price(app, "form_cpn")
    assert metrique(app, "Participation au pair")
    assert any("saisie manuelle" in c.value for c in app.caption)


def test_recherche_sans_resultat(app, monkeypatch):
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: [])
    app.text_input(key="requete").input("zzzz").run()
    assert not app.exception
    assert "Aucune action" in app.warning[0].value


def test_pas_d_avertissement_devise_pour_une_action_en_euros(app):
    assert not any("taux en euros" in w.value for w in app.warning)


def test_taux_saisi_a_la_main(app):
    """Le taux saisi dans le formulaire remplace la courbe BCE (ex : sous-jacent hors zone euro)."""
    app.number_input(key="mkt_taux").set_value(4.0)
    cliquer_price(app, "form_cpn")
    marche = Market(spot=50.0, rate=0.04, div_yield=0.02, vol=0.25, funding_spread=0.005)
    attendu = CapitalProtectedNote(maturity=5).fair_participation(marche, margin=0.01)
    assert en_nombre(metrique(app, "Participation au pair")) == pytest.approx(attendu, abs=1e-4)
    assert any("saisie manuelle" in c.value for c in app.caption)


def test_affichage_du_dernier_cours_differe(app, monkeypatch):
    monkeypatch.setattr(market_data, "fetch_equity_data", lambda ticker: dict(
        ACTION_FICTIVE, spot=50.5, cloture=50.0, source_spot="dernier cours",
        heure_spot="2026-12-08T15:12:00+01:00"))
    st.cache_data.clear()
    app.run()
    assert not app.exception
    tableau = app.dataframe[0].value
    lignes = dict(zip(tableau["Paramètre"], zip(tableau["Valeur"], tableau["Date"])))
    assert lignes["Spot — dernier cours (différé)"] == ("50,50 EUR", "08/12 15:12 UTC+1")
    assert lignes["Dernière clôture"] == ("50,00 EUR", "07/12/2026")
    assert champ(app, "Spot").value == 50.5  # le formulaire part du dernier cours
    assert any("clôture officiel" in c.value for c in app.caption)


def test_affichage_si_seulement_la_cloture(app):
    lignes = app.dataframe[0].value["Paramètre"].tolist()
    assert "Spot — dernière clôture" in lignes


def test_autocall_non_rappel_et_step_down(app):
    """Non-rappel d'un an et step-down : premier rappel à 1,25 an de l'ancrage (strike + 14 jours)."""
    cliquer_price(app, "form_ac")
    coupon_simple = en_nombre(metrique(app, "Coupon au pair"))
    app.number_input(key="ac_non_rappel").set_value(4)
    app.number_input(key="ac_step_down").set_value(2.0)
    cliquer_price(app, "form_ac")
    assert metrique(app, "Premier rappel possible") == "1,29 an"  # 14/365 + 1,25 = 1,288 an depuis le strike
    assert 0 < en_nombre(metrique(app, "Coupon au pair")) != coupon_simple



def test_autocall_athena(app):
    """Athena : champs propres (barrière de coupon finale, pas de mémoire), coupon plus haut que le Phoenix."""
    cliquer_price(app, "form_ac")
    coupon_phoenix = en_nombre(metrique(app, "Coupon au pair"))
    app.radio(key="ac_type").set_value("Athena").run()
    assert not app.exception
    assert not app.checkbox(key="ac_oxygene").value  # barrière finale = dernière barrière de rappel
    assert not [s for s in app.slider if s.key in ("ac_barriere_finale", "ac_coupon")]
    assert not [c for c in app.checkbox if c.key == "ac_mem"]  # pas d'effet mémoire à régler
    assert not metriques(app)  # pas encore pricé : le résultat Phoenix n'est pas affiché
    cliquer_price(app, "form_ac")
    assert any("Autocall Athena" in c.value for c in app.caption)
    assert en_nombre(metrique(app, "Coupon au pair")) > coupon_phoenix
    # Retour au Phoenix : son résultat est toujours là
    app.radio(key="ac_type").set_value("Phoenix").run()
    assert en_nombre(metrique(app, "Coupon au pair")) == coupon_phoenix



def test_autocall_airbag(app):
    """L'airbag sur le capital (renommé à l'étape 9c) fait baisser le coupon au pair."""
    cliquer_price(app, "form_ac")
    coupon_sans = en_nombre(metrique(app, "Coupon au pair"))
    app.checkbox(key="ac_airbag").check()
    cliquer_price(app, "form_ac")
    assert en_nombre(metrique(app, "Coupon au pair")) < coupon_sans



def test_autocall_protection_quotidienne(app):
    """Barrière quotidienne : coupon au pair plus élevé qu'avec la barrière à maturité."""
    cliquer_price(app, "form_ac")
    coupon_europeen = en_nombre(metrique(app, "Coupon au pair"))
    app.radio(key="ac_prot_type").set_value("Quotidienne")
    cliquer_price(app, "form_ac")
    assert any("protection quotidienne" in c.value for c in app.caption)
    assert en_nombre(metrique(app, "Coupon au pair")) > coupon_europeen


def test_autocall_airbag_et_quotidienne_refuses(app):
    cliquer_price(app, "form_ac")  # un premier résultat, qui ne doit pas rester affiché sous l'erreur
    app.checkbox(key="ac_airbag").check()
    app.radio(key="ac_prot_type").set_value("Quotidienne")
    cliquer_price(app, "form_ac")
    assert any("airbag" in e.value for e in app.error)
    assert not metriques(app)



def test_autocall_strike_futur(app):
    """Strike dans 6 mois : delta nul, mention dans l'en-tête, taux lu à 6 mois + maturité."""
    from datetime import date, timedelta
    app.radio(key="produit").set_value("Autocall").run()
    app.date_input(key="ac_strike").set_value(date.today() + timedelta(days=182))
    cliquer_price(app, "form_ac")
    assert any("strike le" in c.value for c in app.caption)
    assert en_nombre(metrique(app, "Delta")) == 0


def test_autocall_best_strike(app):
    """
    Étapes 9d et 10b : best strike mensuel jusqu'à une date de fin à 6 mois. Le calendrier part du
    dernier fixing ; la 1re observation tombe 3 mois après.
    """
    from datetime import date
    from pricer.calendars import calendrier_du_ticker
    from pricer.schedule import ajouter_mois, fixings_best_strike
    paris = calendrier_du_ticker("AC.PA")
    app.radio(key="produit").set_value("Autocall").run()
    app.selectbox(key="ac_best_strike").set_value("Mensuel").run()
    fin = ajouter_mois(date.today(), 6)
    app.date_input(key="ac_fin_best_strike").set_value(fin).run()
    cliquer_price(app, "form_ac")
    assert not app.error
    fixings = fixings_best_strike(fin, "monthly", paris)
    ancrage = fixings[-1]
    assert any(f"best strike mensuel jusqu'au {ancrage:%d/%m/%Y} ({len(fixings)} fixings)" in c.value
               and f"calendrier à partir du {ancrage:%d/%m/%Y}" in c.value for c in app.caption)
    calendrier = next(d.value for d in app.dataframe if "Événement" in d.value.columns)
    evenements = calendrier["Événement"].tolist()
    n = len(fixings) - 1  # le premier fixing est le strike
    assert calendrier["Date"].iloc[0] == f"{fixings[0]:%d/%m/%Y}"
    assert evenements[1:1 + n] == ["Fixing best strike"] * n
    assert calendrier["Date"].iloc[1:1 + n].tolist() == [f"{j:%d/%m/%Y}" for j in fixings[1:]]
    assert evenements[1 + n] == "Observation coupon + rappel"
    assert calendrier["Date"].iloc[1 + n] == f"{paris.jour_ouvre_suivant(ajouter_mois(ancrage, 3)):%d/%m/%Y}"
    assert 0 < en_nombre(metrique(app, "Coupon au pair")) < 0.5


def test_autocall_calendrier_a_j_plus_14(app):
    """Strike aujourd'hui, sans best strike : le calendrier commence à J+14."""
    from datetime import date, timedelta
    cliquer_price(app, "form_ac")
    ancrage = date.today() + timedelta(days=14)
    assert any(f"calendrier à partir du {ancrage:%d/%m/%Y}" in c.value for c in app.caption)



# --- Étape 7 : devises et quanto ------------------------------------------------------
COURBE_USD = ({0.5: 0.044, 1: 0.045, 5: 0.047, 10: 0.049}, "2026-12-08")
RESULTAT_APPLE = [{"ticker": "AAPL", "nom": "Apple Inc.", "place": "NASDAQ", "devise": "USD", "devise_cotation": "USD"}]


@pytest.fixture
def app_apple(app, monkeypatch):
    """Apple (USD) choisi par la recherche, courbe du Trésor et données quanto fictives."""
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: RESULTAT_APPLE)
    monkeypatch.setattr(market_data, "fetch_equity_data",
                        lambda ticker: dict(ACTION_FICTIVE, spot=200.0, devise="USD", devise_cotation="USD"))
    monkeypatch.setattr(market_data, "fetch_treasury_curve", lambda: COURBE_USD)
    monkeypatch.setattr(market_data, "fetch_quanto_data", lambda t, d, p: {
        "rho": 0.3, "vol_fx": 0.08, "jours": 252, "paire": "USDEUR=X", "date": "2026-12-08"})
    st.cache_data.clear()
    app.text_input(key="requete").input("apple").run()
    assert not app.exception
    return app


def test_sous_jacent_usd_courbe_du_tresor(app_apple):
    """Produit en USD : courbe du Trésor, pas d'avertissement de taux, pricing au taux USD à 5 ans."""
    tableau = app_apple.dataframe[0].value
    assert "Taux sans risque USD" in tableau["Paramètre"].tolist()
    assert "courbe du Trésor américain" in tableau["Source"].tolist()
    assert not any("Pas de courbe" in w.value for w in app_apple.warning)
    cliquer_price(app_apple, "form_cpn")
    marche = Market(spot=200.0, rate=0.047, div_yield=0.02, vol=0.25, funding_spread=0.005)
    attendu = CapitalProtectedNote(maturity=5).fair_participation(marche, margin=0.01)
    assert en_nombre(metrique(app_apple, "Participation au pair")) == pytest.approx(attendu, abs=1e-4)


def test_produit_quanto_en_eur(app_apple):
    """
    Apple payé en EUR : actualisation au taux EUR, dividende quanto-ajusté
    q' = q + r_EUR - r_USD + rho × vol × vol_fx.
    """
    app_apple.radio(key="devise_produit_USD").set_value("EUR").run()
    assert not app_apple.exception
    parametres = app_apple.dataframe[0].value["Paramètre"].tolist()
    assert {"Taux sans risque EUR", "Taux sans risque USD", "Corrélation action / change",
            "Vol du change"} <= set(parametres)
    assert any("quanto" in i.value for i in app_apple.info)
    cliquer_price(app_apple, "form_cpn")
    r_eur, r_usd = 0.03, 0.047  # courbes fictives à 5 ans
    q_quanto = market_data.quanto_div_yield(0.02, r_usd, r_eur, 0.3, 0.25, 0.08)
    marche = Market(spot=200.0, rate=r_eur, div_yield=q_quanto, vol=0.25, funding_spread=0.005)
    attendu = CapitalProtectedNote(maturity=5).fair_participation(marche, margin=0.01)
    assert en_nombre(metrique(app_apple, "Participation au pair")) == pytest.approx(attendu, abs=1e-4)
    assert any("quanto : taux USD" in c.value for c in app_apple.caption)


def test_quanto_rho_saisi_a_la_main(app_apple):
    """rho et la vol du change sont modifiables ; rho = 0 : seul l'écart de taux joue."""
    app_apple.radio(key="devise_produit_USD").set_value("EUR").run()
    champ(app_apple, "Corrélation").set_value(0.0)
    cliquer_price(app_apple, "form_cpn")
    q_quanto = 0.02 + 0.03 - 0.047
    marche = Market(spot=200.0, rate=0.03, div_yield=q_quanto, vol=0.25, funding_spread=0.005)
    attendu = CapitalProtectedNote(maturity=5).fair_participation(marche, margin=0.01)
    assert en_nombre(metrique(app_apple, "Participation au pair")) == pytest.approx(attendu, abs=1e-4)



def test_champs_mis_a_jour_quand_les_donnees_changent(app, monkeypatch):
    """
    Données rafraîchies (nouveau cours, nouvelle vol) : les champs pré-remplis repartent des
    nouvelles valeurs, même si l'utilisateur ne les a pas touchés. Avec Streamlit récent, une
    clé de widget inchangée garderait l'ancienne valeur.
    """
    assert champ(app, "Spot").value == 50.0
    monkeypatch.setattr(market_data, "fetch_equity_data", lambda ticker: dict(
        ACTION_FICTIVE, spot=52.0, vol=0.30, source_spot="dernier cours", heure_spot="2026-12-09T10:05:00+01:00"))
    st.cache_data.clear()
    app.run()
    assert champ(app, "Spot").value == 52.0
    assert champ(app, "Vol (").value == 30.0



# --- Étape 9a : interface ---------------------------------------------------------------

def test_page_complete_sans_recherche(donnees_fictives):
    """
    Étape 11a : dès l'arrivée, toute la page est visible (bandeau, produit, paramètres, Price), sans erreur,
    avec des champs de marché vides et aucun calcul lancé.
    """
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and not at.error
    assert at.radio(key="produit").value == "Note à capital garanti"
    assert at.slider(key="cpn_mat").value == 5  # paramètres du produit : valeurs par défaut
    assert [b.label for b in at.button] == ["Price"]
    marche = {n.label: n.value for n in at.number_input if n.key.startswith("mkt_")}
    assert marche["Spot (EUR)"] is None and marche["Vol (%)"] is None
    assert marche["Dividende (%)"] is None and marche["Taux EUR (%)"] is None
    assert marche["Spread (bp)"] == 50 and marche["Marge (%)"] == 1.0  # paramètres de structuration
    assert not metriques(at)
    assert any("**Aucun sous-jacent**" in m.value for m in at.markdown)
    assert any("Choisissez d'abord un sous-jacent" in c.value for c in at.caption)  # le bouton dit quoi faire

def test_sous_jacent_en_tete_des_donnees_de_marche(app):
    tableau = app.dataframe[0].value
    assert tableau["Paramètre"].tolist()[:4] == ["Sous-jacent", "Ticker", "Place de cotation", "Devise"]
    assert tableau["Valeur"].tolist()[:4] == ["Accor", "AC.PA", "Paris", "EUR"]


def test_devise_de_cotation_affichee(app, monkeypatch):
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: [
        {"ticker": "VOD.L", "nom": "Vodafone Group", "place": "London", "devise": "GBP", "devise_cotation": "GBp"}])
    monkeypatch.setattr(market_data, "fetch_equity_data",
                        lambda ticker: dict(ACTION_FICTIVE, spot=1.08, devise="GBP", devise_cotation="GBp"))
    st.cache_data.clear()
    app.text_input(key="requete").input("vodafone").run()
    assert app.dataframe[0].value["Valeur"].tolist()[3] == "GBP (cotée en GBp)"


def test_mise_en_page_de_haut_en_bas(app):
    """
    Étape 10a : pas de barre latérale ; de haut en bas : le bandeau (recherche, données de marché, sources),
    le choix du produit et son formulaire, puis le résultat.
    """
    cliquer_price(app, "form_cpn")
    assert not app.sidebar.children  # barre latérale vide
    # Éléments de la page dans l'ordre d'affichage
    elements = list(app.main)
    ordre = [(e.type, getattr(e, "key", None) or getattr(e, "label", None)) for e in elements]
    position_grille = next(i for i, e in enumerate(elements)  # grille des résultats
                           if e.type == "markdown" and 'class="grille-resultat"' in e.value)
    def position(type_element, cle=""):
        return next(i for i, (t, k) in enumerate(ordre) if t == type_element and str(k).startswith(cle))
    assert (position("text_input", "requete") < position("number_input", "mkt_spot")
            < position("expander", "Sources des données") < position("radio", "produit")
            < position("slider", "cpn_mat") < position_grille)




# --- Étape 9c : effet airbag / oxygène sur l'Athena --------------------------------------

def test_oxygene_seulement_pour_l_athena(app):
    app.radio(key="produit").set_value("Autocall").run()
    assert not [c for c in app.checkbox if c.key == "ac_oxygene"]  # Phoenix : pas d'option
    assert app.checkbox(key="ac_airbag").label.startswith("Airbag sur le capital")


def test_barriere_finale_apparait_des_que_la_case_est_cochee(app):
    """Case hors du formulaire : le champ apparaît sans clic sur Price, juste sous la case."""
    app.radio(key="produit").set_value("Autocall").run()
    app.radio(key="ac_type").set_value("Athena").run()
    app.checkbox(key="ac_oxygene").check().run()
    assert app.slider(key="ac_barriere_finale").value == 70
    cases = [e.key for e in app.main if e.type in ("checkbox", "slider")]
    position = cases.index("ac_oxygene")
    assert cases[position + 1:position + 3] == ["ac_barriere_finale", "ac_airbag"]
    assert not metriques(app)  # rien n'a été pricé


def test_oxygene_fait_baisser_le_coupon_dans_l_app(app):
    app.radio(key="produit").set_value("Autocall").run()
    app.radio(key="ac_type").set_value("Athena").run()
    cliquer_price(app, "form_ac")
    coupon_sans = en_nombre(metrique(app, "Coupon au pair"))
    app.checkbox(key="ac_oxygene").check().run()
    app.slider(key="ac_barriere_finale").set_value(60)
    cliquer_price(app, "form_ac")
    assert any("barrière finale abaissée à 60 %" in c.value for c in app.caption)
    assert en_nombre(metrique(app, "Coupon au pair")) < coupon_sans
    calendrier = next(d.value for d in app.dataframe if "Événement" in d.value.columns)
    assert calendrier["Barrière de coupon"].iloc[-1] == "60,00 %"  # barrière finale dans le calendrier


def test_barriere_finale_au_dessus_du_rappel_refusee(app):
    app.radio(key="produit").set_value("Autocall").run()
    app.radio(key="ac_type").set_value("Athena").run()
    app.checkbox(key="ac_oxygene").check().run()
    app.slider(key="ac_barriere_finale").set_value(90)
    app.slider(key="ac_rappel").set_value(80)
    cliquer_price(app, "form_ac")
    assert any("barrière finale" in e.value and "plus basse" in e.value for e in app.error)
    assert not metriques(app)



# --- Étape 9e : jours de bourse et dates de best strike choisies ---------------------------

def ouvrir_dates_choisies(app, mois=1):
    """Autocall, best strike sur dates choisies, fin dans `mois` mois."""
    from datetime import date
    from pricer.schedule import ajouter_mois
    app.radio(key="produit").set_value("Autocall").run()
    app.selectbox(key="ac_best_strike").set_value("Dates choisies").run()
    app.date_input(key="ac_fin_best_strike").set_value(ajouter_mois(date.today(), mois)).run()


def cases_de_fixing(app):
    """{date: case à cocher} du calendrier des dates choisies."""
    from datetime import date
    return {date.fromisoformat(c.key.rsplit("_", 1)[1]): c for c in app.checkbox
            if c.key and c.key.startswith("ac_fixing_XPAR_")}


def test_calendrier_des_dates_choisies_sans_clic_sur_price(app):
    """Le calendrier apparaît tout de suite ; les jours de fermeture de la bourse sont grisés."""
    from pricer.calendars import calendrier_du_ticker
    ouvrir_dates_choisies(app)
    cases = cases_de_fixing(app)
    assert len(cases) >= 28  # un mois de jours, d'aujourd'hui à la date de fin
    paris = calendrier_du_ticker("AC.PA")
    for jour, case in cases.items():
        assert case.disabled == (not paris.est_ouvert(jour))  # fermé <=> impossible à cocher
    assert any(c.disabled for c in cases.values())  # au moins les week-ends
    assert not metriques(app)


def test_jour_ferie_jamais_propose(app):
    """Si Noël (fermé à Paris) est dans la période, sa case est grisée."""
    from datetime import date
    ouvrir_dates_choisies(app, 6)
    cases = cases_de_fixing(app)
    noels = [j for j in cases if (j.month, j.day) in ((12, 25), (1, 1), (5, 1)) and j.weekday() < 5]
    assert all(cases[j].disabled for j in noels)


def test_pricing_avec_dates_choisies(app):
    """Trois dates cochées : la première est le strike, les deux autres des fixings de best strike."""
    ouvrir_dates_choisies(app)
    ouvertes = sorted(j for j, c in cases_de_fixing(app).items() if not c.disabled)
    for jour in (ouvertes[2], ouvertes[5], ouvertes[10]):
        cases_de_fixing(app)[jour].check().run()
    cliquer_price(app, "form_ac")
    assert any(f"best strike dates choisies jusqu'au {ouvertes[10]:%d/%m/%Y} (3 fixings)" in c.value
               and f"strike le {ouvertes[2]:%d/%m/%Y}" in c.value for c in app.caption)
    calendrier = next(d.value for d in app.dataframe if "Événement" in d.value.columns)
    assert calendrier["Date"].iloc[0] == f"{ouvertes[2]:%d/%m/%Y}"
    fixings = calendrier[calendrier["Événement"] == "Fixing best strike"]["Date"].tolist()
    assert fixings == [f"{ouvertes[5]:%d/%m/%Y}", f"{ouvertes[10]:%d/%m/%Y}"]
    assert any("Euronext Paris (XPAR)" in c.value for c in app.caption)


def test_dates_choisies_sans_aucune_date_refuse(app):
    ouvrir_dates_choisies(app)
    cliquer_price(app, "form_ac")
    assert any("choisissez au moins une date" in e.value for e in app.error)
    assert not metriques(app)



# --- Étape 10a : bandeau du haut ------------------------------------------------------------

def test_bandeau_identite_du_sous_jacent(app):
    assert any("**Accor**" in m.value and "`AC.PA`" in m.value and "Paris" in m.value and "EUR" in m.value
               for m in app.markdown)


def test_bandeau_tous_les_champs_de_marche(app):
    libelles = [n.label for n in app.number_input if n.key.startswith("mkt_")]
    assert libelles == ["Spot (EUR)", "Vol (%)", "Dividende (%)", "Taux EUR (%)", "Spread (bp)", "Marge (%)"]
    assert any("Dernier cours (différé)" in c.value or "Clôture du" in c.value for c in app.caption)


def test_bandeau_quanto(app_apple):
    app_apple.radio(key="devise_produit_USD").set_value("EUR").run()
    libelles = [n.label for n in app_apple.number_input if n.key.startswith("mkt_")]
    assert {"Taux USD (%)", "Corrélation ρ", "Vol du change (%)"} <= set(libelles)


def test_champs_de_marche_communs_aux_produits(app):
    """Un spot saisi une fois dans le bandeau sert à tous les produits."""
    champ(app, "Spot").set_value(60.0).run()
    cliquer_price(app, "form_cpn")
    assert any("spot 60,00 EUR" in c.value for c in app.caption)
    cliquer_price(app, "form_ac")
    assert any("spot 60,00 EUR" in c.value and "Autocall" in c.value for c in app.caption)


def test_sources_des_donnees_dans_l_encadre_depliable(app):
    encadre = app.expander[0]
    assert encadre.label == "Sources des données"
    tableau = encadre.dataframe[0].value
    assert {"Paramètre", "Valeur", "Source", "Date"} <= set(tableau.columns)
    assert "Yahoo Finance — 1 an de clôtures" in tableau["Source"].tolist()



# --- Étape 10b : fin du best strike choisie sur un calendrier ------------------------------

def test_fin_du_best_strike_limitee_a_12_mois(app):
    from datetime import date
    from pricer.calendars import calendrier_du_ticker
    from pricer.schedule import ajouter_mois, derniere_date_best_strike
    app.radio(key="produit").set_value("Autocall").run()
    app.selectbox(key="ac_best_strike").set_value("Quotidien").run()
    champ_fin = app.date_input(key="ac_fin_best_strike")
    assert champ_fin.min == date.today()
    assert champ_fin.max == derniere_date_best_strike(calendrier_du_ticker("AC.PA")) <= ajouter_mois(date.today(), 12)
    assert not [d for d in app.date_input if d.key == "ac_strike"]  # le strike est le premier fixing


def test_sans_best_strike_date_de_strike_classique(app):
    app.radio(key="produit").set_value("Autocall").run()
    assert app.selectbox(key="ac_best_strike").value == "Aucun"
    assert app.date_input(key="ac_strike") is not None
    assert not [d for d in app.date_input if d.key == "ac_fin_best_strike"]


def test_mensuel_par_defaut_deux_mois_trois_fixings(app):
    """Fin par défaut : dans 2 mois ; en mensuel, 3 fixings (aujourd'hui, dans 1 mois, dans 2 mois)."""
    from datetime import date
    from pricer.calendars import calendrier_du_ticker
    from pricer.schedule import fixings_best_strike
    app.radio(key="produit").set_value("Autocall").run()
    app.selectbox(key="ac_best_strike").set_value("Mensuel").run()
    fin = app.date_input(key="ac_fin_best_strike").value
    fixings = fixings_best_strike(fin, "monthly", calendrier_du_ticker("AC.PA"))
    assert len(fixings) == 3
    assert any(f"**3 fixing(s)** du {fixings[0]:%d/%m/%Y}" in c.value for c in app.caption)


# --- Étape 10c : coupons de la note à capital garanti --------------------------------------

def participation_au_pair(app):
    cliquer_price(app, "form_cpn")
    assert not app.error
    return en_nombre(metrique(app, "Participation au pair"))


def test_cases_de_coupons_hors_du_formulaire(app):
    """Cocher une case fait apparaître les champs tout de suite, sans clic sur Price."""
    assert not [n for n in app.number_input if n.key == "cpn_taux_garanti"]
    app.checkbox(key="cpn_ajout_garantis").check().run()
    assert app.number_input(key="cpn_taux_garanti") and app.number_input(key="cpn_nb_garantis")
    assert not [r for r in app.radio if r.key == "cpn_resoudre"]  # seulement avec un coupon conditionnel
    app.checkbox(key="cpn_ajout_conditionnel").check().run()
    assert app.slider(key="cpn_barriere") and app.radio(key="cpn_resoudre")
    assert not metriques(app)  # aucun pricing lancé


def test_sans_coupon_participation_inchangee(app):
    sans = participation_au_pair(app)
    app.checkbox(key="cpn_ajout_garantis").check().run()
    app.checkbox(key="cpn_ajout_garantis").uncheck().run()
    assert participation_au_pair(app) == sans


def test_coupons_garantis_baissent_la_participation(app):
    sans = participation_au_pair(app)
    app.checkbox(key="cpn_ajout_garantis").check().run()
    avec_deux = participation_au_pair(app)
    app.number_input(key="cpn_nb_garantis").set_value(4)  # champ du formulaire : pris au clic sur Price
    avec_quatre = participation_au_pair(app)
    assert sans > avec_deux > avec_quatre
    assert metrique(app, "Coupons garantis")


def test_resoudre_le_coupon_conditionnel(app):
    app.checkbox(key="cpn_ajout_conditionnel").check().run()
    app.radio(key="cpn_resoudre").set_value("Coupon conditionnel").run()
    assert app.number_input(key="cpn_participation")
    assert not [n for n in app.number_input if n.key == "cpn_taux_cond"]
    cliquer_price(app, "form_cpn")
    assert not app.error
    coupon_80 = en_nombre(metrique(app, "Coupon conditionnel au pair").removesuffix(" / an"))
    app.slider(key="cpn_barriere").set_value(100)
    cliquer_price(app, "form_cpn")
    coupon_100 = en_nombre(metrique(app, "Coupon conditionnel au pair").removesuffix(" / an"))
    assert 0 < coupon_80 < coupon_100


def test_coupon_a_memoire_en_monte_carlo(app):
    app.checkbox(key="cpn_ajout_conditionnel").check().run()
    app.checkbox(key="cpn_memoire").check()
    cliquer_price(app, "form_cpn")
    assert not app.error
    assert any("Monte Carlo" in c.value and "coupon à mémoire" in c.value for c in app.caption)
    assert metrique(app, "Coupons conditionnels")


def test_trop_de_coupons_garantis_refuse(app):
    app.checkbox(key="cpn_ajout_garantis").check().run()
    app.number_input(key="cpn_nb_garantis").set_value(8)  # maturité 5 ans, coupons annuels : 5 dates
    cliquer_price(app, "form_cpn")
    assert any("entre 0 et 5" in e.value for e in app.error)
    assert not metriques(app)



# --- Étape 11a : page complète dès l'arrivée ----------------------------------------------

def test_tous_les_produits_visibles_sans_sous_jacent(donnees_fictives):
    at = AppTest.from_file(APP, default_timeout=120).run()
    for produit, cle in [("Reverse convertible", "brc_bar"), ("Autocall", "ac_rappel")]:
        at.radio(key="produit").set_value(produit).run()
        assert not at.exception and not at.error
        assert at.slider(key=cle) is not None
        assert [b.label for b in at.button] == ["Price"]


def test_price_sans_sous_jacent_dit_quoi_faire(donnees_fictives):
    at = AppTest.from_file(APP, default_timeout=120).run()
    cliquer_price(at, "form_cpn")
    assert any("Choisissez un sous-jacent" in e.value for e in at.error)
    assert not metriques(at)


def test_pricing_avec_donnees_saisies_a_la_main(donnees_fictives):
    """Sans sous-jacent, on peut pricer en remplissant spot, vol et dividende (taux : courbe EUR)."""
    at = AppTest.from_file(APP, default_timeout=120).run()
    champ(at, "Spot").set_value(100.0)
    champ(at, "Vol").set_value(20.0)
    champ(at, "Dividende").set_value(1.0).run()
    cliquer_price(at, "form_cpn")
    assert not at.error
    assert 0 < en_nombre(metrique(at, "Participation au pair")) < 2
    assert any("données saisies à la main" in h.value for h in at.subheader)


def test_les_champs_se_remplissent_apres_le_choix(donnees_fictives):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert champ(at, "Spot").value is None
    at.text_input(key="requete").input("accor").run()
    assert champ(at, "Spot").value == 50.0
    assert champ(at, "Vol").value == 25.0
    assert champ(at, "Dividende").value == 2.0


# --- Étape 11b : interface compacte -------------------------------------------------------

def test_css_compact_injecte(app):
    styles = [m.value for m in app.markdown if m.value.startswith("<style>")]
    assert len(styles) == 1
    assert "padding-top" in styles[0] and ".grille-resultat" in styles[0]


@pytest.mark.parametrize("formulaire, premier", [("form_cpn", "Participation au pair"),
                                                 ("form_brc", "Coupon au pair"),
                                                 ("form_ac", "Coupon au pair")])
def test_resultats_en_grille_compacte_sans_st_metric(app, formulaire, premier):
    cliquer_price(app, formulaire)
    assert not app.metric  # plus de grosses métriques
    resultats = metriques(app)
    assert list(resultats)[0] == premier
    assert "Delta" in resultats or formulaire == "form_brc"
    assert len(resultats) >= 6


def test_explications_en_infobulle(app):
    cliquer_price(app, "form_cpn")
    grille = next(m.value for m in app.markdown if 'class="grille-resultat"' in m.value)
    assert 'title="Participation qui fait valoir la note 100 × (1 - marge)."' in grille
    assert grille.count('title="') == len(metriques(app))


def test_graphique_a_cote_du_resultat_et_calendrier_en_dessous(app):
    """Grille et graphique côte à côte (mêmes colonnes) ; le calendrier reste en dessous, pleine largeur."""
    cliquer_price(app, "form_ac")
    elements = list(app.main)
    types = [e.type for e in elements]
    grille = next(i for i, e in enumerate(elements) if e.type == "markdown" and 'class="grille-resultat"' in e.value)
    graphique = next(i for i, x in enumerate(types) if x in ("imgs", "image"))  # nom selon la version
    calendrier = next(i for i, e in enumerate(elements) if e.type in ("arrow_data_frame", "dataframe")
                      and "Événement" in e.value.columns)
    assert grille < graphique < calendrier


def test_libelles_courts_et_aide_en_infobulle(app):
    vol = champ(app, "Vol (")
    assert vol.label == "Vol (%)" and "historique" in vol.help


# --- Étape 13 : paniers -------------------------------------------------------------------

ACTIONS_PANIER = {
    "accor": {"ticker": "AC.PA", "nom": "Accor", "place": "Paris", "devise": "EUR", "devise_cotation": "EUR"},
    "sap": {"ticker": "SAP.DE", "nom": "SAP", "place": "XETRA", "devise": "EUR", "devise_cotation": "EUR"},
    "kering": {"ticker": "KER.PA", "nom": "Kering", "place": "Paris", "devise": "EUR", "devise_cotation": "EUR"},
    "apple": {"ticker": "AAPL", "nom": "Apple", "place": "NASDAQ", "devise": "USD", "devise_cotation": "USD"},
}
DONNEES_PANIER = {"AC.PA": dict(ACTION_FICTIVE), "SAP.DE": dict(ACTION_FICTIVE, spot=200.0, vol=0.30),
                  "KER.PA": dict(ACTION_FICTIVE, spot=300.0, vol=0.35),
                  "AAPL": dict(ACTION_FICTIVE, spot=180.0, devise="USD", devise_cotation="USD")}


@pytest.fixture
def app_panier(monkeypatch):
    """Panier Accor / SAP (worst-of), données et corrélation fictives."""
    monkeypatch.setattr(market_data, "search_underlyings", lambda requete: [ACTIONS_PANIER[requete.lower()]])
    monkeypatch.setattr(market_data, "fetch_equity_data", lambda ticker: dict(DONNEES_PANIER[ticker]))
    monkeypatch.setattr(market_data, "fetch_ecb_curve", lambda timeout=10: COURBE_FICTIVE)
    monkeypatch.setattr(market_data, "fetch_correlation",
                        lambda tickers: (np.full((len(tickers), len(tickers)), 0.5) + 0.5 * np.eye(len(tickers)), 251))
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input(key="requete").input("accor").run()
    at.selectbox(key="nb_actions").set_value(2).run()
    at.text_input(key="requete_2").input("sap").run()
    return at


def champs_panier(at, libelle):
    """Champs du tableau du panier (une ligne par action), dans l'ordre des actions."""
    return [n for n in at.number_input if n.key.startswith(f"mkt_{libelle}_")]


def test_une_action_par_defaut_pas_de_panier(app):
    assert app.selectbox(key="nb_actions").value == 1
    assert not [t for t in app.text_input if t.key == "requete_2"]


def test_panier_bandeau(app_panier):
    at = app_panier
    assert not at.exception and not at.error
    assert at.radio(key="type_panier").value == "Worst-of"
    assert [n.value for n in champs_panier(at, "spot")] == [50.0, 200.0]
    assert [n.value for n in champs_panier(at, "vol")] == [25.0, 30.0]
    rho = [n for n in at.number_input if n.key.startswith("mkt_rho_")]
    assert len(rho) == 1 and rho[0].value == 0.5  # triangle du haut seulement : la matrice reste symétrique
    assert any("**Worst-of** de 2 actions" in m.value for m in at.markdown)


@pytest.mark.parametrize("formulaire, premier", [("form_cpn", "Participation au pair"),
                                                 ("form_brc", "Coupon au pair"),
                                                 ("form_ac", "Coupon au pair")])
def test_panier_pricing_et_greeks_par_action(app_panier, formulaire, premier):
    cliquer_price(app_panier, formulaire)
    assert not app_panier.error
    resultats = metriques(app_panier)
    assert premier in resultats
    for nom in ("Accor", "SAP"):
        assert f"Delta {nom}" in resultats and f"Vega {nom}" in resultats
    assert resultats["Sensibilité corrélation"] != "—"
    assert any("Worst-of Accor / SAP" in h.value for h in app_panier.subheader)
    assert any("corrélation moyenne 0,50" in c.value for c in app_panier.caption)


def test_worst_of_coupon_plus_eleve_que_l_action_seule(app_panier):
    cliquer_price(app_panier, "form_ac")
    worst = en_nombre(metrique(app_panier, "Coupon au pair"))
    app_panier.selectbox(key="nb_actions").set_value(1).run()
    cliquer_price(app_panier, "form_ac")
    seule = en_nombre(metrique(app_panier, "Coupon au pair"))
    assert worst > seule


def test_panier_correlation_modifiable(app_panier):
    cliquer_price(app_panier, "form_ac")
    coupon_05 = en_nombre(metrique(app_panier, "Coupon au pair"))
    next(n for n in app_panier.number_input if n.key.startswith("mkt_rho_")).set_value(0.9).run()
    cliquer_price(app_panier, "form_ac")
    assert en_nombre(metrique(app_panier, "Coupon au pair")) < coupon_05  # worst-of : long corrélation


def test_panier_matrice_incoherente_refusee(app_panier):
    app_panier.selectbox(key="nb_actions").set_value(3).run()
    app_panier.text_input(key="requete_3").input("kering").run()
    rho = sorted((n for n in app_panier.number_input if n.key.startswith("mkt_rho_")), key=lambda n: n.key)
    for champ_rho, valeur in zip(rho, (0.9, 0.9, -0.9)):  # (1,2), (1,3), (2,3)
        champ_rho.set_value(valeur)
    rho[-1].run()
    cliquer_price(app_panier, "form_cpn")
    assert any("Panier refusé" in e.value and "pas définie positive" in e.value for e in app_panier.error)
    assert not metriques(app_panier)


def test_panier_pondere_poids(app_panier):
    app_panier.radio(key="type_panier").set_value("Pondéré").run()
    poids = champs_panier(app_panier, "poids")
    assert [p.value for p in poids] == [50.0, 50.0]
    poids[0].set_value(70.0).run()
    cliquer_price(app_panier, "form_cpn")
    assert any("total doit faire 100 %" in e.value for e in app_panier.error)
    champs_panier(app_panier, "poids")[1].set_value(30.0).run()
    cliquer_price(app_panier, "form_cpn")
    assert "Participation au pair" in metriques(app_panier)
    assert any("poids 70 %" in c.value for c in app_panier.caption)


def test_panier_multi_devises_refuse(app_panier):
    app_panier.text_input(key="requete_2").input("apple").run()
    assert any("Panier multi-devises pas encore géré" in e.value for e in app_panier.error)
    cliquer_price(app_panier, "form_cpn")
    assert any("Choisissez les 2 actions du panier" in e.value for e in app_panier.error)
    assert not metriques(app_panier)


def test_panier_action_manquante(app_panier):
    app_panier.selectbox(key="nb_actions").set_value(3).run()
    cliquer_price(app_panier, "form_cpn")
    assert any("Choisissez les 3 actions du panier" in e.value for e in app_panier.error)


def test_panier_calendrier_commun_aux_places(app_panier):
    cliquer_price(app_panier, "form_ac")
    assert any("Euronext Paris + Xetra (Francfort)" in c.value for c in app_panier.caption)


# --- Étape 14 : volatilité implicite -------------------------------------------------------

def chaine_options_fictive(spot=200.0, vol_de_m=lambda m: 0.25 - 0.20 * (m - 1), jours=(60, 180, 365, 540)):
    """Fausse chaîne Yahoo, datée d'aujourd'hui : prix Black-Scholes avec un skew (vol haute sous le spot)."""
    from datetime import date, timedelta

    import pandas as pd

    from pricer.black_scholes import bs_price
    aujourd_hui = date.today()
    chaine = {}
    for j in jours:
        T = j / 365
        strikes = np.arange(0.5, 1.51, 0.05) * spot
        tables = []
        for option_type in ("call", "put"):
            prix = np.array([bs_price(spot, k, T, 0.045, 0.02, vol_de_m(k / spot), option_type) for k in strikes])
            tables.append(pd.DataFrame({"strike": strikes, "bid": prix * 0.995, "ask": prix * 1.005,
                                        "volume": 10.0, "openInterest": 100.0}))
        chaine[(aujourd_hui + timedelta(days=j)).isoformat()] = tuple(tables)
    return {"chaine": chaine, "spot": spot, "date": aujourd_hui.isoformat()}


@pytest.fixture
def app_options(app_apple, monkeypatch):
    """Apple avec une fausse chaîne d'options (skew) : les trois sources de vol sont proposées."""
    monkeypatch.setattr(market_data, "fetch_option_chain", lambda ticker, *a, **k: chaine_options_fictive())
    st.cache_data.clear()
    app_apple.run()
    assert not app_apple.exception
    return app_apple


def test_action_sans_options_vol_historique(app):
    assert not [r for r in app.radio if r.key == "source_vol"]
    assert any("Vol historique uniquement" in c.value and "pas d'options cotées" in c.value for c in app.caption)


def test_action_avec_options_trois_sources(app_options):
    source = app_options.radio(key="source_vol")
    assert list(source.options) == ["Historique", "Implicite à la monnaie", "Implicite à la barrière"]
    assert source.value == "Historique"  # par défaut, comportement inchangé
    assert any("Nappe de vol implicite" in c.value and "4 échéances" in c.value for c in app_options.caption)


def test_vol_historique_par_defaut_inchangee(app_options):
    cliquer_price(app_options, "form_ac")
    assert "Fourchette coupon" not in metriques(app_options)
    assert not any("vol implicite" in c.value for c in app_options.caption if "Pricé le" in c.value)


@pytest.mark.parametrize("formulaire", ["form_ac", "form_brc"])
def test_vol_barriere_coupon_plus_eleve(app_options, formulaire):
    """Skew : vol à la barrière > vol à la monnaie, donc coupon au pair plus élevé ; fourchette affichée."""
    app_options.radio(key="source_vol").set_value("Implicite à la monnaie").run()
    cliquer_price(app_options, formulaire)
    monnaie = en_nombre(metrique(app_options, "Coupon au pair"))
    bas, haut = (en_nombre(x) for x in metrique(app_options, "Fourchette coupon").split(" → "))
    assert bas == pytest.approx(monnaie, abs=1e-4)
    app_options.radio(key="source_vol").set_value("Implicite à la barrière").run()
    cliquer_price(app_options, formulaire)
    barriere = en_nombre(metrique(app_options, "Coupon au pair"))
    assert barriere > monnaie
    assert barriere == pytest.approx(haut, abs=1e-4)
    legende = next(c.value for c in app_options.caption if "Pricé le" in c.value)
    assert "vol implicite au niveau de la barrière (60 % du spot)" in legende


def test_autocall_5_ans_vol_prolongee_a_plat(app_options):
    app_options.radio(key="source_vol").set_value("Implicite à la monnaie").run()
    cliquer_price(app_options, "form_ac")
    legende = next(c.value for c in app_options.caption if "Pricé le" in c.value)
    assert "prolongée à plat au-delà de la dernière échéance cotée (1,5 an)" in legende


def test_panier_pas_de_vol_implicite(app_panier, monkeypatch):
    monkeypatch.setattr(market_data, "fetch_option_chain", lambda ticker, *a, **k: chaine_options_fictive())
    app_panier.run()
    assert not [r for r in app_panier.radio if r.key == "source_vol"]


# --- Étape 14c : affichage de la vol implicite ---------------------------------------------

def test_bandeau_source_et_valeur_de_la_vol(app_options):
    assert any("Vol historique : 25,00 %" in c.value for c in app_options.caption)
    app_options.radio(key="source_vol").set_value("Implicite à la monnaie").run()
    legende = next(c.value for c in app_options.caption if "Nappe de vol implicite" in c.value)
    assert "Vol implicite à la monnaie : 1 an" in legende and "5 ans" in legende
    from datetime import date
    assert f"options du {date.today():%d/%m/%Y}" in legende
    app_options.radio(key="source_vol").set_value("Implicite à la barrière").run()
    # Note à capital garanti (produit par défaut) : pas de barrière, on reste à la monnaie
    assert any("Vol implicite à la monnaie" in c.value for c in app_options.caption)
    app_options.radio(key="produit").set_value("Autocall").run()
    assert any("Vol implicite à la barrière (60 % du spot)" in c.value for c in app_options.caption)


def test_smile_dans_un_encadre_repliable(app_options):
    encadres = [e for e in app_options.expander if e.label == "Smile de vol implicite et structure par terme"]
    assert len(encadres) == 1
    def elements(bloc):  # tous les éléments de l'encadré, colonnes comprises
        for enfant in getattr(bloc, "children", {}).values():
            yield enfant
            yield from elements(enfant)
    assert any(e.type in ("imgs", "image") for e in elements(encadres[0]))  # le graphique matplotlib


def test_pas_de_smile_sans_options(app):
    assert not [e for e in app.expander if "Smile" in e.label]


@pytest.mark.parametrize("formulaire, libelle_prix, libelle_hist", [
    ("form_cpn", "Participation au pair", "Participation vol historique"),
    ("form_brc", "Coupon au pair", "Coupon vol historique"),
    ("form_ac", "Coupon au pair", "Coupon vol historique"),
])
def test_resultat_compare_a_la_vol_historique(app_options, formulaire, libelle_prix, libelle_hist):
    cliquer_price(app_options, formulaire)
    historique = en_nombre(metrique(app_options, libelle_prix))
    assert libelle_hist not in metriques(app_options)  # source historique : rien à comparer
    app_options.radio(key="source_vol").set_value("Implicite à la barrière").run()
    cliquer_price(app_options, formulaire)
    assert en_nombre(metrique(app_options, libelle_hist)) == pytest.approx(historique, abs=1e-4)
    assert en_nombre(metrique(app_options, libelle_prix)) != pytest.approx(historique, abs=1e-4)
