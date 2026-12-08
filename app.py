"""
Application Streamlit du pricer : un onglet par produit structuré.

Lancement :
    streamlit run app.py

Les paramètres de marché sont dans la barre latérale et communs aux trois produits.
Le spot initial est fixé à 100 : les produits ne dépendent que de la performance S_T / S0.
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from pricer import Market, CapitalProtectedNote, BarrierReverseConvertible, PhoenixAutocall
from pricer.black_scholes import bs_greeks

SPOT = 100.0
N_PATHS = 50_000  # trajectoires Monte Carlo de l'autocall (compromis précision / vitesse)

st.set_page_config(page_title="Pricer de produits structurés", layout="wide")
st.title("Pricer de produits structurés")
st.caption("Black-Scholes et Monte Carlo — prix au pair pour un nominal de 100, "
           "probabilités risque-neutres.")


# ----------------------------------------------------------------------
# Barre latérale : paramètres de marché, communs à tous les produits
# ----------------------------------------------------------------------
st.sidebar.header("Marché")
rate = st.sidebar.slider("Taux sans risque (%)", 0.0, 6.0, 3.0, 0.1) / 100
div_yield = st.sidebar.slider("Dividende continu (%)", 0.0, 6.0, 2.0, 0.1) / 100
vol = st.sidebar.slider("Volatilité (%)", 5.0, 60.0, 20.0, 0.5) / 100
funding_spread = st.sidebar.slider("Spread de financement émetteur (bp)", 0, 200, 50, 5) / 10_000
st.sidebar.header("Structuration")
margin = st.sidebar.slider("Marge de l'émetteur (%)", 0.0, 3.0, 1.0, 0.1) / 100

market = Market(spot=SPOT, rate=rate, div_yield=div_yield, vol=vol, funding_spread=funding_spread)


def pct(x):
    """Affiche 0.0615 sous la forme '6,15 %'."""
    return f"{100 * x:.2f} %".replace(".", ",")


def payoff_chart(perfs, courbes, barrieres, titre):
    """
    Graphique de payoff à maturité.
    courbes   : liste de (valeurs, libellé, style de ligne)
    barrieres : liste de (niveau en % du spot initial, libellé)
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for valeurs, libelle, style in courbes:
        ax.plot(100 * perfs, valeurs, style, label=libelle, linewidth=2)
    for niveau, libelle in barrieres:
        ax.axvline(100 * niveau, color="grey", linestyle=":", linewidth=1)
        ax.text(100 * niveau, ax.get_ylim()[0], f" {libelle}", fontsize=8, va="bottom", rotation=90, color="grey")
    ax.axhline(100, color="black", linewidth=0.6)
    ax.set_xlabel("Sous-jacent à maturité (% du niveau initial)")
    ax.set_ylabel("Remboursement (nominal 100)")
    ax.set_title(titre)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


tab_cpn, tab_brc, tab_ac = st.tabs(["Note à capital garanti", "Reverse convertible", "Autocall Phoenix"])


# ----------------------------------------------------------------------
# Onglet 1 : note à capital garanti
# ----------------------------------------------------------------------
with tab_cpn:
    col_param, col_resultat = st.columns([1, 2])

    with col_param:
        st.subheader("Produit")
        maturite = st.slider("Maturité (années)", 1, 10, 5, key="cpn_mat")
        protection = st.slider("Protection du capital (%)", 80, 100, 100, key="cpn_prot") / 100
        avec_cap = st.checkbox("Plafonner la hausse (cap)", value=False, key="cpn_avec_cap")
        cap = st.slider("Cap (hausse max, %)", 10, 100, 40, 5, key="cpn_cap") / 100 if avec_cap else None

    note = CapitalProtectedNote(maturity=maturite, protection=protection, cap=cap)

    with col_resultat:
        try:
            participation = note.fair_participation(market, margin)
        except ValueError as erreur:
            st.error(str(erreur))
        else:
            note.participation = participation
            c1, c2, c3 = st.columns(3)
            c1.metric("Participation", pct(participation), help="Participation au pair : la note vaut 100 × (1 - marge).")
            c2.metric("Zéro-coupon", f"{note.zero_coupon_value(market):.2f}")
            c3.metric("Options", help="Coût des options pour la participation au pair.", value=
                      f"{participation * note.option_value_per_participation(market):.2f}")

            # Greeks : seule la jambe optionnelle dépend du spot et de la vol.
            # Elle vaut participation × (nominal / S0) × (call ATM - call au cap).
            params = (SPOT, SPOT, maturite, rate, div_yield, vol)
            greeks = bs_greeks(*params, "call")
            if cap is not None:
                greeks_cap = bs_greeks(SPOT, SPOT * (1 + cap), maturite, rate, div_yield, vol, "call")
                greeks = {k: greeks[k] - greeks_cap[k] for k in greeks}
            quantite = participation * note.notional / SPOT
            g1, g2, g3 = st.columns(3)
            g1.metric("Delta", f"{quantite * greeks['delta']:.3f}", help="Variation du prix pour +1 de spot (spot initial 100).")
            g2.metric("Gamma", f"{quantite * greeks['gamma']:.4f}")
            g3.metric("Vega", f"{quantite * greeks['vega']:.3f}", help="Variation du prix pour +1 point de vol.")

            perfs = np.linspace(0.4, 2.0, 400)
            barrieres = [(1 + cap, "cap")] if cap is not None else []
            st.pyplot(payoff_chart(perfs, [(note.payoff(perfs * SPOT, SPOT), "Note", "-")],
                                   barrieres, "Payoff à maturité"))


# ----------------------------------------------------------------------
# Onglet 2 : reverse convertible à barrière
# ----------------------------------------------------------------------
with tab_brc:
    col_param, col_resultat = st.columns([1, 2])

    with col_param:
        st.subheader("Produit")
        maturite = st.select_slider("Maturité (années)", [0.5, 1.0, 1.5, 2.0, 3.0], 1.0, key="brc_mat")
        barriere = st.slider("Barrière (% du niveau initial)", 40, 95, 60, key="brc_bar") / 100
        type_barriere = st.radio("Observation de la barrière", ["Quotidienne", "À maturité"], key="brc_type")

    brc = BarrierReverseConvertible(
        maturity=maturite,
        barrier=barriere,
        barrier_type="daily" if type_barriere == "Quotidienne" else "european",
    )

    with col_resultat:
        coupon = brc.fair_coupon(market, margin)
        brc.coupon = coupon
        c1, c2, c3 = st.columns(3)
        c1.metric("Coupon au pair", pct(coupon), help="Coupon annuel qui fait valoir le produit 100 × (1 - marge).")
        c2.metric("Put vendu", help="Valeur du put down-and-in vendu par l'investisseur.", value=f"{brc.put_value(market):.2f}")
        c3.metric("Zéro-coupon", f"{brc.zero_coupon_value(market):.2f}")
        st.info("Pas de greeks pour ce produit dans le pricer pour l'instant.")

        perfs = np.linspace(0.2, 1.5, 400)
        coupons_total = brc.notional * coupon * maturite
        non_touchee = np.where(perfs >= barriere, brc.notional, np.nan) + coupons_total
        touchee = brc.redemption(perfs * SPOT, True, SPOT) + coupons_total
        st.pyplot(payoff_chart(
            perfs,
            [(non_touchee, "Barrière jamais touchée", "-"), (touchee, "Barrière touchée", "--")],
            [(barriere, "barrière")],
            "Remboursement + coupons à maturité",
        ))


# ----------------------------------------------------------------------
# Onglet 3 : autocall Phoenix
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Simulation Monte Carlo…")
def autocall_resultats(params_produit, params_marche, marge):
    """Coupon au pair, greeks et statistiques. Mis en cache : recalculé seulement si un paramètre change."""
    produit = PhoenixAutocall(**params_produit)
    marche = Market(**params_marche)
    produit.coupon = produit.fair_coupon(marche, marge, n_paths=N_PATHS)
    return produit.coupon, produit.greeks(marche, n_paths=N_PATHS), produit.risk_stats(marche, n_paths=N_PATHS)


with tab_ac:
    col_param, col_resultat = st.columns([1, 2])

    with col_param:
        st.subheader("Produit")
        maturite = st.slider("Maturité (années)", 1, 10, 5, key="ac_mat")
        frequence = st.radio("Observations", ["Trimestrielles", "Semestrielles", "Annuelles"], key="ac_freq")
        rappel = st.slider("Barrière de rappel (%)", 70, 120, 100, 5, key="ac_rappel") / 100
        barriere_coupon = st.slider("Barrière de coupon (%)", 40, 100, 70, 5, key="ac_coupon") / 100
        protection = st.slider("Barrière de protection (%)", 30, 100, 60, 5, key="ac_prot") / 100
        memoire = st.checkbox("Effet mémoire", value=True, key="ac_mem")

    params_produit = dict(
        maturity=maturite,
        observation_frequency={"Trimestrielles": 4, "Semestrielles": 2, "Annuelles": 1}[frequence],
        autocall_barrier=rappel,
        coupon_barrier=barriere_coupon,
        protection_barrier=protection,
        memory=memoire,
    )

    with col_resultat:
        coupon, greeks, stats = autocall_resultats(params_produit, vars(market), margin)
        c1, c2, c3 = st.columns(3)
        c1.metric("Coupon au pair", pct(coupon), help="Coupon annuel qui fait valoir le produit 100 × (1 - marge).")
        c2.metric("Rappel anticipé", pct(stats["proba_rappel_total"]), help="Probabilité risque-neutre d'un rappel avant maturité.")
        c3.metric("Durée de vie", help="Durée de vie moyenne du produit.", value=f"{stats['duree_de_vie_moyenne']:.1f} ans".replace(".", ","))
        g1, g2, g3 = st.columns(3)
        g1.metric("Delta", f"{greeks['delta']:.3f}", help="Variation du prix pour +1 % de spot.")
        g2.metric("Gamma", f"{greeks['gamma']:.4f}", help="Variation du delta pour +1 % de spot.")
        g3.metric("Vega", f"{greeks['vega']:.3f}", help="Variation du prix pour +1 point de vol.")
        st.caption(f"Monte Carlo sur {N_PATHS:,} trajectoires".replace(",", " ")
                   + f" — probabilité de perte en capital : {pct(stats['proba_perte_en_capital'])}.")

        # Payoff à maturité, si le produit n'a pas été rappelé avant
        perfs = np.linspace(0.2, 1.5, 400)
        remboursement = np.where(perfs >= protection, 100.0, 100.0 * perfs)
        dernier_coupon = np.where(perfs >= barriere_coupon, 100.0 * coupon / params_produit["observation_frequency"], 0.0)
        st.pyplot(payoff_chart(
            perfs,
            [(remboursement + dernier_coupon, "Remboursement + dernier coupon", "-")],
            [(protection, "protection"), (barriere_coupon, "coupon")],
            "À maturité, si le produit n'a pas été rappelé (hors coupons mémorisés)",
        ))
