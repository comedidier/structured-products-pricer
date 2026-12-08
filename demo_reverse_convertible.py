"""
Démo : structuration d'une reverse convertible à barrière 1 an.

Lancer depuis la racine du projet :  python demo_reverse_convertible.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pricer import Market, BarrierReverseConvertible, simulate_gbm

# Une action assez volatile : c'est typiquement le sous-jacent de ces produits
mkt = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.25, funding_spread=0.005)
marge = 0.01

# 1. Décomposition du produit
brc = BarrierReverseConvertible(maturity=1, barrier=0.60, barrier_type="daily", coupon_frequency=4)
coupon = brc.fair_coupon(mkt, margin=marge)
brc = replace(brc, coupon=coupon)

print("Reverse convertible 1 an, barrière quotidienne à 60 %, coupons trimestriels")
lignes = [
    ("Zéro-coupon (nominal)", brc.zero_coupon_value(mkt)),
    ("+ coupons", brc.coupons_value(mkt)),
    ("- put down-and-in vendu par l'investisseur", -brc.put_value(mkt)),
    ("= prix (100 - marge)", brc.price(mkt)),
]
for libelle, valeur in lignes:
    print(f"  {libelle:<44} {valeur:>7.2f}")
print(f"  {'=> coupon au pair':<44} {coupon:>7.2%} par an")

prix_mc, se = brc.price_mc(mkt, n_paths=200_000, seed=42)
print(f"\nVérification : prix fermé {brc.price(mkt):.3f}  |  prix Monte Carlo {prix_mc:.3f} ± {1.96 * se:.3f}")

# 2. Statistiques de risque
stats = brc.risk_stats(mkt, n_paths=200_000, seed=42)
print("\nRisque pour l'investisseur (probabilités risque-neutres) :")
print(f"  Probabilité que la barrière soit touchée    {stats['proba_barriere_touchee']:6.1%}")
print(f"  Probabilité de perte en capital             {stats['proba_perte_en_capital']:6.1%}")
print(f"  Remboursement moyen en cas de perte         {stats['remboursement_moyen_si_perte']:6.1f}")

# 3. Coupon au pair selon la barrière et la vol
print("\nCoupon au pair (par an) selon la barrière et la volatilité :")
vols = (0.15, 0.25, 0.35)
print(f"{'barrière':>9}" + "".join(f"{'vol ' + format(v, '.0%'):>10}" for v in vols))
for b in (0.50, 0.60, 0.70, 0.80):
    coupons = [replace(brc, barrier=b).fair_coupon(replace(mkt, vol=v), margin=marge) for v in vols]
    print(f"{b:>9.0%}" + "".join(f"{c:>10.2%}" for c in coupons))

europeenne = replace(brc, barrier_type="european").fair_coupon(mkt, margin=marge)
print(f"\nBarrière 60 % observée seulement à maturité : coupon de {europeenne:.2%} (contre {coupon:.2%} en quotidien)")

# 4. Graphiques : quelques trajectoires + remboursement à maturité
H = brc.barrier * mkt.spot
paths = simulate_gbm(mkt.spot, mkt.rate, mkt.div_yield, mkt.vol, brc.maturity, brc.n_steps(), 2000, seed=7)
touche = paths.min(axis=1) < H
# On choisit 4 trajectoires qui ne touchent pas la barrière et 2 qui la touchent
choix = np.concatenate([np.where(~touche)[0][:4], np.where(touche)[0][:2]])
t = np.linspace(0, brc.maturity, brc.n_steps() + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for i in choix:
    couleur = "tab:red" if touche[i] else "tab:blue"
    ax1.plot(t, paths[i], color=couleur, linewidth=1, alpha=0.8)
ax1.axhline(H, color="black", linestyle="--", label=f"Barrière ({brc.barrier:.0%})")
ax1.axhline(mkt.spot, color="grey", linestyle=":", label="Niveau initial")
ax1.plot([], [], color="tab:blue", label="Barrière jamais touchée")
ax1.plot([], [], color="tab:red", label="Barrière touchée")
ax1.set_xlabel("Temps (années)")
ax1.set_ylabel("Sous-jacent")
ax1.set_title("Exemples de trajectoires simulées")
ax1.set_ylim(bottom=30)  # laisse de la place pour la légende sous la barrière
ax1.legend(fontsize=8, loc="lower left")

S_T = np.linspace(30, 140, 400)
total_coupons = brc.coupon * brc.notional * brc.maturity
non_touche = brc.redemption(S_T, np.zeros_like(S_T, dtype=bool), mkt.spot) + total_coupons
touche_ = brc.redemption(S_T, np.ones_like(S_T, dtype=bool), mkt.spot) + total_coupons
# Si S_T finit sous la barrière, elle a forcément été touchée : la courbe bleue s'arrête à H
au_dessus = S_T >= H
ax2.plot(S_T[au_dessus], non_touche[au_dessus], color="tab:blue", label="Barrière jamais touchée")
ax2.plot(S_T, touche_, color="tab:red", linestyle="--", label="Barrière touchée")
ax2.axvline(H, color="black", linestyle="--", linewidth=0.8)
ax2.axhline(100, color="grey", linestyle=":", linewidth=0.8)
ax2.set_xlabel("Niveau du sous-jacent à maturité (S0 = 100)")
ax2.set_ylabel("Total reçu pour 100 investis (coupons inclus)")
ax2.set_title(f"Remboursement à maturité (coupon {brc.coupon:.2%})")
ax2.legend(fontsize=8)
fig.tight_layout()

Path("images").mkdir(exist_ok=True)
fig.savefig("images/reverse_convertible.png", dpi=150)
print("\nGraphique enregistré dans images/reverse_convertible.png")
