"""
Démo : structuration d'un autocall Phoenix 5 ans à mémoire.

Lancer depuis la racine du projet :  python demo_autocall.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pricer import Market, PhoenixAutocall, simulate_gbm

mkt = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.20, funding_spread=0.005)
marge = 0.01

# 1. Coupon au pair
ac = PhoenixAutocall(maturity=5, observation_frequency=4, autocall_barrier=1.00,
                     coupon_barrier=0.70, protection_barrier=0.60, memory=True)
ac = replace(ac, coupon=ac.fair_coupon(mkt, margin=marge))
# Vérification sur de NOUVEAUX tirages (seed différent de celui du calcul du coupon)
prix, se = ac.price_mc(mkt, seed=1)

print("Autocall Phoenix 5 ans, observations trimestrielles, effet mémoire")
print("  Rappel 100 %  |  coupon 70 %  |  protection 60 % (à maturité)")
print(f"  => coupon au pair : {ac.coupon:.2%} par an ({ac.coupon / 4:.2%} par trimestre)")
print(f"  Vérification : prix {prix:.3f} ± {1.96 * se:.3f}")

# 2. Scénarios pour l'investisseur
stats = ac.risk_stats(mkt)
print("\nScénarios (probabilités risque-neutres) :")
lignes = []
for annee in range(1, int(np.ceil(ac.maturity)) + 1):
    p = sum(v for t, v in stats["proba_rappel_par_date"].items() if annee - 1 < t <= annee)
    lignes.append((f"Rappel pendant l'année {annee}", f"{p:6.1%}"))
lignes += [
    ("Jamais rappelé, capital protégé", f"{1 - stats['proba_rappel_total'] - stats['proba_perte_en_capital']:6.1%}"),
    ("Jamais rappelé, perte en capital", f"{stats['proba_perte_en_capital']:6.1%}"),
    ("Durée de vie moyenne", f"{stats['duree_de_vie_moyenne']:.2f} ans"),
    ("Remboursement moyen en cas de perte", f"{stats['remboursement_moyen_si_perte']:6.1f}"),
]
for libelle, valeur in lignes:
    print(f"  {libelle:<38} {valeur}")

# 3. Greeks
g = ac.greeks(mkt)
print("\nGreeks de l'investisseur (pour 100 de nominal) :")
print(f"  Delta (+1 % de spot)      {g['delta']:+.3f}")
print(f"  Gamma (+1 % de spot)      {g['gamma']:+.3f}")
print(f"  Vega  (+1 point de vol)   {g['vega']:+.3f}")

# 4. Sensibilité du coupon
print("\nCoupon au pair selon la vol et la barrière de protection :")
vols = (0.15, 0.20, 0.25, 0.30)
print(f"{'protection':>11}" + "".join(f"{'vol ' + format(v, '.0%'):>9}" for v in vols))
for b in (0.50, 0.60, 0.70):
    ligne = [replace(ac, protection_barrier=b).fair_coupon(replace(mkt, vol=v), margin=marge) for v in vols]
    print(f"{b:>11.0%}" + "".join(f"{c:>9.2%}" for c in ligne))
sans_memoire = replace(ac, memory=False).fair_coupon(mkt, margin=marge)
print(f"\nSans effet mémoire : coupon de {sans_memoire:.2%} (contre {ac.coupon:.2%} avec)")

# 5. Graphiques
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

# (a) Quelques trajectoires quotidiennes, observées tous les trimestres
jours_par_obs = 63  # 252 jours / 4 trimestres
n_obs = len(ac.observation_dates())
chemins = simulate_gbm(100.0, mkt.rate, mkt.div_yield, mkt.vol, ac.maturity, n_obs * jours_par_obs, 3000, seed=3)
res = ac.cash_flows(chemins[:, jours_par_obs::jours_par_obs] / 100, mkt)
fin, final = res["fin"], res["remboursement_final"]
scenarios = [
    (np.where(fin <= 1)[0][0], "Rappelé la 1re année", "tab:green"),
    (np.where((fin > 2) & (fin < 5))[0][0], "Rappelé plus tard", "tab:blue"),
    (np.where(final == 100)[0][0], "Maturité, capital protégé", "tab:orange"),
    (np.where(final < 100)[0][0], "Maturité, perte en capital", "tab:red"),
]
ax = axes[0]
t = np.linspace(0, ac.maturity, chemins.shape[1])
for i, nom, couleur in scenarios:
    garde = t <= fin[i] + 1e-9  # on arrête la courbe au rappel
    ax.plot(t[garde], chemins[i, garde], color=couleur, linewidth=1, label=nom)
    obs = ac.observation_dates()
    obs = obs[obs <= fin[i] + 1e-9]
    ax.plot(obs, chemins[i, (obs * 252).round().astype(int)], "o", color=couleur, markersize=4)
for niveau, nom, style in ((100, "Rappel 100 %", "-"), (70, "Coupon 70 %", "--"), (60, "Protection 60 %", ":")):
    ax.hlines(niveau, 0, ac.maturity, color="black", linestyle=style, linewidth=0.8)
    ax.text(ac.maturity + 0.08, niveau, nom, va="center", fontsize=8)
ax.set_xlim(0, ac.maturity + 1.1)
ax.set_xlabel("Temps (années) — points : dates d'observation")
ax.set_ylabel("Sous-jacent")
ax.set_title("Quatre scénarios typiques")
ax.legend(fontsize=7, loc="lower left")

# (b) Quand le produit s'arrête-t-il ?
ax = axes[1]
dates_rappel = list(stats["proba_rappel_par_date"].keys())
ax.bar(dates_rappel, list(stats["proba_rappel_par_date"].values()), width=0.18, color="tab:blue", label="Rappel anticipé")
protege = 1 - stats["proba_rappel_total"] - stats["proba_perte_en_capital"]
ax.bar([5.0], [protege], width=0.18, color="tab:orange", label="Maturité, capital protégé")
ax.bar([5.0], [stats["proba_perte_en_capital"]], bottom=[protege], width=0.18, color="tab:red", label="Maturité, perte")
ax.set_xlabel("Date de fin du produit (années)")
ax.set_ylabel("Probabilité (risque-neutre)")
ax.set_title(f"Fin du produit — durée de vie moyenne {stats['duree_de_vie_moyenne']:.1f} ans")
ax.legend(fontsize=8)

# (c) Valeur du produit aujourd'hui si le spot bouge (même tirages)
ax = axes[2]
perfs = ac.simulate_perfs(mkt, 100_000, seed=42)
chocs = np.linspace(-0.5, 0.3, 41)
valeurs = [ac.cash_flows(perfs * (1 + c), mkt)["pv"].mean() for c in chocs]
ax.plot(100 * (1 + chocs), valeurs, color="tab:blue")
ax.axvline(100, color="grey", linestyle=":", linewidth=0.8)
ax.axhline(100, color="grey", linestyle=":", linewidth=0.8)
ax.set_xlabel("Spot aujourd'hui (niveau initial = 100)")
ax.set_ylabel("Valeur du produit")
ax.set_title("Valeur du produit selon le spot")

fig.tight_layout()
Path("images").mkdir(exist_ok=True)
fig.savefig("images/autocall.png", dpi=150)
print("\nGraphique enregistré dans images/autocall.png")
