"""
Démo : structuration d'une note à capital garanti 5 ans.

Lancer depuis la racine du projet :  python demo_capital_protected.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pricer import Market, CapitalProtectedNote

mkt = Market(spot=100.0, rate=0.03, div_yield=0.02, vol=0.20, funding_spread=0.005)
marge = 0.01  # marge de la banque : 1 % du nominal

# 1. Décomposition du produit
note = CapitalProtectedNote(maturity=5)
zc = note.zero_coupon_value(mkt)
budget = note.notional * (1 - marge) - zc
alpha = note.fair_participation(mkt, margin=marge)
note = replace(note, participation=alpha)

print("Note 5 ans, capital garanti à 100 %, sans cap")
lignes = [
    ("Nominal", 100.0),
    ("- marge de la banque", 100 * marge),
    (f"- zéro-coupon (actualisé à {mkt.rate + mkt.funding_spread:.2%})", zc),
    ("= budget pour les options", budget),
    ("Prix d'un call ATM 5 ans", note.option_value_per_participation(mkt)),
]
for libelle, valeur in lignes:
    print(f"  {libelle:<38} {valeur:>7.2f}")
print(f"  {'=> participation au pair':<38} {alpha:>7.1%}")

prix_mc, se = note.price_mc(mkt, n_paths=500_000, seed=42)
print(f"\nVérification : prix fermé {note.price(mkt):.3f}  |  prix Monte Carlo {prix_mc:.3f} ± {1.96 * se:.3f}")

# 2. Effet des taux sur la participation
print("\nParticipation au pair selon le niveau des taux :")
print(f"{'taux':>6} {'sans cap':>10} {'cap +40 %':>10}")
for r in (0.00, 0.01, 0.02, 0.03, 0.04, 0.05):
    m = replace(mkt, rate=r)
    a = note.fair_participation(m, margin=marge)
    a_cap = replace(note, cap=0.40).fair_participation(m, margin=marge)
    print(f"{r:>6.0%} {a:>10.1%} {a_cap:>10.1%}")

# 3. Graphique du payoff
note_cap = replace(note, cap=0.40)
note_cap = replace(note_cap, participation=note_cap.fair_participation(mkt, margin=marge))
S_T = np.linspace(40, 200, 400)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(S_T, S_T, color="grey", linestyle=":", label="Action en direct")
ax.plot(S_T, note.payoff(S_T, mkt.spot), label=f"Note sans cap (participation {note.participation:.0%})")
ax.plot(S_T, note_cap.payoff(S_T, mkt.spot), label=f"Note cap +40 % (participation {note_cap.participation:.0%})")
ax.set_xlabel("Niveau du sous-jacent à maturité (S0 = 100)")
ax.set_ylabel("Remboursement pour 100 investis")
ax.set_title("Payoff à maturité d'une note à capital garanti 5 ans")
ax.legend()
fig.tight_layout()

Path("images").mkdir(exist_ok=True)
fig.savefig("images/payoff_capital_protected.png", dpi=150)
print("\nGraphique enregistré dans images/payoff_capital_protected.png")
