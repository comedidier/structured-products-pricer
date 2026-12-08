"""
Démo : compare Black-Scholes et Monte Carlo, et trace la convergence.

Lancer depuis la racine du projet :  python demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pricer import bs_price, bs_greeks, mc_european_price

# Paramètres de marché
S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.02, 0.20

# 1. Prix exact et greeks
prix_bs = bs_price(S0, K, T, r, q, sigma, "call")
print(f"Call ATM 1 an - prix Black-Scholes : {prix_bs:.4f}")
print("Greeks :")
for nom, valeur in bs_greeks(S0, K, T, r, q, sigma, "call").items():
    print(f"  {nom:<6} {valeur: .4f}")

# 2. Convergence du Monte Carlo quand on augmente le nombre de trajectoires
print("\nConvergence Monte Carlo :")
print(f"{'trajectoires':>12} {'prix MC':>9} {'écart BS':>9} {'IC 95 %':>18}")
tailles = [1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
prix, erreurs = [], []
for n in tailles:
    p, se = mc_european_price(S0, K, T, r, q, sigma, "call", n_paths=n, seed=42)
    prix.append(p)
    erreurs.append(se)
    print(f"{n:>12,} {p:>9.4f} {p - prix_bs:>+9.4f}   [{p - 1.96*se:.4f}, {p + 1.96*se:.4f}]")

# 3. Graphique pour le README
prix, erreurs = np.array(prix), np.array(erreurs)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.fill_between(tailles, prix - 1.96 * erreurs, prix + 1.96 * erreurs,
                alpha=0.25, label="Intervalle de confiance à 95 %")
ax.plot(tailles, prix, "o-", label="Prix Monte Carlo")
ax.axhline(prix_bs, color="black", linestyle="--", label=f"Black-Scholes ({prix_bs:.4f})")
ax.set_xscale("log")
ax.set_xlabel("Nombre de trajectoires (échelle log)")
ax.set_ylabel("Prix du call")
ax.set_title("Convergence du Monte Carlo vers Black-Scholes")
ax.legend()
fig.tight_layout()

Path("images").mkdir(exist_ok=True)
fig.savefig("images/convergence_mc.png", dpi=150)
print("\nGraphique enregistré dans images/convergence_mc.png")
