# Structured Products Pricer

Pricer de produits structurés en Python : formules fermées de Black-Scholes et moteur Monte Carlo, validés l'un contre l'autre.

> Projet en cours.

## Avancement

- [x] Black-Scholes : prix des calls et des puts européens et greeks (avec dividendes continus)
- [x] Moteur Monte Carlo (mouvement brownien géométrique) validé contre Black-Scholes
- [x] Note à capital garanti (avec cap optionnel et participation au pair)
- [x] Reverse convertible à barrière (barrière quotidienne ou européenne, coupon au pair)
- [x] Autocall Phoenix (coupons à mémoire, barrière de protection européenne)
- [x] Pricing au pair (participation ou coupon qui fait valoir le produit 100 % moins la marge)
- [x] Greeks de l'autocall par bump & reprice (avec common random numbers)
- [x] Interface Streamlit

## Application

Une application Streamlit permet de structurer chaque produit en direct : curseurs pour les paramètres de marché et du produit, prix ou coupon au pair, greeks et graphique du payoff.

![Application Streamlit](images/app.png)

```bash
streamlit run app.py
```

## Le modèle

Sous la probabilité risque-neutre, le sous-jacent suit un mouvement brownien géométrique :

$$dS_t = (r - q)\,S_t\,dt + \sigma\,S_t\,dW_t$$

que l'on simule avec la solution exacte :

$$S_{t+\Delta t} = S_t \exp\left(\left(r - q - \tfrac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right), \quad Z \sim \mathcal{N}(0,1)$$

Le prix d'un produit est l'espérance de son payoff actualisé. Monte Carlo l'estime par la moyenne sur un grand nombre de trajectoires simulées.

## Validation

Le moteur Monte Carlo converge vers le prix exact de Black-Scholes :

![Convergence Monte Carlo](images/convergence_mc.png)

Les tests (`pytest`) vérifient notamment :
- des valeurs de référence de Black-Scholes (Hull) et la parité call-put ;
- les greeks analytiques contre les greeks par différences finies ;
- la propriété de martingale du sous-jacent actualisé : $E[S_T] = S_0 e^{(r-q)T}$ ;
- l'écart entre Monte Carlo et Black-Scholes, qui doit rester inférieur à 3 erreurs standard.

## Note à capital garanti

Une note à capital garanti se décompose en un zéro-coupon et un call (ou un call spread s'il y a un cap) :

$$\text{Payoff} = N \left[ p + \alpha \min\left(\max\left(\frac{S_T}{S_0} - 1,\ 0\right),\ c\right) \right]$$

avec $p$ le niveau de protection, $\alpha$ la participation et $c$ le cap. Le zéro-coupon est actualisé au taux de financement de l'émetteur ($r$ + spread). Le budget restant après la marge sert à acheter les options, ce qui fixe la participation au pair.

![Payoff note à capital garanti](images/payoff_capital_protected.png)

Exemple (5 ans, r = 3 %, spread 50 bp, vol 20 %, marge 1 %) : participation au pair de 84 % sans cap, 141 % avec un cap à +40 %. Avec des taux à 0 %, la participation tombe à 12 % : c'est pourquoi ces produits avaient presque disparu pendant la période de taux bas.

## Reverse convertible à barrière

L'investisseur reçoit un coupon garanti élevé, mais vend un put down-and-in à la banque. Si la barrière est touchée et que le sous-jacent finit sous son niveau initial, il subit toute la baisse :

$$\text{BRC} = \text{zéro-coupon} + \text{coupons} - \frac{N}{S_0}\,\text{Put}_{\text{down-and-in}}(K = S_0,\ H)$$

Le put down-and-in est pricé :
- en formule fermée : Reiner-Rubinstein pour une barrière continue, avec la correction de Broadie-Glasserman-Kou pour une observation quotidienne ; put + put digital pour une barrière européenne ;
- par Monte Carlo avec 252 observations par an, par paquets de trajectoires pour limiter la mémoire.

![Reverse convertible](images/reverse_convertible.png)

Exemple (1 an, barrière quotidienne à 60 %, vol 25 %, marge 1 %) : coupon au pair de 4,28 % par an, contre 3,62 % si la barrière n'est observée qu'à maturité. Avec une vol de 35 %, le coupon monte à 9,20 % : l'investisseur est vendeur de volatilité.

## Autocall Phoenix

À chaque date d'observation, l'investisseur touche un coupon si le sous-jacent est au-dessus de la barrière de coupon (avec rattrapage des coupons manqués grâce à l'effet mémoire). Le produit est rappelé par anticipation si le sous-jacent dépasse son niveau initial. À maturité, le capital est protégé si le sous-jacent est au-dessus de la barrière de protection ; sinon, l'investisseur subit toute la baisse.

Pricing par Monte Carlo, en simulant seulement les dates d'observation. Le coupon au pair est obtenu en exploitant le fait que le prix est affine en coupon, sur des tirages communs. Validation :
- sur des trajectoires écrites à la main (rappel, mémoire, protection) ;
- sur deux cas limites qui ont une formule fermée : coupons seuls = série de calls digitaux ; sans coupon ni rappel = reverse convertible à barrière européenne.

![Autocall Phoenix](images/autocall.png)

Exemple (5 ans, observations trimestrielles, rappel 100 %, coupon 70 %, protection 60 %, vol 20 %, marge 1 %) : coupon au pair de 6,15 % par an, rappel la première année dans 71 % des cas, durée de vie moyenne de 1,3 an. L'investisseur est long le sous-jacent (delta positif) et vendeur de volatilité (vega négatif).

## Installation

```bash
pip install -r requirements.txt
pytest          # lance les tests
streamlit run app.py              # lance l'application
python demo.py                    # compare BS et Monte Carlo
python demo_capital_protected.py  # structuration d'une note à capital garanti
python demo_reverse_convertible.py # structuration d'une reverse convertible
python demo_autocall.py            # structuration d'un autocall Phoenix
```

## Structure

```
app.py                 # application Streamlit
pricer/
├── market.py          # données de marché
├── black_scholes.py   # formules fermées + greeks
├── monte_carlo.py     # simulation GBM + pricing européen
├── barriers.py        # puts down-and-in en formule fermée
└── products/
    ├── capital_protected.py
    ├── reverse_convertible.py
    └── autocall.py
tests/                 # tests pytest
demo.py                # démo et graphique de convergence
```

## Limites actuelles

- Volatilité constante : pas de smile de volatilité.
- Taux et dividendes constants.
- Un seul sous-jacent : les produits worst-of sur panier nécessiteront une simulation corrélée.
- Autocall : pas de barrière de rappel dégressive (step-down) ni de période de non-rappel pour l'instant.
