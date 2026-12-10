# Structured Products Pricer

**Essayer l'application en ligne : [structured-notes-pricer.streamlit.app](https://structured-notes-pricer.streamlit.app)** (Streamlit Community Cloud ; si elle est en veille, cliquer pour la réveiller). Mise en ligne : voir [docs/deploiement.md](docs/deploiement.md).

Pricer de produits structurés en Python : formules fermées de Black-Scholes et moteur Monte Carlo, validés l'un contre l'autre.

> Projet en cours.

## Avancement

- [x] Black-Scholes : prix des calls et des puts européens et greeks (avec dividendes continus)
- [x] Moteur Monte Carlo (mouvement brownien géométrique) validé contre Black-Scholes
- [x] Note à capital garanti (avec cap optionnel et participation au pair)
- [x] Note à capital garanti : coupons garantis et coupon conditionnel (type Phoenix, avec ou sans mémoire)
- [x] Reverse convertible à barrière (barrière quotidienne ou européenne, coupon au pair)
- [x] Autocall Phoenix (coupons à mémoire)
- [x] Pricing au pair (participation ou coupon qui fait valoir le produit 100 % moins la marge)
- [x] Greeks de l'autocall par bump & reprice (avec common random numbers)
- [x] Interface Streamlit
- [x] Données de marché automatiques (Yahoo Finance, courbes des taux BCE et du Trésor américain)
- [x] Recherche de n'importe quelle action par nom ou ticker, avec sa devise de cotation
- [x] Spot au dernier cours disponible (différé), avec son horodatage
- [x] Autocall : période de non-rappel et barrière de rappel dégressive (step-down)
- [x] Calendrier de l'autocall en tableau (dates, événements, barrières, coupons), téléchargeable en CSV et en Excel
- [x] Jours de bourse de la place de cotation (jours fériés) et best strike sur dates choisies
- [x] Best strike défini par sa date de fin (12 mois max), fixings mensuels, quotidiens ou choisis
- [x] Paniers de 1 à 3 actions : worst-of, best-of, panier pondéré (corrélation, greeks par action)
- [x] Autocall Athena (coupons « boule de neige » versés au rappel)
- [x] Effet airbag sur l'autocall (perte calculée depuis la barrière de protection)
- [x] Effet airbag / oxygène sur l'Athena (barrière finale abaissée à maturité)
- [x] Barrière de protection de l'autocall observée à maturité ou chaque jour
- [x] Autocall : date de strike dans le futur et best strike (lookback)
- [x] Devises : courbe de taux par devise (EUR, USD) et produits quanto

## Application

L'application Streamlit fonctionne comme un pricer de desk, sur une seule page lue de haut en bas (pas de barre latérale). Toute la page est visible dès l'arrivée ; tant qu'aucun sous-jacent n'est choisi, les champs de marché sont vides (pas de valeurs inventées) : on choisit une action, ou on les remplit à la main.

1. **le bandeau du haut** : on recherche le sous-jacent par nom ou ticker (« accor », « apple », « TTE », « Nestlé ») ; chaque résultat affiche son ticker, sa place de cotation et sa devise. En dessous, ses données de marché, téléchargées automatiquement et modifiables : spot (avec l'heure du dernier cours), vol, dividende, taux, spread de l'émetteur, marge, et les paramètres quanto si besoin. Elles servent aux trois produits. Les sources et les dates sont dans l'encadré dépliable « Sources des données » ;
2. **le produit** : on le choisit et on règle ses paramètres ;
3. le calcul ne se lance qu'au clic sur **Price** ; **le résultat** s'affiche en dessous, dans une grille compacte (explications en infobulle) avec le graphique du payoff à côté : coupon ou participation au pair, greeks, probabilités, heure du pricing et nombre de simulations. Puis le calendrier de l'autocall en tableau.

L'interface est compacte (petit bloc CSS, libellés courts) : sur un écran de 13 pouces (fenêtre de 1440 × 800), tout ce qui précède le bouton Price tient sans faire défiler la page.

![Application Streamlit](images/app.png)

```bash
streamlit run app.py
```

## Données de marché

| Paramètre | Calcul | Source |
|---|---|---|
| Spot | dernier cours (`fast_info["last_price"]`, différé d'environ 15 minutes), avec l'heure du dernier échange ; à défaut, dernière clôture | Yahoo Finance (`yfinance`) |
| Volatilité | écart-type des rendements log quotidiens sur 1 an × √252, sur les clôtures ajustées des dividendes | Yahoo Finance |
| Dividende | dividendes des 12 derniers mois / dernière clôture, converti en taux continu : $q = \ln(1 + D/S)$ | Yahoo Finance |
| Taux sans risque | taux zéro-coupon interpolé linéairement à la maturité du produit | [BCE](https://data.ecb.europa.eu/) : courbe des obligations d'État AAA de la zone euro (série `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_*`, modèle de Svensson, taux continus) |
| Spread de l'émetteur | 50 bp par défaut | saisie manuelle |

Le dernier cours sert au pricing **indicatif** en cours de séance. Dans une banque, le strike d'un produit est fixé sur le cours de clôture officiel de la date de strike, et les données temps réel viennent de Bloomberg ou Refinitiv (le temps réel Euronext est payant).

Les prix sont exprimés dans la devise de cotation de l'action. Yahoo cote les actions de Londres en **pence (GBp)** : cours et dividendes sont divisés par 100 et traités en livres (GBP). Même traitement pour les cents sud-africains (ZAc) et les agorot israéliens (ILA).

Les données et les résultats de recherche sont mis en cache une heure. Si Yahoo Finance ou la BCE ne répondent pas, l'application utilise des valeurs de secours (taux par défaut de 2,5 %) et le signale ; toutes les valeurs restent modifiables à la main.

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

**Coupons** (optionnels), sur un échéancier annuel, semestriel ou trimestriel ; taux annuels, un coupon de période vaut nominal × taux / fréquence :

- **coupons garantis** : les N premiers coupons, versés quoi qu'il arrive. Ce sont des flux certains, actualisés à r + spread comme le zéro-coupon ;
- **coupon conditionnel (type Phoenix)** aux dates suivantes : versé si le sous-jacent est au-dessus de la barrière. Sans mémoire, chaque coupon est un call digital, en formule fermée : coupon × e^(−r tᵢ) × N(d2), avec d2 = [ln(1 / barrière) + (r − q − σ²/2) tᵢ] / (σ √tᵢ). Avec mémoire, un coupon versé rattrape les coupons manqués : le flux dépend du chemin, donc Monte Carlo (seed fixe, prix reproductible). Comme les options, ces coupons sont actualisés à r.

Les coupons consomment du budget. On résout donc soit la **participation** (coupons fixés), soit le **taux du coupon conditionnel** (participation fixée) : les deux sont linéaires, `fair_participation` et `fair_conditional_coupon` divisent le budget restant par le coût d'une unité. Exemple sur Accor (5 ans, 2 coupons garantis de 1 %, puis coupon conditionnel à mémoire avec une barrière à 80 %, participation 30 %) : coupon conditionnel au pair de 3,8 % par an ; zéro-coupon 84,00 + options 6,98 + coupons garantis 1,90 + coupons conditionnels 6,12 = 99,00.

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

## Autocall Athena

Pas de coupon périodique : les coupons s'accumulent et ne sont versés **qu'au rappel**, multipliés par le nombre de périodes écoulées (effet « boule de neige »). Rappel à la 3e date : 100 + 3 coupons. À maturité, si le produit n'a jamais été rappelé, l'investisseur touche tous les coupons si le sous-jacent est au-dessus de la barrière de coupon finale, 100 s'il est au-dessus de la protection, et subit toute la baisse sinon.

Même classe que le Phoenix : `Autocall(coupon_type="athena")` (`PhoenixAutocall` reste disponible). Le test clé : sans période de non-rappel, un Athena est **exactement** un Phoenix à mémoire dont la barrière de coupon est égale à la barrière de rappel ; le test le vérifie flux par flux sur les mêmes trajectoires. Avec une période de non-rappel, ce n'est plus vrai : l'Athena ne verse rien pendant cette période.

Exemple sur Accor (5 ans, trimestriel, rappel 100 %, protection 60 %, marge 1 %) : coupon au pair de 18,9 % par an pour l'Athena, contre 10,9 % pour un Phoenix avec barrière de coupon à 70 %. Le coupon de l'Athena est plus élevé parce qu'il n'est versé que si le sous-jacent remonte au-dessus de 100 %.

### Effet airbag / oxygène (barrière finale abaissée)

Option de l'Athena (`final_coupon_barrier`) : à maturité, le capital **et tous les coupons accumulés** sont versés si le sous-jacent est au-dessus d'une barrière finale plus basse que la barrière de rappel (ex. rappel à 100 % pendant la vie du produit, 70 % à maturité). Sans l'option, la barrière finale est la dernière barrière de rappel. Le terme varie selon les émetteurs. Rien de tel pour le Phoenix : sa barrière de coupon est déjà distincte du rappel et l'effet mémoire rattrape les coupons à maturité.

Dans l'application, la case « Effet airbag / oxygène » est hors du formulaire : le champ « Barrière finale » apparaît dès qu'elle est cochée. Une barrière finale au-dessus de la dernière barrière de rappel est refusée.

Exemple sur Accor (Athena 5 ans, trimestriel, rappel 100 %, protection 60 %, marge 1 %) : coupon au pair de 18,8 % sans l'option, 15,6 % avec une barrière finale à 70 %. Les coupons sont plus souvent versés à maturité, donc la banque peut en offrir moins.

## Effet airbag sur le capital

Option des deux autocalls (`airbag=True`) : sous la barrière de protection, la perte se calcule **depuis la barrière** et non depuis 100. Avec une barrière à 60 % et une fin à 45 %, l'investisseur récupère 100 × 45 / 60 = 75 au lieu de 45. Le remboursement devient continu, sans saut à la barrière : plus confortable pour l'investisseur, plus facile à couvrir pour la banque, mais payé par un coupon plus bas.

À maturité, l'investisseur a vendu 100 / (B × S0) puts de strike B × S0, au lieu d'un put de strike S0 et d'une digitale. Le test le vérifie avec la formule fermée de Black-Scholes, dans le cas sans coupon ni rappel.

Exemple sur Accor (Phoenix 5 ans, coupon 70 %, protection 60 %) : coupon au pair de 8,1 % avec airbag contre 10,9 % sans ; le remboursement moyen en cas de perte passe de 38,4 à 63,9.

## Barrière de protection quotidienne

Option des autocalls (`protection_barrier_type="daily"`) : la barrière est activée si **une seule clôture** depuis le strike passe dessous. À maturité, si le produit n'a pas été rappelé, l'investisseur subit la baisse dès que la barrière a été activée et que le sous-jacent finit sous 100 % : une fin à 80 % peut faire perdre de l'argent, ce qui est impossible avec une barrière à maturité.

Simulation : 252 pas par an, par paquets de 20 000 trajectoires et une période d'observation à la fois, en ne gardant que les performances aux dates d'observation et le plus bas de chaque trajectoire. L'airbag est refusé avec cette barrière. Tests : sur les mêmes trajectoires, la barrière quotidienne ne rapporte jamais plus que l'européenne ; avec une barrière à 0, les deux sont identiques ; le coupon au pair est plus élevé.

Exemple sur Accor (Phoenix 5 ans, coupon 70 %, protection 60 %) : coupon au pair de 12,0 % en quotidien contre 10,9 % à maturité ; probabilité de perte de 16,9 % contre 12,8 %.

## Strike dans le futur et best strike

**Strike dans le futur** (`strike_delay`) : le niveau initial sera fixé plus tard, mais tout le produit est en % de ce niveau, donc il se price dès aujourd'hui. Dans le modèle (GBM), les performances après le strike ne dépendent pas du niveau au strike : seule l'actualisation change. Le test le vérifie exactement (prix = prix d'un strike immédiat × e^(−(r + spread) × délai)). Le nominal étant payé au strike, le coupon au pair ne change qu'à travers le taux, lu sur la courbe au délai + maturité. Le delta est nul avant le strike.

**Best strike** (`lookback_period`, `lookback_frequency`) : le niveau initial est le **plus bas** des cours pendant une période après le strike (clôtures quotidiennes ou mensuelles). Toutes les barrières sont en % de ce niveau, plus bas : rappel plus probable, protection mieux placée. Simulation sur une grille de dates quelconque (`simulate_gbm_on_grid`).

**Calendrier calé sur le best strike** (`calendar_start`) : les observations partent d'une date d'ancrage, et non du strike :

> ancrage = max(dernière date de strike, aujourd'hui + 14 jours)

**Dans l'app, le best strike se définit par sa date de fin** (dans les 12 prochains mois) et une fréquence. Les fixings vont d'aujourd'hui à cette date (`fixings_best_strike` dans `pricer/schedule.py`) :

- mensuel : on part de la date de fin et on recule d'un mois tant que la date est ≥ aujourd'hui (au 09/12/2026 avec une fin au 09/02/2027 : 09/12, 09/01 → 11/01 car samedi, 09/02, donc 3 fixings) ;
- quotidien : tous les jours de bourse de la période ;
- dates choisies : les jours cochés dans le calendrier.

Chaque date fermée est décalée au jour de bourse suivant. **Le strike est le premier fixing** : s'il tombe aujourd'hui, son niveau est le spot actuel (délai nul) et seuls les fixings suivants sont simulés (`parametres_best_strike`).

La dernière date de strike est le dernier fixing du best strike, ou la date de strike sans best strike. Observations : ancrage + 1 période, + 2 périodes… ; maturité : ancrage + durée du produit. La règle est calculée sur les vraies dates dans `pricer/schedule.py`, puis passée au modèle en années : le tableau du calendrier et le prix utilisent le même ancrage.

**Deux effets opposés** sur le coupon au pair :
- le niveau initial plus bas rend le produit plus favorable : à calendrier identique, le coupon **baisse** avec la durée du best strike (ex. 8,8 % → 7,6 % de 0 à 5 mois, test `test_lookback_a_calendrier_identique_le_coupon_baisse`) ;
- mais pendant le best strike, l'investisseur a payé le nominal sans toucher de coupon, et tous les flux arrivent plus tard. Avec le calendrier décalé, le coupon peut donc **monter** (7,1 % → 7,6 % avec 5 mois de best strike mensuel, test `test_lookback_calendrier_decale_le_coupon_peut_monter`).

Exemple sur Accor (Phoenix par défaut de l’app, barrière de coupon 70 %, protection 60 %, strike aujourd'hui) : coupon au pair de 11,3 % sans best strike (calendrier à J+14), 9,7 % avec 2 mois de best strike quotidien (calendrier à partir du 42e jour ouvré) ; probabilité de perte de 7,5 % contre 13,3 %. Ici, l'effet du niveau initial l'emporte.

## Jours de bourse et dates de best strike choisies

Toutes les dates du calendrier (strike, fixings, observations, maturité) sont des **jours de bourse de la place de cotation** du sous-jacent : une date qui tombe un week-end ou un jour férié est décalée au jour de bourse suivant. Les jours fériés viennent de la librairie `exchange_calendars` (Paris `XPAR`, New York `XNYS`, Londres `XLON`, Suisse `XSWX`…), calculés jusqu'à 13 ans à l'avance. La place est retrouvée avec le suffixe du ticker Yahoo (`AC.PA` → Paris, `VOD.L` → Londres, pas de suffixe → New York) ; place inconnue : week-ends seulement. Exemple : une observation le lundi 25/12/2028 passe au mercredi 27/12 à Paris (le 26 est aussi fermé), mais au mardi 26/12 à New York.

**Best strike sur dates choisies** (`lookback_frequency="custom"`, `lookback_dates`) : en plus de « quotidiens » et « mensuels », on coche les dates de fixing dans un calendrier, un onglet par mois, sur la période du best strike. Les jours de fermeture sont grisés et impossibles à cocher. Les dates passent au modèle en années (jours / 365) ; la simulation se fait sur ces dates (`simulate_gbm_on_grid`). Test : des dates choisies régulières (1, 2 et 3 mois, ou 21 jours sur 252) donnent exactement le même prix que le mode mensuel ou quotidien correspondant.

## Paniers : worst-of, best-of et panier pondéré (jusqu'à 3 actions)

Pour chaque action, la performance est Pᵢ = Sᵢ / Sᵢ₀. La performance du panier vaut :

- **worst-of** : la plus mauvaise, min(Pᵢ). C'est le format le plus vendu : l'investisseur porte le risque de la plus mauvaise action, ce qui paie un coupon plus élevé ;
- **best-of** : la meilleure, max(Pᵢ) ;
- **panier pondéré** : Σ wᵢ Pᵢ, poids qui somment à 100 % (équipondéré par défaut).

Toutes les règles des produits (rappel, coupon, protection, airbag, mémoire, best strike) s'appliquent à la performance du panier. Sous la protection, le remboursement vaut 100 × performance du panier (worst-of : celle de la plus mauvaise action). Barrière quotidienne : chaque jour, la performance du panier. Best strike : chaque action a son propre niveau de référence. Calendrier : une date n'est retenue que si **toutes** les places sont ouvertes.

**Modèle** (`pricer/basket.py`) : un GBM par action, avec des chocs corrélés. On tire des normales indépendantes Z et on calcule Z_corr = Z Lᵀ, où L est la décomposition de Cholesky de la matrice de corrélation. Une matrice incohérente (non définie positive) est refusée avec un message clair ; une corrélation de 1 est acceptée. La corrélation est estimée sur un an de rendements log quotidiens, **sur les dates communes** aux places, et reste modifiable. Tous les produits sur panier passent par Monte Carlo ; avec une seule action, on retrouve exactement le produit actuel, sur les mêmes tirages (test).

**Greeks** : delta et vega **par action**, et sensibilité à la corrélation (variation du prix si toutes les corrélations montent de 10 points). L'investisseur d'un worst-of est **« long corrélation »** : quand les actions bougent ensemble, il y a moins de chances qu'une seule s'effondre, donc le coupon au pair d'un worst-of baisse quand la corrélation monte.

Exemple réel (09/12/2026, Phoenix par défaut de l’app, barrière de coupon 70 %, protection 60 %) : coupon au pair de 11,3 % sur Accor seule, **32,1 %** sur un worst-of Accor / Kering / SAP (corrélations 0,48, 0,16 et 0,16).

## Volatilité implicite (actions américaines)

La vol historique mesure les variations passées du cours. Un desk utilise plutôt la **vol implicite** : celle que le marché met dans le prix des options cotées aujourd'hui. Elle dépend du strike (le **skew** : sur les actions, les puts loin sous le spot sont cotés avec une vol plus haute) et de la maturité.

**Calcul** (`pricer/implied_vol.py`, `market_data.fetch_option_chain`) :

- chaînes d'options Yahoo Finance, **8 échéances au plus, de 1 mois à 2 ans** (cache d'une heure) ;
- prix = **milieu (bid + ask) / 2**, pas le dernier prix, qui peut dater. La colonne `impliedVolatility` de Yahoo n'est pas utilisée : on recalcule soi-même ;
- options exclues : sans bid, avec ask ≤ bid, écart bid-ask > 30 % du milieu, ni volume ni open interest, à moins de 7 jours de l'échéance, strike hors de 50 % à 150 % du spot ;
- **options hors de la monnaie seulement** : puts sous le forward, calls au-dessus. Les options sur actions américaines sont **américaines** (exerçables à tout moment). Pour les options hors de la monnaie, la prime d'exercice anticipé est faible : Black-Scholes (européen) reste une bonne approximation ;
- inversion de Black-Scholes avec `brentq` sur [0,1 % ; 300 %] ; taux de la courbe USD à la maturité de l'option, dividende continu déjà calculé, temps = jours calendaires / 365. Un prix hors des bornes de non-arbitrage donne « pas de vol » plutôt qu'une valeur fausse.

**Actions européennes** : Yahoo ne fournit pas les options cotées sur Euronext ni sur Xetra (vérifié le 10/12/2026 sur AC.PA, MC.PA, TTE.PA et SAP.DE : aucune échéance). Pour ces actions, l'app garde la vol historique.

Exemple (Apple, 10/12/2026, échéance janvier 2027) : vol implicite d'environ 37 % à 80 % du spot, 23 % à la monnaie et 21 % à 120 % : un skew marqué.

### Nappe de vol et choix de la vol pour le pricing

**Nappe** (`NappeDeVol`) : pour une échéance cotée, vol linéaire en log-moneyness ln(K/F) ; entre deux échéances, interpolation linéaire de la **variance totale** w = σ² T (la variance totale croît avec la maturité, l'interpoler évite des incohérences de calendrier). Au-delà de la dernière échéance cotée (2 ans au plus, souvent 1,5 an), **vol prolongée à plat**, ce que l'app signale : un autocall 5 ans dépasse les options listées.

**Trois sources de vol au choix** (dans le bandeau, quand l'action a des options cotées) :

1. **Historique** : le champ Vol du bandeau (seule possible sans options cotées, et pour les paniers) ;
2. **Implicite à la monnaie** : vol de la nappe à K = forward, à la maturité du produit ;
3. **Implicite au niveau de la barrière** : vol à K = barrière de protection × spot (ex. 60 %), à la maturité du produit. La note à capital garanti n'a pas de barrière : elle reste à la monnaie.

**Pourquoi la vol à la barrière ?** L'investisseur d'un autocall ou d'une reverse convertible **vend un put loin sous le spot**. Le marché cote ces puts avec une vol plus élevée (le skew). Avec une vol unique à la monnaie, ce put est trop bon marché : le produit paraît valoir plus pour l'investisseur, et le coupon au pair est **sous-estimé**. À l'inverse, la vol à la barrière appliquée partout gonfle aussi la partie à la monnaie (rappel, coupons) : le coupon est alors plutôt **surestimé**. L'app affiche donc les deux comme une **fourchette approximative**. La vraie solution est un modèle qui reproduit tout le smile (vol locale ou Heston) : une étape future.

Exemple réel (Apple, 10/12/2026, Phoenix 5 ans par défaut) : coupon au pair de 8,5 % avec la vol historique, et **9,8 % → 13,6 %** avec la vol implicite à la monnaie (28,2 %) puis à la barrière de 60 % (36,4 %).

### Affichage

- **Bandeau** : la source de vol choisie et sa valeur à 1 an et 5 ans (à la barrière du produit affiché), avec la date de la chaîne d'options. Sans options cotées (actions européennes), un message indique que seule la vol historique est disponible.
- **Encadré repliable « Smile de vol implicite et structure par terme »** : vol implicite en fonction du strike (4 échéances) et vol à la monnaie par maturité.
- **Résultat** : le coupon (ou la participation) au pair avec la vol choisie, la fourchette vol à la monnaie → vol à la barrière (autocall, reverse convertible), et le même calcul **avec la vol historique** pour comparaison. La légende précise la vol utilisée, sa maturité, et si elle est prolongée à plat.

## Devises et produits quanto

**Produit dans la devise du sous-jacent** : le taux sans risque vient de la courbe de cette devise.

| Devise | Source | Remarque |
|---|---|---|
| EUR | courbe AAA de la BCE | taux zéro-coupon, continus |
| USD | courbe du Trésor américain (CSV quotidien de home.treasury.gov) ; secours Yahoo `^IRX`, `^FVX`, `^TNX` | taux « par » à composition semestrielle, convertis en continu : 2 ln(1 + y/2) |
| GBP, CHF | aucune source automatique | taux à saisir à la main ; le pricing est bloqué tant qu'il manque |

**Produit quanto** (ex. autocall sur Apple payé en EUR) : la performance est calculée en devise locale et payée en euros, sans conversion. Le drift du sous-jacent devient r(USD) − q − ρ σ σ_FX, et les flux sont actualisés en EUR. Plutôt que de modifier les produits, on passe un dividende « quanto-ajusté » q' = q + r(EUR) − r(USD) + ρ σ σ_FX : les formules et le Monte Carlo existants donnent alors le bon prix.

ρ et σ_FX sont calculés sur un an de rendements quotidiens, après alignement des dates (jours fériés différents), avec le change exprimé en **devise du produit par unité de devise du sous-jacent** : `USDEUR=X` (euros pour 1 dollar), l'inverse de `EURUSD=X`.

Exemple (note à capital garanti 5 ans sur Apple) : participation au pair de 72,0 % en USD, contre 45,3 % en EUR quanto. L'essentiel vient de l'écart de taux (3,0 % en EUR contre 4,8 % en USD) : le zéro-coupon coûte plus cher en euros et laisse moins pour les options.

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
├── market.py          # objet Market (spot, taux, dividende, vol, spread)
├── market_data.py     # téléchargement et calcul des données de marché
├── schedule.py        # calendrier de l'autocall en tableau (dates calendaires, export CSV / Excel)
├── calendars.py       # jours de bourse par place de cotation (exchange_calendars)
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

- Volatilité constante pendant toute la simulation (pas de vol locale ni stochastique).
- **Vol implicite : une seule vol par pricing.** Pour les actions américaines, l'app prend une vol de la nappe (à la monnaie ou à la barrière) mais la simulation reste à vol constante : elle ne reproduit pas tout le smile (il faudrait de la vol locale ou Heston). Au-delà de la dernière échéance cotée (environ 1,5 an), la vol est prolongée à plat. Actions européennes et paniers : vol historique seulement (pas d'options européennes sur Yahoo).
- Dividende estimé sur les 12 derniers mois : un desk utiliserait les dividendes futurs anticipés (futures sur dividendes, consensus des analystes).
- Taux et dividendes constants sur la durée du produit : le taux est celui de la courbe à la maturité, sans structure par terme dans la simulation.
- Taux sans risque sur la courbe des États AAA : les banques actualisent plutôt sur la courbe €STR (OIS).
- Courbe USD : taux « par » du Trésor, et non taux zéro-coupon (écart faible). Pas de courbe automatique en GBP ni en CHF : le taux est à saisir à la main.
- **Quanto : corrélation estimée sur des clôtures non synchrones.** La clôture de la Bourse de New York (22 h à Paris) et celle du taux de change sur Yahoo ne tombent pas à la même heure. Une partie des mouvements communs se retrouve donc sur deux jours différents, ce qui tend à **sous-estimer** la corrélation ρ, et donc la correction de drift ρ σ σ_FX. Un desk utiliserait des prix synchrones ou des rendements sur plusieurs jours. ρ est modifiable dans le formulaire.
- Données Yahoo Finance gratuites, sans garantie : cours **différés** (environ 15 minutes), parfois manquants ou corrigés après coup.
- Paniers : toutes les actions doivent être dans la devise du produit (pas encore de panier multi-devises ni quanto). Corrélation historique constante, estimée sur des clôtures de places différentes (Paris et Francfort ferment à la même heure, mais pas Paris et New York).
- Panier à barrière quotidienne : les greeks (14 repricings pour 3 actions) sont calculés sur 10 000 trajectoires au lieu de 50 000, pour rester à une vingtaine de secondes.
