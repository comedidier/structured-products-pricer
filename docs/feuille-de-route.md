# Feuille de route : se rapprocher d'un pricer de banque

Chaque étape est indépendante et doit être faite séparément :
code, tests, `pytest` vert, app vérifiée, puis un commit.
Les étapes sont classées de la plus simple à la plus avancée.

---

## Étape 1 : recherche de n'importe quel sous-jacent ✅ fait

**Objectif** : taper un nom ou un ticker (« apple », « TTE », « Nestlé ») et choisir parmi les résultats.

- Recherche via `yf.Search(requete, max_results=10).quotes` (vérifier que la version installée de yfinance le propose). Garder les résultats de type `EQUITY` ; les indices et ETF sont optionnels.
- Afficher pour chaque résultat : nom, ticker, place de cotation et **devise de cotation**.
- Garder la liste du CAC 40 comme accès rapide (favoris). *(Retirée à l'étape 9a.)*
- **Piège** : Yahoo cote les actions de Londres en **pence (GBp)** et non en livres (GBP). Il faut diviser le spot et les dividendes par 100 et traiter la devise comme GBP.
- Mettre les résultats de recherche en cache.
- Tests (hors ligne) : la fonction qui filtre et met en forme les résultats de recherche, et la conversion GBp → GBP.

## Étape 2 : dernier cours disponible ✅ fait

> Source : on reste sur **Yahoo Finance (yfinance)**. Boursorama ne propose pas d'API publique, et récupérer ses pages automatiquement (scraping) est fragile et contraire à ses conditions d'utilisation. Les API gratuites sérieuses (Twelve Data, Alpha Vantage…) couvrent mal ou pas du tout Euronext dans leur offre gratuite. Le temps réel Euronext est payant : les banques passent par Bloomberg ou Refinitiv. Si besoin plus tard, prévoir une source de secours avec clé API, stockée dans une variable d'environnement et **jamais commitée sur GitHub**.

- Spot = `Ticker.fast_info["last_price"]`, avec l'heure du dernier échange. Si la valeur n'est pas disponible, revenir à la dernière clôture.
- Afficher clairement « Dernier cours (différé) » avec l'horodatage : les données Yahoo sont **différées** (environ 15 minutes sur Euronext).
- La vol historique et les dividendes restent calculés sur les **clôtures**.
- À savoir : dans une vraie banque, le strike d'un produit est fixé sur le **cours de clôture officiel de la date de strike**. Le dernier cours sert au pricing indicatif en cours de séance.

## Étape 3 : période de non-rappel (autocall) ✅ fait

- Nouveau paramètre `no_call_periods: int = 0` : pas de rappel automatique aux N premières dates d'observation.
- Pendant cette période, les coupons Phoenix restent observés normalement. Seul le rappel est désactivé.
- Bonus : barrière de rappel **dégressive** (step-down), par exemple 100 % puis −2 % par an. Accepter une liste de niveaux, un par date d'observation.
- Tests :
  - avec `no_call_periods = 4`, la probabilité de rappel aux 4 premières dates vaut exactement 0 ;
  - si toutes les dates sont en non-rappel, le produit vaut exactement le même produit avec une barrière de rappel infinie, sur les mêmes tirages ;
  - le step-down avec une liste constante donne le même prix que la barrière fixe.

## Étape 4 : autocall Athena ✅ fait

**Définition** : pas de coupon périodique. Le coupon n'est versé qu'**au moment du rappel**, multiplié par le nombre de périodes écoulées (effet « boule de neige »).
- Rappel à la date i (perf ≥ barrière de rappel) : 100 + i × coupon de la période.
- À maturité, si jamais rappelé :
  - perf ≥ barrière de coupon finale (souvent égale à la barrière de rappel) : 100 + n × coupon ;
  - barrière de protection ≤ perf < barrière finale : 100 ;
  - perf < barrière de protection : 100 × perf.
- Implémentation conseillée : une classe générale `Autocall` avec `coupon_type: "phoenix" | "athena"` (garder `PhoenixAutocall` comme alias pour ne rien casser), et un paramètre `final_coupon_barrier`.
- **Point clé à tester** : sans période de non-rappel, un Athena est **exactement** un Phoenix avec effet mémoire dont la barrière de coupon est égale à la barrière de rappel. Le test doit vérifier l'égalité sur les mêmes trajectoires.
- Avec une période de non-rappel, l'équivalence ne tient plus : l'Athena ne verse rien pendant le non-rappel.
- Tests à la main : rappel à la 3e date → 100 + 3 coupons ; jamais rappelé et fin à 65 % avec protection 60 % → 100 sans coupon.

### Étape 4 bis : effet airbag (Athena et Phoenix) ✅ fait

**Définition** : sous la barrière de protection, la perte n'est plus calculée depuis 100, mais **depuis la barrière**.
- Sans airbag (barrière à 60 %, fin à 45 %) : remboursement de 45.
- Avec airbag : remboursement de 100 × 45 % / 60 % = 75.
- Le remboursement devient **continu** : plus de « saut » entre 60 et 59,9 %. Le produit est plus confortable pour l'investisseur et plus facile à couvrir pour la banque, mais le coupon est plus bas.
- Décomposition à maturité : on vend (nominal / (B × S0)) puts de strike B × S0, au lieu d'un put de strike S0 plus une digitale.
- Paramètre : `airbag: bool = False`, utilisable avec le Phoenix et l'Athena. À réserver à la barrière **européenne** (refuser la combinaison avec une barrière quotidienne, avec un message clair).
- Tests :
  - trajectoire à la main : fin à 45 %, barrière à 60 % → 75 ;
  - continuité : remboursement à 60 % ≈ remboursement à 59,99 % ;
  - cas limite avec formule fermée (coupon nul, jamais rappelé) : prix = 100 e^(-rT) − 100 / (B × S0) × Put(K = B × S0), sur les mêmes conventions d'actualisation ;
  - coupon au pair plus bas avec airbag.

## Étape 5 : barrière de protection quotidienne ou européenne (autocall) ✅ fait

- Nouveau paramètre `protection_barrier_type: "european" | "daily"` (la reverse convertible le gère déjà).
- Refuser `airbag=True` avec une barrière quotidienne, avec un message clair, et le tester (reporté de l'étape 4 bis : le paramètre n'existait pas encore).
- Barrière quotidienne : elle est activée si **une clôture quotidienne** depuis le strike est passée sous la barrière. À maturité, si le produit n'a pas été rappelé :
  - barrière activée **et** perf finale < 100 % : remboursement de 100 × perf ;
  - sinon : 100.
  Contrairement au cas européen, une fin à 80 % peut faire perdre de l'argent.
- Simulation : 252 pas par an, observations tous les 252 / fréquence pas, par **paquets** de 20 000 trajectoires. On ne garde que les performances aux dates d'observation et le minimum courant.
- Tests :
  - prix avec barrière quotidienne ≤ prix avec barrière européenne (la quotidienne est moins favorable à l'investisseur) ;
  - avec une barrière de protection à 0, les deux sont égaux ;
  - coupon au pair plus élevé en quotidien.

## Étape 6 : date de strike dans le futur et best strike ✅ fait

**Strike dans le futur (« forward start »)** : le niveau initial n'est pas encore connu, mais tout le produit est exprimé en % de ce niveau, donc on peut le pricer dès aujourd'hui.
- Tous les flux sont décalés de (date de strike − aujourd'hui) et actualisés depuis aujourd'hui. Le taux est lu sur la courbe à la bonne maturité (délai avant le strike + maturité).
- Dans le modèle (GBM, paramètres constants), la performance après le strike ne dépend pas du niveau au strike. Le prix d'un forward start ne diffère donc que par l'actualisation et les taux. C'est une bonne vérification : un test doit le montrer.
- Saisie : date de strike ≥ aujourd'hui (refuser une date passée), avec un calendrier d'observations construit à partir de cette date.

**Best strike (lookback)** : le niveau initial n'est pas le cours du jour de strike, mais **le plus bas** des cours observés pendant une période après le lancement (ex. clôtures quotidiennes pendant 3 mois, ou une observation par mois).
- Toutes les barrières (rappel, coupon, protection) sont exprimées en % de ce niveau.
- Le niveau de référence est plus bas, donc le produit est plus favorable à l'investisseur : rappel plus probable, coupons plus souvent payés, protection mieux placée. Le **coupon au pair baisse**.
- Paramètres : `lookback_period` (en années ou en mois) et `lookback_frequency` (quotidienne ou mensuelle). La première date d'observation tombe après la fin de la période de lookback.
- Simulation : ajouter dans `monte_carlo.py` une fonction qui simule sur une **grille de dates quelconque** (dates du lookback, puis dates d'observation), par exemple `simulate_gbm_on_grid(S0, r, q, sigma, times, n_paths, seed)`. On simule le niveau depuis aujourd'hui, on prend le minimum sur la période de lookback, et on calcule les performances par rapport à ce minimum.
- Tests :
  - lookback de durée nulle → même prix que sans lookback ;
  - le coupon au pair baisse quand la période de lookback s'allonge ;
  - le niveau de référence est toujours ≤ le cours au début de la période ;
  - `simulate_gbm_on_grid` avec une grille régulière donne les mêmes résultats que `simulate_gbm`.

## Étape 7 : devises (EUR, USD, GBP, CHF) ✅ fait

**7a. Produit dans la devise du sous-jacent** (Apple → USD, Nestlé → CHF) : il faut seulement la courbe de taux de cette devise.
- EUR : courbe BCE (déjà en place).
- USD : courbe des taux du Trésor américain (données quotidiennes publiques sur home.treasury.gov). À défaut, les indices Yahoo `^IRX` (3 mois), `^FVX` (5 ans), `^TNX` (10 ans).
- GBP (Bank of England) et CHF (BNS, data.snb.ch) : sources plus difficiles à automatiser. Commencer par un taux saisi à la main, clairement signalé dans l'app.

**7b. Produit dans une autre devise que le sous-jacent = quanto** (ex. autocall sur Apple, payé en EUR, sans risque de change pour l'investisseur) :
- La performance est calculée en devise locale et payée en devise du produit, sans conversion.
- Le drift du sous-jacent devient : r(devise du sous-jacent) − q − ρ σ_S σ_FX
  - σ_FX : vol historique du taux de change ;
  - ρ : corrélation historique entre les rendements de l'action (en devise locale) et ceux du taux de change, exprimé en **devise du produit par unité de devise du sous-jacent**. Pour Apple payé en EUR, c'est EUR par USD, donc l'inverse de `EURUSD=X`. **Attention au sens du taux de change : c'est l'erreur classique.**
- Actualisation avec la courbe de la devise du produit.
- Aligner les dates avant de calculer ρ (jours fériés différents selon les marchés).
- Tests : avec ρ = 0 ou σ_FX = 0, seul l'écart de taux joue ; la correction de drift a le bon signe.

## Étape 8 (en pause) : rappel au gré de l'émetteur (callable), note à capital garanti et reverse convertible

> Mise de côté pour le moment. On y reviendra plus tard.

**Définition** : à chaque date de rappel (après une éventuelle période de non-rappel), l'émetteur **peut** rembourser le produit au prix de rappel (ex. 100 % + coupon du jour). Il le fait quand c'est dans son intérêt : quand ce qu'il doit encore payer vaut plus que le prix de rappel. C'est une option **bermudéenne** détenue par l'émetteur. L'investisseur l'a vendue, et il est payé par un coupon ou une participation plus élevés.

**Méthode : Longstaff-Schwartz (Monte Carlo + régression)**
1. Simuler les trajectoires et calculer les flux sans rappel.
2. Remonter le temps depuis la dernière date de rappel. Pour chaque date, régresser les flux futurs actualisés sur des fonctions de l'état (perf, perf², et un indicateur de barrière activée pour la reverse convertible quotidienne) pour estimer la **valeur de continuation**.
3. L'émetteur rappelle si prix de rappel < valeur de continuation estimée. On met alors à jour les flux de la trajectoire.
4. Utiliser deux jeux de trajectoires indépendants, un pour estimer la régression et un pour pricer, pour éviter de « voir le futur ».

À savoir : une règle de rappel estimée n'est jamais parfaitement optimale. Comme l'émetteur rappelle « trop mal », le prix obtenu pour l'investisseur est légèrement **surestimé** (borne haute).

- Note à capital garanti : l'émetteur rappelle quand le sous-jacent a beaucoup monté, ce qui plafonne en pratique la hausse de l'investisseur.
- Reverse convertible : l'émetteur rappelle quand le coupon devient trop cher par rapport au marché (sous-jacent en hausse ou vol en baisse).
- Tests :
  - **valider d'abord le moteur** sur un put américain classique (Longstaff-Schwartz 2001 : S = 36, K = 40, r = 6 %, σ = 20 %, T = 1, prix de référence ≈ 4,48) ;
  - prix callable ≤ prix non callable ;
  - prix de rappel très élevé → égal au produit non callable ;
  - coupon (ou participation) au pair plus élevé si callable.

## Idées pour la suite (ce que font les vrais pricers)

- **Worst-of** sur plusieurs actions, avec simulation corrélée (décomposition de Cholesky) : c'est le format le plus vendu.
- **Vol implicite et smile** à la place de la vol historique.
- **Solveur général** : choisir le paramètre à résoudre (coupon, barrière, prix d'émission) et fixer les autres.
- **Term sheet en PDF** généré automatiquement.
- **Prix bid/ask** sur le marché secondaire.

---

## Étape 9 : retours d'utilisation de Côme

Cinq changements indépendants. Faire un commit par point, avec `pytest` vert à chaque fois.

### 9a. Interface : sous-jacent et données de marché ✅ fait

- **Supprimer les favoris CAC 40** : une seule barre de recherche pour toutes les actions. Retirer `pricer/data/cac40.py` et ses tests s'ils ne servent plus.
- **Le sous-jacent fait partie des données de marché** : nom, ticker, place de cotation et devise en tête de l'encadré.
- **L'encadré « Données de marché » passe sous le formulaire et le résultat**, au lieu d'être au-dessus.

### 9b. Calendrier sous forme de tableau (type Excel) ✅ fait

Remplacer le graphique « Calendrier de rappel » par un tableau, une ligne par événement :

| Colonne | Contenu |
|---|---|
| Date | vraie date calendaire (jj/mm/aaaa), ajustée en jour ouvré (voir 9e) |
| Événement | « Fixing best strike », « Strike », « Observation coupon », « Observation coupon + rappel », « Observation (non-rappel) », « Maturité » |
| Barrière de rappel | en %, vide pendant le non-rappel |
| Barrière de coupon | en % (Phoenix) ; pour l'Athena, coupon versé en cas de rappel (i × coupon) |
| Barrière de protection | en %, uniquement à maturité, avec son type (européenne / quotidienne) |

- Bouton pour télécharger le tableau en CSV ou Excel.
- Test : nombre de lignes, ordre des dates, barrière de rappel vide sur les dates de non-rappel, niveaux du step-down.

### 9c. Effet airbag / oxygène sur l'Athena (barrière de rappel finale abaissée) ✅ fait

**Définition retenue** (le terme varie selon les émetteurs) : à maturité, l'Athena rembourse le capital **et tous les coupons** si le sous-jacent est au-dessus d'une barrière finale plus basse que la barrière de rappel (ex. rappel à 100 % pendant la vie du produit, mais 80 % ou 60 % à maturité). Uniquement pour l'Athena : sur un Phoenix, la barrière de coupon est déjà distincte de la barrière de rappel et l'effet mémoire rattrape déjà les coupons à maturité.

- Le code le gère déjà : c'est le paramètre `final_coupon_barrier` de l'Athena. Il faut surtout revoir l'interface.
- **Interface** (Athena uniquement) : une case « Effet airbag / oxygène (barrière finale abaissée) ». Si elle est cochée, un champ « Barrière finale » apparaît **juste en dessous**. Sinon, la barrière finale est égale à la dernière barrière de rappel.
  - Comme pour le choix Phoenix / Athena, la case doit être **hors du formulaire**, sinon le champ n'apparaît qu'après un clic sur Price.
- **L'option actuelle « airbag » est conservée**, juste en dessous, mais renommée pour éviter la confusion, par exemple « Airbag sur le capital (perte calculée depuis la barrière) ».
- Tests : case décochée → identique à avant ; barrière finale à 60 % et fin à 70 % → 100 + n coupons ; coupon au pair plus bas avec une barrière finale abaissée.

### 9d. Calendrier calé sur le best strike ✅ fait

**Nouvelle règle** (remplace celle de l'étape 6, où le calendrier partait de la date de lancement) :

> Date d'ancrage du calendrier = max(dernière date de strike, aujourd'hui + 14 jours)

- La dernière date de strike est la dernière date de fixing du best strike, ou la date de strike s'il n'y a pas de best strike.
- Les dates d'observation sont : ancrage + 1 période, ancrage + 2 périodes, etc. La maturité est : ancrage + durée du produit.
- La contrainte « la période de lookback doit se terminer avant la 1re observation » devient inutile : la supprimer.
- **Conséquence à vérifier et à expliquer** : avec ce calendrier, l'investisseur immobilise son capital pendant le best strike sans toucher de coupon. Le coupon au pair peut donc **augmenter** avec la durée du lookback au lieu de baisser (Claude Code l'avait mesuré à l'étape 6 : 7,10 % → 7,61 %). Remplacer le test « le coupon baisse avec le lookback » par un test qui **sépare les deux effets** : à calendrier identique, un niveau de référence plus bas fait baisser le coupon.
- Tests : ancrage sur J+14 si le strike est plus proche ; ancrage sur le dernier fixing sinon ; dates d'observation et maturité correctes.

### 9e. Dates de best strike personnalisées et jours fériés ✅ fait

- Utiliser le calendrier de la place de cotation avec la librairie `exchange_calendars` (Paris `XPAR`, New York `XNYS`, Londres `XLON`, Suisse `XSWX`…), en faisant correspondre la place Yahoo au bon calendrier.
- **Toutes les dates** (strike, fixings, observations, maturité) sont ajustées au jour ouvré suivant si elles tombent un jour de fermeture.
- **Best strike personnalisé** : en plus de « quotidien » et « mensuel », un mode « dates choisies ». L'utilisateur coche les dates de fixing dans un calendrier où **les jours de fermeture sont grisés et impossibles à sélectionner**. `st.date_input` ne sait pas griser des jours : utiliser par exemple un `st.data_editor` (une ligne par jour, case à cocher, jours fermés désactivés) ou un composant calendrier si un composant fiable existe.
- Côté pricer : `simulate_gbm_on_grid` accepte déjà des dates quelconques, il suffit de lui passer les dates choisies.
- Tests : un jour férié (ex. 25 décembre à Paris) n'est jamais proposé ; une observation qui tombe un samedi est décalée au lundi ; des dates choisies régulières donnent le même prix que le mode « quotidien » ou « mensuel » correspondant.

---

## Étape 10 : deuxième série de retours de Côme

Trois changements indépendants, un commit par point, `pytest` vert à chaque fois.

### 10a. Mise en page horizontale, sans barre latérale ✅ fait

- **Supprimer la barre latérale de gauche.** Tout se fait sur la page principale (`layout="wide"`).
- **Un bandeau horizontal en haut** (une ou deux lignes de `st.columns`), qui regroupe :
  - le **sous-jacent** : barre de recherche, puis nom, ticker, place et devise ;
  - les **données de marché** : spot (avec l'heure), vol, dividende, taux, spread de l'émetteur, marge, devise du produit et paramètres quanto si besoin.
  Chaque valeur reste modifiable. Les sources et les dates détaillées passent dans un `st.expander` « Sources des données ».
- **En dessous** : le choix du produit et ses paramètres, puis le bouton Price.
- **Encore en dessous** : le résultat, puis le calendrier en tableau.
- Adapter les tests de l'app (ils retrouvent les champs par libellé, ça devrait limiter les changements).

### 10b. Best strike : choix de la date de fin sur un calendrier ✅ fait

Remplacer le champ « durée du best strike en mois » par une logique de dates :

- **L'utilisateur choisit la dernière date de best strike** dans un calendrier limité aux **12 prochains mois**, et une fréquence : **mensuelle**, **quotidienne** ou **dates choisies** (le mode 9e reste disponible).
- **Les dates de fixing vont d'aujourd'hui jusqu'à cette date de fin** :
  - mensuelle : on part de la date de fin et on recule d'un mois à chaque fois, tant que la date est ≥ aujourd'hui. Exemple au 9 décembre 2026 avec une fin le 9 février 2027 : 9 décembre 2026, 9 janvier 2027, 9 février 2027 ;
  - quotidienne : tous les jours de bourse entre aujourd'hui et la date de fin.
- Chaque date qui tombe un jour de fermeture de la place est **décalée au jour de bourse suivant**.
- **Fixing le jour même** : si la première date de fixing est aujourd'hui, son niveau est le spot actuel (connu), et seuls les fixings suivants sont simulés.
- La date de strike devient la première date de fixing. Le calendrier d'observations suit la règle de la 9d : ancrage = max(dernière date de fixing, aujourd'hui + 14 jours).
- Tests : l'exemple du 9 décembre → 9 février donne exactement 3 fixings ; un fixing qui tombe le 25 décembre à Paris est décalé au 28 ; aucune date au-delà de 12 mois ; mode quotidien = tous les jours de bourse de la période ; prix identique à l'ancien mode quand les fixings sont les mêmes.

### 10c. Note à capital garanti : coupons garantis et coupons conditionnels ✅ fait

Ajouter des coupons à la note, sur un échéancier de fréquence choisie (annuel, semestriel, trimestriel) :

- **Case « Ajouter des coupons garantis »** : un taux de coupon garanti et le **nombre de coupons garantis**. Ce sont les N premiers coupons de l'échéancier, versés quoi qu'il arrive.
- **Case « Ajouter un coupon conditionnel (type Phoenix) »** : un taux, une **barrière** (ex. 80 %) et l'option effet mémoire. Ce coupon est versé aux dates restantes si le sous-jacent est au-dessus de la barrière à la date d'observation.
- Les deux cases peuvent être cochées en même temps : les N premiers coupons sont garantis, les suivants conditionnels.
- Comme les autres cases qui font apparaître des champs, elles doivent être **hors du formulaire**.

**Pricing** :
- Coupons garantis : flux certains, actualisés au taux de financement de l'émetteur (r + spread), comme le zéro-coupon.
- Coupons conditionnels **sans mémoire** : chaque coupon est un call digital, avec une formule fermée : coupon × e^(−r tᵢ) × N(d2) avec d2 = [ln(1 / barrière) + (r − q − σ²/2) tᵢ] / (σ √tᵢ). Garder la convention de la note : la jambe optionnelle est actualisée à r.
- Coupons conditionnels **avec mémoire** : le coupon dépend du chemin, donc Monte Carlo aux dates d'observation.
- **Ce qu'on résout** : les coupons consomment du budget, donc la participation au pair baisse. Laisser le choix du paramètre à résoudre : la **participation** (coupons fixés) ou le **taux du coupon conditionnel** (participation fixée).

**Tests** :
- sans coupon → exactement la note actuelle ;
- coupons garantis seuls → prix augmenté de la valeur actualisée exacte des coupons ;
- coupon conditionnel sans mémoire → formule fermée = Monte Carlo (à 3 erreurs standard près) ;
- avec mémoire ≥ sans mémoire ;
- plus de coupons garantis → participation au pair plus basse ;
- barrière conditionnelle plus haute → coupon au pair plus élevé ;
- au pair, le prix vaut bien 100 × (1 − marge).

---

## Étape 11 : page d'accueil complète et interface compacte

### 11a. Tout est visible dès l'arrivée, champs vides sans sous-jacent ✅ fait

- En arrivant sur le pricer, on voit **toute la page** : bandeau sous-jacent et données de marché, choix du produit, paramètres, bouton Price.
- **Tant qu'aucun sous-jacent n'est choisi**, les champs de marché (spot, vol, dividende, taux…) sont **vides** (`value=None`), sans valeurs de secours inventées. Le bouton Price indique qu'il faut choisir un sous-jacent, ou remplir les champs à la main.
- Les paramètres du produit (barrières, maturité, coupon…) gardent leurs valeurs par défaut.
- Tests : l'app démarre sans sous-jacent, sans erreur, avec des champs de marché vides et aucun calcul lancé ; après le choix d'un sous-jacent, les champs se remplissent.

### 11b. Interface plus compacte ✅ fait

- **Objectif : tout ce qui précède le bouton Price tient sur un seul écran**, celui d'un MacBook Air 13 pouces (fenêtre de navigateur d'environ 1440 × 800 pixels).
- Réduire la taille des polices, des marges et des espacements (petit bloc CSS injecté avec `st.markdown(..., unsafe_allow_html=True)`), utiliser des libellés courts et mettre les explications en infobulle.
- **Réduire surtout la partie résultat** : remplacer les grosses métriques (`st.metric`) par un petit tableau ou une grille compacte.
- **Réduire le graphique du payoff** (environ deux fois plus petit), placé à côté du résultat plutôt qu'en dessous.
- **Le calendrier en bas garde sa taille actuelle.**
- Vérification : faire une capture d'écran à 1440 × 800 et vérifier que le bouton Price est visible sans faire défiler la page.

---

## Étape 12 : lien public (Streamlit Community Cloud) ✅ dépôt prêt, déploiement à faire par Côme

Objectif : une adresse du type `https://structured-products-pricer.streamlit.app` accessible à tous.

- **Préparer le repo** : `requirements.txt` déjà figé, version de Python choisie dans les réglages de déploiement (3.13, comme en local), fichier `.streamlit/config.toml` si besoin (thème, etc.).
- **Le déploiement se fait par Côme** sur share.streamlit.io, connecté avec son compte GitHub : choisir le repo, la branche `main` et le fichier `app.py`. Claude Code prépare tout et guide pas à pas, mais ne se connecte pas à sa place.
- Ensuite, **chaque `git push` met l'app en ligne à jour automatiquement**.
- **Points à vérifier une fois en ligne** :
  - **Yahoo Finance bloque parfois les serveurs partagés** (erreurs « Too Many Requests »). L'app doit alors afficher un message clair et laisser saisir les données à la main. Le cache d'une heure limite les appels.
  - Les API de la BCE et du Trésor américain doivent répondre depuis le serveur.
  - La mémoire est limitée (environ 1 Go) : vérifier un autocall à barrière quotidienne et, plus tard, un worst-of de 3 actions.
  - L'app se met en veille après quelques jours sans visite : le premier visiteur doit cliquer pour la réveiller.
- Ajouter le lien en haut du README.

---

## Étape 13 : paniers, worst-of et best-of (3 actions maximum) ✅ fait

### Les trois façons de combiner les performances

Pour chaque sous-jacent i, la performance est Pᵢ = Sᵢ / Sᵢ₀. La performance du panier vaut :
- **worst-of** : la plus mauvaise, min(Pᵢ). C'est le format le plus vendu, avec des coupons plus élevés ;
- **best-of** : la meilleure, max(Pᵢ) ;
- **panier pondéré** : Σ wᵢ Pᵢ, avec des poids qui somment à 1 (équipondéré par défaut).

Avec un seul sous-jacent, on retrouve exactement le produit actuel.

### Modèle

- Chaque action suit son propre GBM (spot, vol, dividende), avec des **chocs corrélés** : on tire des normales indépendantes Z et on les multiplie par la **décomposition de Cholesky** de la matrice de corrélation (Z_corr = Z Lᵀ).
- **Corrélation** : estimée sur un an de rendements log quotidiens, sur les **dates communes** aux places de cotation. Elle reste modifiable à la main ; refuser une matrice qui n'est pas définie positive, avec un message clair.
- **Devises (v1)** : tous les sous-jacents doivent être dans la devise du produit, sinon un message explique que ce n'est pas encore géré. Les paniers multi-devises et quanto viendront plus tard.
- Monte Carlo pour tous les produits sur panier, y compris la note à capital garanti (la formule fermée ne sert que pour une action seule).

### Application aux produits

- Autocall (Phoenix et Athena), reverse convertible et note à capital garanti : toutes les règles (rappel, coupon, protection, airbag, mémoire…) s'appliquent à la **performance du panier**.
- **Remboursement sous la protection** : 100 × performance du panier (pour un worst-of : la performance de la plus mauvaise action).
- **Barrière quotidienne** : on regarde chaque jour la performance du panier (pour un worst-of : chaque jour, la plus mauvaise des actions).
- **Best strike** : chaque action a son propre niveau de référence, égal à son plus bas sur les fixings.
- **Calendrier** : une date n'est retenue que si **toutes** les places concernées sont ouvertes ; sinon, on passe au jour suivant où elles le sont toutes.

### Interface

- Jusqu'à **3 barres de recherche** pour les sous-jacents, et le choix du type : worst-of, best-of ou panier pondéré (avec les poids).
- Un petit tableau avec les données de marché de chaque action, et la **matrice de corrélation** modifiable.
- Dans le résultat : delta et vega **par action**, et la **sensibilité à la corrélation** (variation du prix si toutes les corrélations augmentent de 10 points).

### Tests

- **Un seul sous-jacent** → exactement le produit actuel, sur les mêmes tirages.
- **Deux actions identiques avec une corrélation de 1** → worst-of = best-of = panier = action seule.
- **Coupon au pair** : worst-of > action seule > best-of.
- **Corrélation** : le coupon au pair d'un worst-of **baisse quand la corrélation monte**. L'investisseur d'un worst-of est « long corrélation » : quand les actions bougent ensemble, il y a moins de chances qu'une seule s'effondre.
- **Simulation** : la corrélation empirique des rendements simulés est proche de la matrice donnée ; chaque action respecte E[Sᵢ(T)] = Sᵢ₀ e^((r − qᵢ)T).
- **Cholesky** : une matrice non définie positive est refusée.
- **Calendrier** : un jour férié à Paris mais pas à New York est sauté pour un panier mixte.
- Mémoire et temps : un worst-of de 3 actions, à barrière quotidienne sur 5 ans, reste sous quelques secondes avec 50 000 trajectoires (simulation par paquets).

---

## Étape 14 : volatilité implicite ✅ fait

### Ce qu'on peut obtenir gratuitement

- **Actions et indices américains** : `yfinance` donne les chaînes d'options cotées (`Ticker.options` pour les échéances, `Ticker.option_chain(date)` pour les calls et puts : strike, bid, ask, dernier prix, volume, open interest).
- **Actions européennes** : Yahoo ne fournit a priori pas les options cotées sur Euronext. **Le vérifier** sur quelques tickers (`AC.PA`, `MC.PA`, `TTE.PA`). Si c'est confirmé, garder la vol historique pour ces actions avec un message clair, comme aujourd'hui.
- Ne **pas** utiliser la colonne `impliedVolatility` de Yahoo : elle est souvent calculée sur un dernier prix ancien. On recalcule soi-même.

### 14a. Calcul de la vol implicite ✅ fait

- **Prix retenu** : le milieu (bid + ask) / 2. Exclure les options sans bid, avec ask ≤ bid, avec un écart bid-ask trop large (par exemple > 30 % du milieu), sans volume ni open interest, à moins de 7 jours de l'échéance, et dont le strike est en dehors de 50 % à 150 % du spot.
- **Options hors de la monnaie uniquement** : puts pour les strikes sous le forward, calls au-dessus. Les options sur actions américaines sont **américaines** (exerçables à tout moment). Pour les options hors de la monnaie, la prime d'exercice anticipé est faible, donc Black-Scholes reste une bonne approximation. Le dire dans le README.
- **Inversion de Black-Scholes** : trouver σ tel que `bs_price(S, K, T, r, q, σ) = prix du marché`, avec `scipy.optimize.brentq` sur [0,1 %, 300 %]. Si le prix sort des bornes de non-arbitrage (sous la valeur intrinsèque actualisée ou au-dessus du maximum possible), renvoyer « pas de vol » plutôt qu'une valeur fausse.
- Taux : la courbe USD déjà en place, à la maturité de l'option. Dividende : le taux continu déjà calculé. Temps : jours calendaires jusqu'à l'échéance / 365.
- Une fonction pure (sans Internet) `implied_vol(prix, S, K, T, r, q, type)`, et une fonction `build_smile(chain, S, r, q, date)` qui filtre et renvoie un tableau (échéance, strike, moneyness K/S, vol implicite).
- Télécharger au plus 8 échéances (de 1 mois à 2 ans), avec un cache d'une heure.

### 14b. Nappe de vol et choix de la vol pour le pricing ✅ fait

- **Interpolation** : en **variance totale** w = σ² T entre les échéances (ce qui évite les incohérences de calendrier), et linéaire en log-moneyness ln(K/F) pour une échéance donnée. Au-delà des échéances cotées (un autocall 5 ans dépasse souvent les options listées), **extrapolation plate** de la vol, signalée dans l'app.
- **Trois sources de vol au choix dans l'app** :
  1. **Historique** (actuelle, et seule possible sans options cotées) ;
  2. **Implicite à la monnaie** : vol de la nappe à K = forward, à la maturité du produit ;
  3. **Implicite au niveau de la barrière** : vol de la nappe à K = barrière de protection × spot (ex. 60 %), à la maturité du produit.
- Expliquer dans l'app et le README **pourquoi l'option 3 existe** : l'investisseur vend un put loin sous le spot, et le marché cote ces puts avec une vol plus élevée (le skew). Avec une vol unique à la monnaie, ce put est trop bon marché : le produit paraît valoir plus pour l'investisseur, et le coupon au pair est **sous-estimé**.
- À l'inverse, la vol à la barrière appliquée partout gonfle aussi la partie à la monnaie (rappel, coupons) : le coupon au pair est alors plutôt **surestimé**. Afficher les deux résultats comme une **fourchette approximative**, en le disant clairement.
- La vraie solution est un modèle qui reproduit tout le smile (vol locale ou Heston), qui pourra faire l'objet d'une étape suivante.

### 14c. Affichage ✅ fait

- Dans le bandeau des données de marché : la source de vol choisie et sa valeur, avec la date de la chaîne d'options.
- Un **petit graphique du smile** (vol implicite en fonction de K/S, une courbe par échéance, 3 ou 4 échéances) et la **structure par terme** de la vol à la monnaie, dans un encadré repliable pour garder la page compacte.
- Dans le résultat : le coupon (ou la participation) au pair, et pour comparaison le même calcul avec la vol historique.

### Tests (sans Internet)

- **Aller-retour** : pour plusieurs strikes, maturités et vols, calculer un prix avec `bs_price`, puis retrouver la vol avec `implied_vol` (à 1e-6 près), pour les calls et les puts.
- Prix hors des bornes de non-arbitrage → pas de vol, sans erreur.
- **Filtrage** sur une fausse chaîne d'options : options sans bid, écart trop large et strikes trop éloignés exclus ; puts sous le forward et calls au-dessus.
- **Interpolation** : on retrouve les points cotés exactement ; la variance totale est interpolée linéairement entre deux échéances ; l'extrapolation au-delà de la dernière échéance est plate.
- **Effet attendu sur un smile fictif avec skew** (vol plus haute pour les strikes bas) : le coupon au pair d'un autocall avec la vol à la barrière est **plus élevé** qu'avec la vol à la monnaie.
- App : une action européenne sans options affiche le message de repli sur la vol historique ; une action américaine (fausse chaîne) affiche les trois choix.
