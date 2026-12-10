# Contexte du projet

Pricer de produits structurés en Python, projet personnel de Côme (étudiant en finance, vise le Sales & Trading).
Côme débute en Python : explique ce que tu fais, en français, et privilégie un code simple et lisible.

## Règles
- Code, commentaires, messages de commit et docstrings en français.
- Chaque nouvelle fonctionnalité a ses tests dans `tests/`. Lancer `pytest` avant chaque commit : tout doit passer.
- Ne pas modifier la logique de pricing sans test qui le justifie.
- Les dépendances vont dans `requirements.txt`.

## Architecture
- `pricer/black_scholes.py` : prix et greeks Black-Scholes (dividende continu).
- `pricer/monte_carlo.py` : simulation GBM (grille régulière ou quelconque), pricing européen Monte Carlo.
- `pricer/market.py` : dataclass `Market` (spot, rate, div_yield, vol, funding_spread).
- `pricer/market_data.py` : données de marché automatiques et recherche de sous-jacents. Calculs purs (vol historique, dividende, interpolation de la courbe, mise en forme de la recherche, devises GBp → GBP, choix du spot entre dernier cours différé et clôture, courbe du Trésor US, paramètres quanto) séparés des téléchargements (yfinance, API BCE) pour être testés hors ligne.
- `pricer/schedule.py` : calendrier de l'autocall en tableau (une ligne par événement, vraies dates décalées au jour de bourse suivant si la place est fermée), export CSV et Excel. Génère les fixings du best strike depuis sa date de fin (`fixings_best_strike`, 12 mois max, le premier fixing est le strike). Calcule aussi l'ancrage du calendrier, max(dernière date de strike, aujourd'hui + 14 jours), passé au modèle via `Autocall.calendar_start`.
- `pricer/calendars.py` : jours de bourse de la place de cotation (`exchange_calendars`, place trouvée par le suffixe du ticker Yahoo ; place inconnue : week-ends seulement).
- `pricer/basket.py` : paniers de 1 à 3 actions (`BasketMarket` : worst-of, best-of, pondéré), Cholesky, simulation corrélée (grille et quotidienne par paquets), greeks par action. Les produits reçoivent un `Market` (une action, code inchangé) ou un `BasketMarket` (Monte Carlo sur la performance du panier).
- `pricer/implied_vol.py` : vol implicite (inversion de Black-Scholes avec brentq, `None` hors des bornes de non-arbitrage) et smile à partir des chaînes d'options Yahoo (`build_smile` : prix milieu, options hors de la monnaie, filtres de liquidité). Chaînes téléchargées par `market_data.fetch_option_chain` (actions US seulement : Yahoo n'a pas les options européennes). `NappeDeVol` : interpolation en variance totale entre échéances, linéaire en ln(K/F), extrapolation plate ; `vol_selon_source` : vol à la monnaie ou à la barrière, à la maturité du produit. Dans l'app, `construire_marche(saisie, maturite, barriere)` applique la source de vol choisie dans le bandeau.
- `pricer/barriers.py` : puts down-and-in (continu avec correction BGK, et européen).
- `pricer/products/` : `CapitalProtectedNote` (coupons garantis et conditionnels optionnels ; coupon sans mémoire en formule fermée, avec mémoire en Monte Carlo), `BarrierReverseConvertible`, `Autocall` (Phoenix ou Athena via `coupon_type` ; `PhoenixAutocall` est un alias).
- `.streamlit/config.toml` et `docs/deploiement.md` : mise en ligne sur Streamlit Community Cloud (déployée par Côme ; chaque push sur `main` met l'app à jour). Secrets éventuels dans `.streamlit/secrets.toml`, jamais commité. `tests/test_deploiement.py` vérifie que le dépôt reste déployable.
- `demo*.py` : une démo par produit, qui génère les graphiques de `images/`.
- `app.py` : application Streamlit (`streamlit run app.py`) : une page sans barre latérale ; de haut en bas : bandeau (recherche du sous-jacent, données de marché communes aux produits, encadré « Sources des données »), formulaire du produit et bouton « Price », résultat et calendrier. Testée dans `tests/test_app.py` avec des données fictives (pas d'Internet dans les tests).

## Conventions financières
- Taux en continu, vol annuelle, maturités en années.
- Les flux payés par l'émetteur sont actualisés à r + funding_spread ; la dynamique du sous-jacent reste à r - q.
- Les probabilités affichées sont risque-neutres.
- Greeks : vega par point de vol, theta par jour, delta de l'autocall pour +1 % de spot.

## Prochaines étapes
Suivre `docs/feuille-de-route.md`, une étape à la fois (code, tests, pytest vert, app vérifiée, commit).

1. ~~Repo Git + publication sur GitHub.~~ Fait : github.com/comedidier/structured-products-pricer
2. ~~App Streamlit (`app.py`).~~ Fait. Greeks de la reverse convertible à ajouter.
3. Extensions : ~~step-down et période de non-rappel sur l'autocall~~ (fait), ~~worst-of sur panier~~ (fait), ~~smile de vol~~ (étape 14 : vol implicite à la monnaie ou à la barrière ; un modèle à vol locale ou Heston reste à faire), README en anglais.
