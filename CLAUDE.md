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
- `pricer/monte_carlo.py` : simulation GBM, pricing européen Monte Carlo.
- `pricer/market.py` : dataclass `Market` (spot, rate, div_yield, vol, funding_spread).
- `pricer/barriers.py` : puts down-and-in (continu avec correction BGK, et européen).
- `pricer/products/` : `CapitalProtectedNote`, `BarrierReverseConvertible`, `PhoenixAutocall`.
- `demo*.py` : une démo par produit, qui génère les graphiques de `images/`.
- `app.py` : application Streamlit, un onglet par produit (`streamlit run app.py`), testée dans `tests/test_app.py`.

## Conventions financières
- Taux en continu, vol annuelle, maturités en années.
- Les flux payés par l'émetteur sont actualisés à r + funding_spread ; la dynamique du sous-jacent reste à r - q.
- Les probabilités affichées sont risque-neutres.
- Greeks : vega par point de vol, theta par jour, delta de l'autocall pour +1 % de spot.

## Prochaines étapes
1. ~~Repo Git + publication sur GitHub.~~ Fait : github.com/comedidier/structured-products-pricer
2. ~~App Streamlit (`app.py`).~~ Fait. Greeks de la reverse convertible à ajouter.
3. Extensions : step-down et période de non-rappel sur l'autocall, worst-of sur panier, smile de vol, README en anglais.
