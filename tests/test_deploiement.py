"""
Étape 12 : le dépôt est prêt pour Streamlit Community Cloud.

Le déploiement lui-même se fait sur share.streamlit.io (voir docs/deploiement.md) ; ces tests
vérifient ce qui en dépend dans le dépôt : dépendances, configuration, secrets, mémoire, messages
d'erreur de Yahoo Finance.
"""
import ast
import sys
import tomllib
import tracemalloc
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from yfinance.exceptions import YFRateLimitError

from pricer import market_data
from pricer.market import Market
from pricer.products.autocall import Autocall

RACINE = Path(__file__).resolve().parent.parent
APP = str(RACINE / "app.py")

# Nom du module importé -> nom du paquet dans requirements.txt (quand ils diffèrent)
PAQUETS = {"yfinance": "yfinance", "exchange_calendars": "exchange_calendars"}


def exigences():
    """{paquet: version} de requirements.txt."""
    lignes = [l.split("#")[0].strip() for l in (RACINE / "requirements.txt").read_text().splitlines()]
    return dict(l.split("==") for l in lignes if l)


def modules_importes():
    """Modules de premier niveau importés par l'app et le package pricer (hors bibliothèque standard)."""
    fichiers = [RACINE / "app.py"] + list((RACINE / "pricer").rglob("*.py"))
    modules = set()
    for fichier in fichiers:
        for noeud in ast.walk(ast.parse(fichier.read_text())):
            if isinstance(noeud, ast.Import):
                modules |= {a.name.split(".")[0] for a in noeud.names}
            elif isinstance(noeud, ast.ImportFrom) and noeud.level == 0:
                modules.add(noeud.module.split(".")[0])
    return {m for m in modules if m not in sys.stdlib_module_names and m != "pricer"}


def test_toutes_les_dependances_sont_dans_requirements():
    """Streamlit Cloud n'installe que requirements.txt : un import oublié ferait planter l'app en ligne."""
    paquets = {p.lower() for p in exigences()}
    manquants = {m for m in modules_importes() if PAQUETS.get(m, m).lower() not in paquets}
    assert not manquants
    assert "openpyxl" in paquets  # export Excel (utilisé par pandas, sans import direct)


def test_versions_figees():
    """Chaque dépendance a sa version exacte (==) : le serveur installe les mêmes versions qu'en local."""
    lignes = [l.split("#")[0].strip() for l in (RACINE / "requirements.txt").read_text().splitlines()]
    lignes = [l for l in lignes if l]
    assert lignes and all("==" in l for l in lignes)


def test_configuration_streamlit_valide():
    config = tomllib.loads((RACINE / ".streamlit" / "config.toml").read_text())
    assert config["client"]["toolbarMode"] == "minimal"
    assert config["browser"]["gatherUsageStats"] is False
    from streamlit import config as st_config  # chaque option doit exister dans Streamlit
    options = st_config._config_options_template
    for section, valeurs in config.items():
        for cle in valeurs:
            assert f"{section}.{cle}" in options


def test_secrets_jamais_sur_github():
    """Contrainte de la feuille de route : une éventuelle clé d'API ne doit jamais être commitée."""
    ignores = (RACINE / ".gitignore").read_text().splitlines()
    assert ".streamlit/secrets.toml" in ignores and ".env" in ignores
    assert not (RACINE / ".streamlit" / "secrets.toml").exists()


def test_memoire_d_un_autocall_a_barriere_quotidienne():
    """
    Streamlit Cloud donne environ 1 Go de mémoire. Le pire cas actuel (10 ans, barrière quotidienne,
    50 000 trajectoires comme dans l'app) est simulé par paquets : il reste loin de la limite.
    """
    marche = Market(spot=50, rate=0.03, div_yield=0.02, vol=0.3, funding_spread=0.005)
    ac = Autocall(maturity=10, observation_frequency=4, protection_barrier_type="daily")
    tracemalloc.start()
    ac.fair_coupon(marche, n_paths=50_000)
    _, pic = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert pic < 300e6  # octets


# --- Yahoo Finance limite les requêtes (« Too Many Requests ») --------------------------------

def test_limite_de_requetes_reconnue():
    assert market_data.est_limite_de_requetes(YFRateLimitError())
    assert market_data.est_limite_de_requetes(Exception("HTTP Error 429: Too Many Requests"))
    assert not market_data.est_limite_de_requetes(OSError("pas de réseau"))


def test_message_clair_si_limite_de_requetes():
    message = market_data.message_erreur_yahoo(YFRateLimitError())
    assert "limite le nombre de requêtes" in message and "à la main" in message
    assert "Réessayez dans quelques minutes" in message
    autre = market_data.message_erreur_yahoo(OSError("pas de réseau"))
    assert "pas de réseau" in autre and "à la main" in autre


@pytest.fixture
def yahoo_limite(monkeypatch):
    """Yahoo refuse tout (recherche et cours) ; la BCE répond."""
    def limite(*args, **kwargs):
        raise YFRateLimitError()
    monkeypatch.setattr(market_data, "search_underlyings", limite)
    monkeypatch.setattr(market_data, "fetch_equity_data", limite)
    monkeypatch.setattr(market_data, "fetch_ecb_curve",
                        lambda timeout=10: ({1: 0.025, 5: 0.03}, "2026-12-07"))
    st.cache_data.clear()


def test_app_si_yahoo_limite_la_recherche(yahoo_limite):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input(key="requete").input("accor").run()
    assert not at.exception
    assert any("Too Many Requests" in e.value and "à la main" in e.value for e in at.error)
    # On peut quand même pricer avec des données saisies à la main
    spot, vol, div = (next(n for n in at.number_input if n.key.startswith(f"mkt_{c}_")) for c in ("spot", "vol", "div"))
    spot.set_value(50.0)
    vol.set_value(25.0)
    div.set_value(2.0).run()
    at.button[0].click().run()
    assert any('class="grille-resultat"' in m.value for m in at.markdown)


def test_app_si_yahoo_limite_les_cours(yahoo_limite, monkeypatch):
    monkeypatch.setattr(market_data, "search_underlyings",
                        lambda requete: [{"ticker": "AC.PA", "nom": "Accor", "place": "Paris", "devise": "EUR",
                                          "devise_cotation": "EUR"}])
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input(key="requete").input("accor").run()
    assert not at.exception
    assert any("Données Yahoo Finance de AC.PA" in e.value and "Too Many Requests" in e.value for e in at.error)
    assert next(n for n in at.number_input if n.key.startswith("mkt_spot_")).value is None
