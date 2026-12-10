"""Réglages communs aux tests."""

import pytest


@pytest.fixture(autouse=True)
def pas_d_options_par_defaut(monkeypatch):
    """
    Pas d'Internet dans les tests : par défaut, aucune option cotée (comme une action européenne).
    Les tests de la vol implicite remplacent cette fonction par une fausse chaîne d'options.
    """
    from pricer import market_data

    def sans_options(ticker, *args, **kwargs):
        raise ValueError(f"pas d'options cotées sur Yahoo Finance pour {ticker}")

    monkeypatch.setattr(market_data, "fetch_option_chain", sans_options)
