"""Pricer de produits structurés."""

from pricer.black_scholes import bs_price, bs_greeks
from pricer.market import Market
from pricer.monte_carlo import simulate_gbm, mc_european_price
from pricer.barriers import down_and_in_put, european_down_and_in_put
from pricer.products import CapitalProtectedNote, BarrierReverseConvertible, PhoenixAutocall

__all__ = [
    "bs_price", "bs_greeks", "simulate_gbm", "mc_european_price",
    "down_and_in_put", "european_down_and_in_put",
    "Market", "CapitalProtectedNote", "BarrierReverseConvertible", "PhoenixAutocall",
]
