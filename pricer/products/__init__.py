"""Les produits structurés du pricer."""

from pricer.products.capital_protected import CapitalProtectedNote
from pricer.products.reverse_convertible import BarrierReverseConvertible
from pricer.products.autocall import Autocall, PhoenixAutocall

__all__ = ["CapitalProtectedNote", "BarrierReverseConvertible", "Autocall", "PhoenixAutocall"]
