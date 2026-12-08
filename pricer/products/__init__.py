"""Les produits structurés du pricer."""

from pricer.products.capital_protected import CapitalProtectedNote
from pricer.products.reverse_convertible import BarrierReverseConvertible
from pricer.products.autocall import PhoenixAutocall

__all__ = ["CapitalProtectedNote", "BarrierReverseConvertible", "PhoenixAutocall"]
