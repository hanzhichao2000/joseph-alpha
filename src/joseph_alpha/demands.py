"""Alpha-owned demand records independent of any host coverage cell type."""

from datetime import date
from typing import NamedTuple


class Demand(NamedTuple):
    clock: str
    day: date
    product: str
