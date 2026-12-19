from quantities import UnitQuantity

class UnitRegistry:

    def _lookup_unit(self, symbol: str) -> UnitQuantity:
        ...

    def __getitem__(self, item: str) -> UnitQuantity:
        ...

unit_registry: UnitRegistry
