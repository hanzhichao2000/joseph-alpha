from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any, Self, SupportsIndex, cast


class _Decisions:
    def __get__(self, instance: Any, owner: Any = None) -> _DecisionList:
        return cast(_DecisionList, instance._decisions)

    def __set__(self, instance: Any, records: list[dict[str, Any]]) -> None:
        if records is not getattr(instance, "_decisions", None):
            instance._decisions = _DecisionList(records)


class _DecisionList(list[dict[str, Any]]):
    def __init__(self, records: Iterable[dict[str, Any]] = ()) -> None:
        super().__init__(records)
        self.counts: dict[date, int] = {}
        self._rebuild()

    def _rebuild(self) -> None:
        self.counts = {}
        for record in self:
            day = record["trading_date"]
            self.counts[day] = self.counts.get(day, 0) + 1
        self.counted_length = len(self)

    def sync(self) -> None:
        if self.counted_length != len(self):
            self._rebuild()

    def index_for(self, day: date) -> int:
        self.sync()
        return self.counts.get(day, 0)

    def append(self, record: dict[str, Any]) -> None:
        self.sync()
        super().append(record)
        day = record["trading_date"]
        self.counts[day] = self.counts.get(day, 0) + 1
        self.counted_length += 1

    def extend(self, records: Iterable[dict[str, Any]]) -> None:
        for record in list(records):
            self.append(record)

    def insert(self, index: SupportsIndex, record: dict[str, Any]) -> None:
        self.sync()
        super().insert(index, record)
        self._rebuild()

    def remove(self, record: dict[str, Any]) -> None:
        super().remove(record)
        self._rebuild()

    def pop(self, index: SupportsIndex = -1) -> dict[str, Any]:
        record = super().pop(index)
        self._rebuild()
        return record

    def clear(self) -> None:
        super().clear()
        self._rebuild()

    def __setitem__(self, index: Any, value: Any) -> None:
        super().__setitem__(index, value)
        self._rebuild()

    def __delitem__(self, index: Any) -> None:
        super().__delitem__(index)
        self._rebuild()

    def __iadd__(self, records: Iterable[dict[str, Any]]) -> Self:  # type: ignore[override,misc]
        self.extend(records)
        return self

    def __imul__(self, count: SupportsIndex) -> Self:
        super().__imul__(count)
        self._rebuild()
        return self
