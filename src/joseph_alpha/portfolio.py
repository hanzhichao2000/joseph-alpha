"""Pure cross-sectional selection and target weights."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import isfinite

from .identity import FuturesIdentity, align_selection_scores


def positive_top_k(
    scores: Sequence[tuple[str, float]], k: int, *, granularity: str | None = None,
    identities: Mapping[str, FuturesIdentity] | None = None, as_of: datetime | None = None,
) -> list[str]:
    """Select positive scores, breaking ties by their input order."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    seen: set[str] = set()
    for asset, score in scores:
        if not isinstance(asset, str) or not asset.strip() or asset in seen:
            raise ValueError("assets must be unique non-empty strings")
        seen.add(asset)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(score):
            raise ValueError("scores must be finite")
    aligned = align_selection_scores(dict(scores), granularity=granularity,
                                     identities=identities, as_of=as_of)
    return [asset for asset, score in sorted(aligned.items(), key=lambda item: -item[1])
            if score > 0][:k]


def equal_weight(assets: Sequence[str]) -> dict[str, float]:
    """Return fully invested equal weights, or cash for an empty selection."""
    _validate_assets(assets)
    return {asset: 1.0 / len(assets) for asset in assets}


def inverse_volatility_weight(
    assets: Sequence[str], volatility: Mapping[str, float]
) -> dict[str, float]:
    """Weight selected assets inversely to their strictly positive volatility."""
    _validate_assets(assets)
    values = []
    for asset in assets:
        value = volatility.get(asset)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not isfinite(value) or value <= 0):
            raise ValueError(f"missing or invalid volatility for {asset}")
        values.append(value)
    if not values:
        return {}
    # Scaling by the minimum avoids overflow from taking reciprocals of tiny values.
    inverse = [min(values) / value for value in values]
    total = sum(inverse)
    return {asset: value / total for asset, value in zip(assets, inverse, strict=True)}


def _validate_assets(assets: Sequence[str]) -> None:
    if any(not isinstance(asset, str) or not asset.strip() for asset in assets):
        raise ValueError("assets must be unique non-empty strings")
    if len(set(assets)) != len(assets):
        raise ValueError("assets must be unique non-empty strings")
