# joseph-alpha

Licensed under the Apache License, Version 2.0.

To enable the local pre-push check, run `git config core.hooksPath .githooks`.
Run the public boundary checks with `python3 tools/check_public.py`.

## Numeric views and PyTorch

`to_numpy` returns zero-copy NumPy views for numeric columns of an Arrow table.
Each numeric column must have exactly one chunk and no nulls; NaN is preserved.
Non-numeric columns, including `end`, are omitted. The views are read-only and
retain the Arrow buffer; keep row coordinates separately when needed.

For example, given a backend result `table`, a PyTorch consumer can create a
`Dataset` and `DataLoader` without adding PyTorch as an alpha dependency:

```python
from joseph_alpha.table import to_numpy
from torch.utils.data import DataLoader, Dataset

views = to_numpy(table)

class FactorRows(Dataset):
    def __len__(self):
        return len(views["factor"])

    def __getitem__(self, index):
        return views["factor"][index]

loader = DataLoader(FactorRows(), batch_size=64, shuffle=False)
```

The view itself is zero-copy; batching or tensor conversion by PyTorch may copy.

## Spot targets

`build_spot_targets(as_of, weights, allocation, identities)` assembles ordered,
immutable `SpotTarget` values from strategy weights. Mini supplies an allocation
callable `(product, weight) -> allocated_weight` and a mapping from product to
admitted spot identity. Weights and allocated weights must be finite; missing or
empty identities are rejected. Zero weights are retained. These targets contain
no quantity: Mini owns subsequent order and funding decisions, while asset rules
and fees remain outside Alpha. This path does not resolve futures contracts or
read prices. The existing `WeightStrategy.build_targets` futures path is unchanged.
