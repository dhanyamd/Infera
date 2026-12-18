---
name: configgle
description: Typed Python dataclass configuration trees (Fig, Makes, finalize, make, traverse, PartialConfig) used across priml and experiments.
---

# `configgle` Reference Guide

`configgle` replaces untyped YAML or dictionary configs with composable Python dataclass trees (`Fig`, `Makes`, `finalize()`, `make()`, `traverse()`, `pprint()`, `serialize()`).

## Core Pattern

```python
from typing import Self, override
from configgle import Fig


class Model:
    class Config(Fig["Model"]):
        lr: float = 1e-3
        width: int = 128
        double_width: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()  # finalize nested configs first
            self.double_width = 2 * self.width
            return self

    def __init__(self, config: Config) -> None:
        self.config = config


model = Model.Config(lr=3e-4).make()  # copy_tree() -> finalize() -> Model(cfg)
```

## Subclassing, Tree Rewrites & Callable Wrappers

- **Subclassing configs:** Place `Makes["Sub"]` (or `Makes2["GrandSub"]`) first in base classes:
  ```python
  class Config(Makes["Sub"], Base.Config):
      ...
  ```
- **Cloning with overrides:** `cfg2 = cfg.copy_tree().update(lr=1e-4)` (`update()` mutates fields without re-running `finalize()`).
- **Structural tree rewrites (`traverse`):**
  ```python
  from configgle import traverse

  for match in traverse(root_cfg, Linear.Config):
      match.replace(CustomLinear.Config(**vars(match.config)))
  ```
- **Inspecting non-default overrides:** `cfg.pprint()` or `cfg.pformat()`.
- **Callable wrappers:**
  - `InlineConfig(fn, **kw)` — `.make()` evaluates and returns `fn(**kw)`.
  - `PartialConfig(fn, **kw)` — `.make()` returns `functools.partial(fn, **kw)`.
