---
name: configgle
description: Composable dataclass Config(Fig) -> finalize() -> .make() experiment configuration library (rekursiv-ai/configgle, installed alongside priml).
---

# `configgle` Usage Guide

`configgle` replaces YAML/ad-hoc dicts with pure Python dataclass configs (`Fig`, `Makes`, `finalize()`, `make()`, `traverse()`, `pprint()`, `serialize()`).

## Core Pattern
```python
from typing import Self, override
from configgle import Fig, Makes, traverse

class Model:
    class Config(Fig["Model"]):
        lr: float = 1e-3
        width: int = 128
        double_width: int = 0

        @override
        def finalize(self) -> Self:
            self = super().finalize()   # cascade finalize() to nested configs first
            self.double_width = 2 * self.width
            return self

    def __init__(self, config: Config):
        self.config = config

m = Model.Config(lr=3e-4).make()   # copy_tree() -> finalize() -> Model(cfg)
```

## Subclassing & Tree Sweeps
- **Subclass Configs:** Put `Makes["Sub"]` (or `Makes2["Grand"]`) first in bases: `class Config(Makes["Sub"], Base.Config): ...`
- **Mutate Copy / Override:** `cfg2 = cfg.copy_tree().update(lr=1e-4)` (`update()` assigns fields without re-running `finalize()`).
- **Walk & Rewrite Nested Configs:**
  ```python
  for match in traverse(root_cfg, Linear.Config):
      match.replace(CustomLinear.Config(**vars(match.config)))
  ```
- **Diff Against Defaults:** `cfg.pprint()` or `cfg.pformat()`.
- **Callable Wrappers:** `InlineConfig(fn, **kw)` (`make()` calls `fn(**kw)`), `PartialConfig(fn, **kw)` (`make()` returns `partial(fn, **kw)`).
- Full manual: `uv run --no-sync python -c "import configgle; print(configgle.__doc__)"`.
