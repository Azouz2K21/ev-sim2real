"""Vehicle profiles: every parameter has a value, bounds, a prior and a stated source."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Parameter:
    name: str
    value: float
    low: float
    high: float
    prior_std: float = 0.0
    unit: str = ""
    tunable: bool = False
    source: str = ""

    def __post_init__(self):
        if not self.low <= self.value <= self.high:
            raise ValueError(f"parameter {self.name}: {self.value} is outside [{self.low}, {self.high}]")
        if self.tunable and not self.prior_std > 0:
            raise ValueError(f"parameter {self.name}: a tunable parameter needs prior_std > 0")


@dataclass
class Vehicle:
    name: str
    identity: dict
    parameters: dict  # name -> Parameter
    constants: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        parameters = {}
        for name, spec in raw["parameters"].items():
            value = float(spec["value"])
            parameters[name] = Parameter(
                name=name,
                value=value,
                low=float(spec.get("low", value)),
                high=float(spec.get("high", value)),
                prior_std=float(spec.get("prior_std", 0.0)),
                unit=spec.get("unit", ""),
                tunable=bool(spec.get("tunable", False)),
                source=spec.get("source", ""),
            )
        return cls(raw["name"], raw.get("identity", {}), parameters, raw.get("constants", {}))

    def values(self, overrides=None) -> dict:
        """Parameter values as a plain dict, optionally overridden (for example by a fit)."""
        out = {name: p.value for name, p in self.parameters.items()}
        out.update(self.constants)
        if overrides:
            unknown = set(overrides) - set(out)
            if unknown:
                raise KeyError(f"unknown parameters: {sorted(unknown)}")
            out.update(overrides)
        return out

    def tunable(self) -> list:
        return [p for p in self.parameters.values() if p.tunable]

    def with_values(self, updates: dict) -> "Vehicle":
        parameters = dict(self.parameters)
        for name, value in updates.items():
            p = parameters[name]
            parameters[name] = replace(p, value=float(np.clip(value, p.low, p.high)))
        return Vehicle(self.name, self.identity, parameters, dict(self.constants))
