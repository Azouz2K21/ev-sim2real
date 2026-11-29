from pathlib import Path

import pytest

from evsim2real.data import synthetic
from evsim2real.simulator import PhysicsSimulator
from evsim2real.vehicle import Vehicle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def vehicle():
    return Vehicle.load(ROOT / "configs" / "leaf_2013.yaml")


@pytest.fixture(scope="session")
def simulator(vehicle):
    return PhysicsSimulator(vehicle)


@pytest.fixture(scope="session")
def trips(simulator):
    """Synthetic drives with known parameters and a 0.6 s logger delay."""
    return synthetic.make_trips(simulator, synthetic.TRUTH, count=28, seconds=600, lag_s=0.6)
