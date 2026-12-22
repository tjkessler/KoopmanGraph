"""Draw every documentation figure. Run: ``python docs/figures/make.py``."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cards
import concept
import hero
import physics
import traffic
import trust

import training


def main() -> None:
    """Write the figures and record the numbers that their captions quote."""
    warnings.filterwarnings("ignore")
    concept.make()
    traffic.make()
    numbers = {"hero": hero.make(), "physics": physics.make(), "trust": trust.make()}
    training.spectra()
    training.transfer()
    cards.make()
    record = Path(__file__).with_name("numbers.json")
    record.write_text(json.dumps(numbers, indent=2) + "\n")
    print(record.read_text())


if __name__ == "__main__":
    main()
