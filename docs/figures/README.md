# Documentation figures

`python docs/figures/make.py` redraws the figures of the README and the documentation
and records the numbers that their captions quote in `numbers.json` (about three
minutes on a laptop). `python docs/figures/gallery.py` rebuilds the tutorial gallery
from the executed notebooks and `gallery.json`.

| Script | Figure | What it shows |
|---|---|---|
| `hero.py` | `hero.gif`, `hero.png` | A disturbance on an unseen 300-node grid and its forecast |
| `physics.py` | `physics.png` | Learned against exact frequencies and growth rates, and mode shapes |
| `training.py` | `spectrum-identification.png`, `transfer.png` | Effect of the training objective; error on unseen networks |
| `trust.py` | `trust.png` | Residuals that separate real modes from noise |
| `traffic.py` | `traffic.png` | The recorded PEMS07 benchmark |
| `concept.py` | `concept.png` | The workflow |
| `cards.py` | `card-*.png` | Crops for the documentation landing page |

`grid_waves.py` holds the simulated grid and `style.py` the shared look.

Older images directly in `docs/source/_static/` are linked from the pages of published
releases. Keep them.
