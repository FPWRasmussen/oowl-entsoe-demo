# OOWL for ENTSO-E and the TSOs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FPWRasmussen/oowl-entsoe-demo/blob/main/entso_oowl_demo.ipynb)

This notebook shows how OOWL builds realistic offshore wind farms from what ENTSO-E and the TSOs know: existing farms, a lease area cut into farms, and a zone with a capacity and rules.
Each case has a cell of parameters to change, a table of what you give and what OOWL works out, and a map.

Run: open `entso_oowl_demo.ipynb` in Colab (badge above) or Jupyter. The first cell installs the packages and, in Colab, fetches `entso_demo.py`. Or run `jupyter nbconvert --to notebook --execute --inplace entso_oowl_demo.ipynb`. Public data is downloaded once into `data/`.

Data sources:
- French offshore wind farms and zones: Cerema for the French ministry of energy, Géolittoral (Licence Ouverte 2.0)
- Land: Natural Earth 1:10m (public domain)
- Depth: EMODnet Bathymetry mean depth (CC BY 4.0)

Code: MIT licence (see `LICENSE`). The data keep their own licences above.
