# OOWL for ENTSO-E and the TSOs

This notebook shows how OOWL builds realistic offshore wind farms from what ENTSO-E and the TSOs know: existing farms, a lease area cut into farms, and a zone with a capacity and rules.
Each case has a cell of parameters to change, a table of what you give and what OOWL works out, and a map.

Run: open `entso_oowl_demo.ipynb` in Jupyter (the first cell installs the packages), or `jupyter nbconvert --to notebook --execute --inplace entso_oowl_demo.ipynb`. Public data is downloaded once into `data/`.

Data sources:
- French offshore wind farms and zones: Cerema for the French ministry of energy, Géolittoral (Licence Ouverte 2.0)
- Land: Natural Earth 1:10m (public domain)
- Depth: EMODnet Bathymetry mean depth (CC BY 4.0)
