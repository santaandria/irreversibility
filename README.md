# Time-Irreversibility in Atmospheric Turbulence & Precipitation

Code supporting the manuscript:

> **"Precipitation Generation, Energy Cascades and Time Reversibility"**  
> Andria, S., Marani, M., Katul, G., & Zorzetto, E.

---

## Installation

```bash
conda env create -f environment.yml
conda activate time-irrev
pip install -e .
```

## Running the analysis pipeline

```bash
# 1. Identify valid near-neutral (slightly unstable) runs from the CPER NEON dataset
python scripts/01_CPER_select_runs.py

# 2. Turbulence irreversibility
python scripts/02_CPER_analysis.py

# 3. Precipitation irreversibility (ARPAV, Veneto)
python scripts/03_precipitation_analysis.py 
```

## License

MIT – see `LICENSE`.

## Citation

If you use this code, please cite the manuscript above (DOI to be added on acceptance).
