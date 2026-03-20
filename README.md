# Band-basis decomposition of superfluid weight in MATBG

**Paper:** "Band-basis decomposition of superfluid weight in magic-angle twisted bilayer graphene: Quantifying geometric and conventional contributions"

**Author:** Jian Zhou

**Submitted to:** Physical Review B (2026)

## Overview

This repository contains the numerical code, data, and manuscript for a systematic decomposition of the superfluid weight $D_s$ in magic-angle twisted bilayer graphene (MATBG) into conventional (band-velocity) and geometric (interband-coherence) contributions.

### Key results

- Quantum geometry accounts for **22–26%** of $D_s$ in the flat-band subspace at charge neutrality
- Including remote bands raises the geometric fraction to **~55–58%**
- The conventional contribution $D_s^{\rm conv}$ converges to within **~2%** independent of band truncation
- Cross terms vanish to machine precision for symmetric gap functions
- The geometric fraction peaks near **ν ≈ ±2**, where superconductivity is experimentally strongest

## Repository structure

```
├── code/                          # Python scripts
│   ├── phase1_bm_model_v3.py      # Bistritzer-MacDonald continuum model
│   ├── phase2_bdg_pairing.py      # BdG superconducting state (3 pairing symmetries)
│   ├── phase3_decomposition.py    # Full multi-band Ds decomposition
│   └── phase3c_flatband_projected.py  # Flat-band projected decomposition (UV-safe)
├── data/                          # Numerical results (JSON)
│   ├── phase1_bm_validated.json
│   ├── phase3_decomposition.json
│   └── phase3c_projected.json
├── paper/                         # Manuscript
│   ├── MATBG_superfluid_weight_PRB.tex
│   └── MATBG_superfluid_weight_PRB.pdf
└── README.md
```

## Requirements

- Python 3.8+
- NumPy, SciPy, Matplotlib

## License

MIT
