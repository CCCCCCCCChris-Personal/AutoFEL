
# AutoFEL

**Automated Free Energy Landscape Analysis for Molecular Dynamics Simulations**

![Platform](https://img.shields.io/badge/Platform-Web--Based-007EC6?style=flat-square)
![Access](https://img.shields.io/badge/Access-Free-2EA44F?style=flat-square)
![Usage](https://img.shields.io/badge/Usage-Non--Commercial-8957E5?style=flat-square)
![Installation](https://img.shields.io/badge/Installation-Not_Required-E67E22?style=flat-square)

**Online Access:** [https://autofel.streamlit.app/](https://autofel.streamlit.app/)

AutoFEL enables researchers to calculate and visualize publication-quality free energy landscapes directly in their web browsers, without programming experience or software installation.

---

## Introduction

AutoFEL is a free, web-based Python tool for automated
calculation and visualization of two-dimensional free
energy landscapes (FELs) from molecular dynamics
simulation data.

The platform provides a user-friendly interface that
allows researchers to upload CSV files, select reaction
coordinates, customize calculation parameters, and
generate publication-quality figures without programming
experience or software installation.

## Features

- Web-based graphical user interface
- Automatic CSV file recognition
- Interactive reaction coordinate selection
- Multiple CSV file uploads
- Automated batch processing
- Independent FEL calculation for each dataset
- Gaussian smoothing
- User-defined temperature
- Multiple free energy units:
  - kJ/mol
  - kcal/mol
  - $k_{\mathrm{B}}T$
- Customizable histogram resolution
- Adjustable Gaussian smoothing parameters
- Multiple color maps
- Customizable contour levels
- High-resolution PNG figures
- Vector-based PDF figures
- Numerical data export
- Calculation metadata export

## How to Use

1. Open the AutoFEL web application.
2. Upload one or multiple CSV files.
3. Select two numerical variables as reaction coordinates.
4. Specify the simulation temperature.
5. Select the desired free energy unit.
6. Customize histogram resolution and Gaussian smoothing.
7. Adjust visualization parameters.
8. Click "Calculate FEL".
9. Preview and download the generated results.

Each uploaded dataset is processed independently.

## Input Data

AutoFEL accepts CSV files containing at least two
nonconstant numerical columns.

Example:

| Time_ns | RMSD_A | Rg_A |
|---------|--------|------|
| 0.00    | 1.82   | 19.45 |
| 0.02    | 1.85   | 19.48 |
| 0.04    | 1.91   | 19.42 |
| 0.06    | 1.88   | 19.46 |

Users may select any suitable numerical variables,
including:

- Root mean square deviation (RMSD)
- Radius of gyration (Rg)
- Principal components (PC1 and PC2)
- Interatomic distances
- Dihedral angles
- Other collective variables

## Methodology

### Two-Dimensional Probability Distribution

AutoFEL constructs a two-dimensional histogram
from the selected reaction coordinates.

### Gaussian Smoothing

Gaussian filtering is applied to histogram counts
before probability normalization and Boltzmann
transformation.

### Free Energy Calculation

The relative free energy is calculated as:

$$
\Delta G_i = -RT \ln \left(\frac{P_i}{P_{\max}}\right)
$$

where:

- R is the molar gas constant.
- T is the absolute temperature.
- $P_i$ is the probability of the corresponding bin.
- $P_{\max}$ is the maximum probability.

The minimum relative free energy is normalized
to zero.

For energy expressed in units of $k_{\mathrm{B}}T$:

$$
\frac{\Delta G_i}{k_BT}
= -\ln \left(\frac{P_i}{P_{\max}}\right)
$$

Zero-probability bins remaining after smoothing
are treated as undefined.

The calculated landscapes represent sampled
conformational distributions and do not independently
establish thermodynamic convergence.

## Default Parameters

| Parameter | Default |
|-----------|---------|
| Temperature | 310.15 K |
| Histogram resolution | 50 × 50 |
| Gaussian sigma | 1.0 bin |
| Energy unit | kJ/mol |
| Color map | Turbo |
| Contour intervals | 40 |
| Figure resolution | 600 DPI |

## Output Files

AutoFEL generates the following files for each dataset:

- `*_FEL.png`: High-resolution FEL figure
- `*_FEL.pdf`: Vector-based FEL figure
- `*_FEL_grid.csv`: Numerical FEL data
- `*_FEL_metadata.json`: Calculation parameters and metadata

All results can be downloaded as a ZIP archive.

## Data Privacy

Uploaded CSV files are processed on the hosting server.

Users should avoid uploading confidential or sensitive
research data unless authorized to do so.

## Reference

The fundamental free energy landscape (FEL) calculation
implemented in AutoFEL is based on the pseudocode
provided in **Table S1: Pseudocode for Free Energy
Landscape Calculation** of the Supplementary Material
of the following publication:

Wei, C., Heh, C. H., & Chin, S. P. **Selective Stabilization of LRRK2 Kinase Conformations
Reveals Distinct Modes of Action for Type I and II
Inhibitors.** *Cell Biochemistry and Biophysics.*
DOI: [10.1007/s12013-025-01877-1](https://doi.org/10.1007/s12013-025-01877-1)

If you use AutoFEL in your research, please cite
the above publication as the methodological reference
where appropriate.

## Contact

For technical inquiries, bug reports, feature requests,
or research collaborations, please contact:

**Email:** chris [dot] chuancheng [at] gmail [dot] com

## Availability

AutoFEL is freely available for non-commercial
scientific research and educational purposes.
Commercial use, redistribution for profit, or
integration into commercial products or services
requires prior written permission from the author.

## Disclaimer

AutoFEL is intended for research purposes.
Users are responsible for evaluating the suitability
of the selected reaction coordinates, sampling
adequacy, calculation parameters, and scientific
interpretation of the generated landscapes.
