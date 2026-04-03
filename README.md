# Energy Demand Prediction from Weather Data

A linear algebra pipeline that learns the relationship between daily weather conditions and electricity grid demand, producing interpretable forecasts and dominant pattern analysis.

**Course:** UE24MA241B – Linear Algebra and Its Applications
**Institution:** PES University, Department of Computer Science and Engineering

---

## Problem Statement

Electricity grid operators must forecast daily energy demand to prevent blackouts and minimise generation waste. Weather is the primary driver — hot humid days spike AC usage, cold days spike heating. This project models that relationship as an overdetermined linear system:

```
A · x̂  ≈  b
```

where **A** (14×4) is the weather feature matrix, **b** (14×1) is measured energy demand (MWh), and **x̂** (4×1) are the coefficients to learn. Because 14 equations with 4 unknowns has no exact solution, a full linear algebra pipeline is applied to find the best approximate solution.

---

## Pipeline

```
REAL-WORLD DATA  (weather_data.csv)
        │
        ▼
Step 1  Matrix Representation          Matrices, Linear Systems, Linear Transformations
        │
        ▼
Step 2  Matrix Simplification          Gaussian Elimination, RREF, LU Decomposition
        │
        ▼
Step 3  Structure of the Space         Vector Spaces, Subspaces, Basis, Rank & Nullity
        │
        ▼
Step 4  Remove Redundancy              Linear Independence, Basis Selection
        │
        ▼
Step 5  Orthogonalization              Gram–Schmidt, Orthogonal Bases  (A = Q·R)
        │
        ▼
Step 6  Projection                     Project demand b onto col(A)  →  b̂ = Q·Qᵀ·b
        │
        ▼
Step 7  Least Squares Prediction       Normal Equation  x̂ = (AᵀA)⁻¹Aᵀb
        │
        ▼
Step 8  Pattern Discovery              Eigenvalues & Eigenvectors of covariance matrix
        │
        ▼
Step 9  System Simplification          Diagonalization  C = P·D·Pᵀ,  PCA Regression
        │
        ▼
FINAL OUTPUT  →  Demand coefficients · New-day forecasts · Dominant weather pattern
```

---

## Results

| Output | Value |
|---|---|
| Temp coefficient | +2.87 MWh per °C |
| Humidity coefficient | +1.11 MWh per % |
| Wind coefficient | −0.14 MWh per km/h |
| Rainfall coefficient | −1.07 MWh per mm |
| Model R² (full) | 0.9973 |
| Model RMSE | 2.04 MWh |
| Dominant pattern | Hot + Humid (PC1 explains 93% of variance) |
| Extreme heat forecast (45°C, 88%) | 204 MWh |
| Mild spring forecast (23°C, 52%) | 96 MWh |
| Required extra capacity on peak day | ~108 MWh |

The 2-PC compressed model achieves R² = 0.9956 — nearly identical accuracy with half the complexity.

---

## Dataset

**File:** `weather_data.csv`

14 days of weather observations across two weeks, with corresponding grid energy demand.

| Column | Unit | Description |
|---|---|---|
| `Day` | — | Day label (Mon-W1 … Sun-W2) |
| `Temperature_C` | °C | Daily average temperature |
| `Humidity_pct` | % | Relative humidity |
| `WindSpeed_kmh` | km/h | Average wind speed |
| `Rainfall_mm` | mm | Total rainfall |
| `EnergyDemand_MWh` | MWh | Measured grid energy demand |

---

## Requirements

- Python 3.8+
- NumPy

Install dependencies:

```bash
pip install numpy
```

Or if using `uv`:

```bash
uv sync
```

---

## Usage

```bash
python3 weather_la_project_FINAL.py
```

Both files must be in the same directory:

```
LAA_Project/
├── weather_la_project_FINAL.py
├── weather_data.csv
└── README.md
```

---

## Linear Algebra Concepts Covered

| Concept | Where Applied |
|---|---|
| Matrix representation | Weather data → A matrix, demand → b vector |
| Gaussian elimination / RREF | Shows system is inconsistent → motivates least squares |
| LU decomposition | Factorises AᵀA for the Normal Equation |
| Vector spaces, rank, nullity | Column space of A, Rank-Nullity theorem |
| Linear independence | Gram matrix det test on feature columns |
| Gram–Schmidt | Orthonormalises feature columns → QR decomposition |
| Orthogonal projection | b̂ = Q·Qᵀ·b onto col(A), minimum ‖e‖² |
| Least squares | x̂ = (AᵀA)⁻¹Aᵀb — demand forecast coefficients |
| Eigenvalues / Eigenvectors | Covariance matrix analysis, dominant weather pattern |
| Diagonalization | C = P·D·Pᵀ, PCA regression with k = 1…4 components |

All linear algebra operations (RREF, LU, Gram–Schmidt) are implemented from scratch without using black-box library solvers.
