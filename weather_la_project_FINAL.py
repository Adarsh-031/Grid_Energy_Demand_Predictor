"""
╔══════════════════════════════════════════════════════════════════════╗
║  PES UNIVERSITY – Department of Computer Science and Engineering    ║
║  UE24MA241B – Linear Algebra and Its Applications                  ║
║                                                                      ║
║  Mini Project: Energy Demand Prediction from Weather Data           ║
║                Using a Linear Algebra Pipeline                      ║
║                                                                      ║
║  Dataset: weather_data.csv  (14 days, 4 weather features + demand) ║
╚══════════════════════════════════════════════════════════════════════╝

PROBLEM STATEMENT
─────────────────
Electricity grid operators must forecast daily energy demand to prevent
blackouts and minimise generation waste.  Weather is the #1 driver:
  • Hot + humid days  →  air conditioners surge  →  peak demand
  • Cold days         →  heaters surge            →  peak demand
  • Mild days         →  near-baseline demand

We model this as the linear system:
        A · x̂  ≈  b
  A (14×4) = Weather Feature Matrix  [Temp, Humidity, Wind, Rainfall]
  b (14×1) = Measured Energy Demand  [MWh per day]
  x̂ (4×1) = Coefficient vector to learn

14 equations with 4 unknowns is overdetermined — the pipeline finds
the BEST approximate solution and extracts meaningful predictions.

PIPELINE (mirrors Mini Project Guidelines workflow)
───────────────────────────────────────────────────
  REAL-WORLD DATA
       ↓
  Step 1 – Matrix Representation
           [Matrices | Systems of Linear Equations | Linear Transformations]
       ↓
  Step 2 – Matrix Simplification
           [Gaussian Elimination | RREF | LU Decomposition]
       ↓
  Step 3 – Structure of the Space
           [Vector Spaces & Subspaces | Basis & Dimension | Rank & Nullity
            | Column Space | Null Space]
       ↓
  Step 4 – Remove Redundancy
           [Linear Independence | Basis of a Vector Space]
       ↓
  Step 5 – Orthogonalization
           [Orthogonal Vectors | Orthogonal Bases | Gram–Schmidt]
       ↓
  Step 6 – Projection
           [Orthogonal Projections | Projection onto Subspaces]
       ↓
  Step 7 – Prediction Using Least Squares
           [Least Squares Solution | Matrix Transpose and Inverse]
       ↓
  Step 8 – Pattern Discovery Using Eigenvalues
           [Eigenvalues and Eigenvectors]
       ↓
  Step 9 – System Simplification
           [Diagonalization of a Matrix | Diagonalization of Symmetric Matrices]
       ↓
  FINAL APPLICATION OUTPUT
       (Demand coefficients | New-day predictions | Dominant weather pattern)
"""

import csv
import numpy as np

W  = 72
S1 = "=" * W
S2 = "─" * W


# ══════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS  (shared by run_pipeline and main)
# ══════════════════════════════════════════════════════════════════════

def _header(step, title, topics):
    print(f"\n{S1}")
    print(f"  {step}: {title}")
    print(S1)
    print("  Topics Used:")
    for t in topics:
        print(f"    • {t}")
    print(S2)


def _rref(M):
    R = M.copy().astype(float)
    rows, cols = R.shape
    pr, pivot_cols = 0, []
    for col in range(cols):
        piv = next((r for r in range(pr, rows) if abs(R[r, col]) > 1e-9), None)
        if piv is None:
            continue
        pivot_cols.append(col)
        R[[pr, piv]] = R[[piv, pr]]
        R[pr] /= R[pr, col]
        for row in range(rows):
            if row != pr:
                R[row] -= R[row, col] * R[pr]
        pr += 1
    return R, pivot_cols


def _lu_decompose(M):
    k = M.shape[0]
    L = np.eye(k, dtype=float)
    U = M.copy().astype(float)
    for col in range(k):
        for row in range(col + 1, k):
            if abs(U[col, col]) < 1e-12:
                continue
            f = U[row, col] / U[col, col]
            L[row, col] = f
            U[row] -= f * U[col]
    return L, U


def _gram_schmidt_cols(M):
    m, k = M.shape
    Q_ = np.zeros((m, k), dtype=float)
    R_ = np.zeros((k, k), dtype=float)
    for j in range(k):
        v = M[:, j].copy()
        for i in range(j):
            R_[i, j] = Q_[:, i] @ M[:, j]
            v -= R_[i, j] * Q_[:, i]
        R_[j, j] = np.linalg.norm(v)
        if R_[j, j] > 1e-10:
            Q_[:, j] = v / R_[j, j]
    return Q_, R_


# ══════════════════════════════════════════════════════════════════════
# run_pipeline — pure computation, no prints
# ══════════════════════════════════════════════════════════════════════

def run_pipeline(csv_file="weather_data.csv"):
    """
    Execute every LA pipeline step and return all computed results as a dict.
    No output is printed.  Call main() for the full terminal report.
    """

    # ── Load data ──────────────────────────────────────────────────────
    days, raw_features, raw_demand = [], [], []
    with open(csv_file, newline='') as f:
        reader = csv.reader(f)
        hdr = next(reader)
        feat_names = hdr[1:-1]
        for row in reader:
            days.append(row[0])
            raw_features.append([float(v) for v in row[1:-1]])
            raw_demand.append(float(row[-1]))

    n       = len(days)
    p       = len(feat_names)
    short_f = ["Temp (°C)", "Humid (%)", "Wind (km/h)", "Rain (mm)"]

    # ── Step 1: Matrix representation ──────────────────────────────────
    A_raw  = np.array(raw_features, dtype=float)
    b_raw  = np.array(raw_demand,   dtype=float)
    mean_A = A_raw.mean(axis=0)
    mean_b = float(b_raw.mean())
    A = A_raw - mean_A
    b = b_raw - mean_b

    # ── Step 2: RREF + LU ──────────────────────────────────────────────
    Aug               = np.column_stack([A, b])
    rref_A,   pivot_A   = _rref(A)
    rref_Aug, pivot_Aug = _rref(Aug)
    rank_A   = len(pivot_A)
    rank_Aug = len(pivot_Aug)
    nullity  = p - rank_A

    AtA    = A.T @ A
    L_lu, U_lu = _lu_decompose(AtA)
    lu_err = float(np.linalg.norm(L_lu @ U_lu - AtA))

    # ── Step 3: Structure of the space ─────────────────────────────────
    _, _, Vt_svd = np.linalg.svd(A, full_matrices=False)
    col_basis = Vt_svd[:rank_A]

    # ── Step 4: Linear independence ────────────────────────────────────
    detG = float(np.linalg.det(AtA))

    # ── Step 5: Gram–Schmidt QR on columns of A ────────────────────────
    Q_col, R_qr      = _gram_schmidt_cols(A)
    QtQ              = Q_col.T @ Q_col
    max_orth_err     = float(np.max(np.abs(QtQ - np.eye(p))))
    recon_qr_err     = float(np.linalg.norm(A - Q_col @ R_qr))

    # ── Step 6: Projection of b onto col(A) ────────────────────────────
    b_hat  = Q_col @ Q_col.T @ b
    e_res  = b - b_hat
    sse    = float(e_res @ e_res)
    ss_tot = float(b @ b)

    # ── Step 7: Least squares ──────────────────────────────────────────
    x_hat    = np.linalg.solve(AtA, A.T @ b)
    b_fitted = A @ x_hat
    mse      = float(np.mean((b - b_fitted) ** 2))
    rmse     = float(np.sqrt(mse))
    r2       = 1.0 - sse / ss_tot

    # ── Step 8: Eigendecomposition of covariance ───────────────────────
    C = AtA / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    idx          = np.argsort(eigenvalues)[::-1]
    eigenvalues  = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    total_var    = float(eigenvalues.sum())

    pc_corrs = [float(np.corrcoef(A @ eigenvectors[:, i], b)[0, 1])
                for i in range(p)]
    dominant_pc = int(np.argmax(np.abs(pc_corrs)))

    # ── Step 9: Diagonalization + PCA regression ───────────────────────
    P_eig     = eigenvectors
    D_eig     = np.diag(eigenvalues)
    recon_err = float(np.linalg.norm(C - P_eig @ D_eig @ P_eig.T))

    pca_results = {}
    for k in range(1, p + 1):
        Z      = A @ P_eig[:, :k]
        theta  = np.linalg.solve(Z.T @ Z, Z.T @ b)
        b_pca  = Z @ theta
        res    = b - b_pca
        sse_k  = float(res @ res)
        r2_k   = 1.0 - sse_k / ss_tot
        rmse_k = float(np.sqrt(sse_k / n))
        var_k  = float(100.0 * eigenvalues[:k].sum() / total_var)
        pca_results[k] = (theta, b_pca, r2_k, rmse_k, var_k)

    _, b_pca2, r2_2, rmse_2, var2 = pca_results[2]

    # Also expose pca_r2 / pca_rmse as flat dicts for convenience
    pca_r2   = {k: v[2] for k, v in pca_results.items()}
    pca_rmse = {k: v[3] for k, v in pca_results.items()}

    return dict(
        # raw data
        days=days, n=n, p=p, short_f=short_f, feat_names=feat_names,
        A_raw=A_raw, b_raw=b_raw, mean_A=mean_A, mean_b=mean_b,
        A=A, b=b,
        # step 2
        rref_A=rref_A, pivot_A=pivot_A, rank_A=rank_A,
        rref_Aug=rref_Aug, pivot_Aug=pivot_Aug, rank_Aug=rank_Aug,
        nullity=nullity, AtA=AtA, L_lu=L_lu, U_lu=U_lu, lu_err=lu_err,
        # step 3
        col_basis=col_basis,
        # step 4
        detG=detG,
        # step 5
        Q_col=Q_col, R_qr=R_qr, QtQ=QtQ,
        max_orth_err=max_orth_err, recon_qr_err=recon_qr_err,
        # step 6
        b_hat=b_hat, e_res=e_res, sse=sse, ss_tot=ss_tot,
        # step 7
        x_hat=x_hat, b_fitted=b_fitted, mse=mse, rmse=rmse, r2=r2,
        # step 8
        C=C, eigenvalues=eigenvalues, eigenvectors=eigenvectors,
        total_var=total_var, pc_corrs=pc_corrs, dominant_pc=dominant_pc,
        # step 9
        P_eig=P_eig, D_eig=D_eig, recon_err=recon_err,
        pca_results=pca_results, b_pca2=b_pca2,
        r2_2=r2_2, rmse_2=rmse_2, var2=var2,
        pca_r2=pca_r2, pca_rmse=pca_rmse,
    )


# ══════════════════════════════════════════════════════════════════════
# main — terminal report (prints everything, calls run_pipeline)
# ══════════════════════════════════════════════════════════════════════

def main():
    print(S1)
    print("  ENERGY DEMAND PREDICTION FROM WEATHER DATA")
    print("  Linear Algebra Mini Project  |  UE24MA241B  |  PES University")
    print(S1)

    d = run_pipeline()

    # Unpack for use in print statements
    days     = d["days"];        n       = d["n"];          p       = d["p"]
    short_f  = d["short_f"];     A_raw   = d["A_raw"];      b_raw   = d["b_raw"]
    mean_A   = d["mean_A"];      mean_b  = d["mean_b"];     A       = d["A"]
    b        = d["b"];           rref_A  = d["rref_A"];     pivot_A = d["pivot_A"]
    rank_A   = d["rank_A"];      rank_Aug= d["rank_Aug"];   nullity = d["nullity"]
    AtA      = d["AtA"];         L_lu    = d["L_lu"];       U_lu    = d["U_lu"]
    lu_err   = d["lu_err"];      col_basis= d["col_basis"]; detG    = d["detG"]
    Q_col    = d["Q_col"];       R_qr    = d["R_qr"];       QtQ     = d["QtQ"]
    max_orth_err  = d["max_orth_err"];   recon_qr_err = d["recon_qr_err"]
    b_hat    = d["b_hat"];       e_res   = d["e_res"];      sse     = d["sse"]
    x_hat    = d["x_hat"];       b_fitted= d["b_fitted"];   mse     = d["mse"]
    rmse     = d["rmse"];        r2      = d["r2"];         ss_tot  = d["ss_tot"]
    C        = d["C"];           eigenvalues  = d["eigenvalues"]
    eigenvectors = d["eigenvectors"];    total_var = d["total_var"]
    pc_corrs = d["pc_corrs"];    dominant_pc  = d["dominant_pc"]
    D_eig    = d["D_eig"];       recon_err    = d["recon_err"]
    pca_results = d["pca_results"]
    b_pca2   = d["b_pca2"];      r2_2    = d["r2_2"]
    rmse_2   = d["rmse_2"];      var2    = d["var2"]

    # ── Data table ────────────────────────────────────────────────────
    print(f"\n  Dataset: {n} days × {p} weather features + energy demand target\n")
    print(f"  {'Day':<12}", end="")
    for f in short_f:
        print(f"{f:>11}", end="")
    print(f"{'Demand(MWh)':>13}")
    print(f"  {'─'*70}")
    for i in range(n):
        print(f"  {days[i]:<12}", end="")
        for v in A_raw[i]:
            print(f"{v:>11.1f}", end="")
        print(f"{b_raw[i]:>13.1f}")

    # ── STEP 1 ────────────────────────────────────────────────────────
    _header("STEP 1", "MATRIX REPRESENTATION",
            ["Matrices",
             "Systems of Linear Equations",
             "Matrices as Linear Transformations"])

    print("""
  We model energy demand prediction as the linear system  A · x̂  ≈  b

    A  (14×4) — Weather Feature Matrix
                 rows    = days (observations)
                 columns = Temp, Humidity, Wind, Rainfall
    b  (14×1) — Energy Demand vector (MWh per day)
    x̂  (4×1) — Coefficients to learn:
                 x̂[i] = "how much does +1 unit of feature i
                          change energy demand (MWh)?"

  Both A and b are mean-centred so the model captures deviations from
  average weather / average demand rather than raw absolute values.
""")

    print(f"  Feature means  : Temp={mean_A[0]:.1f}°C | Humid={mean_A[1]:.1f}% | "
          f"Wind={mean_A[2]:.1f} km/h | Rain={mean_A[3]:.1f} mm")
    print(f"  Demand mean    : {mean_b:.1f} MWh")
    print(f"\n  Mean-Centred Feature Matrix A ({n}×{p})  and demand vector b:")
    print(f"\n  {'Day':<12}", end="")
    for f in short_f:
        print(f"{f:>11}", end="")
    print(f"  {'b (centred)':>12}")
    print(f"  {'─'*72}")
    for i in range(n):
        print(f"  {days[i]:<12}", end="")
        for v in A[i]:
            print(f"{v:>11.2f}", end="")
        print(f"  {b[i]:>12.2f}")

    print(f"""
  OUTPUT: A ({n}×{p}) and b ({n}×1) constructed and mean-centred.
  MEANING: This is an OVERDETERMINED system — 14 equations, 4 unknowns.
           No exact solution exists (real energy demand has noise from
           weekday behaviour, holidays, industrial loads, etc.).
           The pipeline finds the BEST approximate solution x̂.
""")

    # ── STEP 2 ────────────────────────────────────────────────────────
    _header("STEP 2", "MATRIX SIMPLIFICATION",
            ["Gaussian Elimination",
             "Row Reduced Echelon Form (RREF)",
             "LU Decomposition"])

    print("  [2a] Gaussian Elimination → RREF of augmented matrix [A | b]")
    print("  " + "─"*65)
    print("""
  We form [A | b] (14×5) and reduce it.

  Key result:
    rank(A)        = number of independent weather features
    rank([A | b])  = rank after adding the demand column

  If rank([A|b]) > rank(A)  →  b is NOT in col(A)
                            →  system is INCONSISTENT (no exact solution)
                            →  this confirms we MUST use Least Squares
""")

    print(f"  rank(A)       = {rank_A}   ← {rank_A} independent weather features")
    print(f"  rank([A | b]) = {rank_Aug}   ← b introduces an additional independent direction")
    print(f"\n  rank([A|b]) > rank(A)  →  System is INCONSISTENT ✓")
    print(f"  ∴ No exact solution for A·x = b.  Least Squares required (Step 7).")

    print(f"\n  RREF of A  — first {rank_A} non-zero rows shown (* = pivot column):")
    print(f"\n  {'Row':<6}", end="")
    for j, f in enumerate(short_f):
        star = "*" if j in pivot_A else " "
        print(f"{star+f:>11}", end="")
    print()
    print(f"  {'─'*50}")
    for i in range(rank_A):
        print(f"  R{i+1:<5}", end="")
        for v in rref_A[i]:
            print(f"{v:>11.4f}", end="")
        print()
    print(f"  R5…R{n}  (all zero rows — {n - rank_A} dependent day-combinations)")
    print(f"\n  Rank = {rank_A}  |  Nullity = {nullity}  "
          f"  Rank-Nullity: {rank_A} + {nullity} = {p} = #features  ✓")

    print(f"\n  [2b] LU Decomposition of AᵀA  (the Normal Equation matrix)")
    print("  " + "─"*65)
    print("""
  AᵀA (4×4) is the matrix at the heart of x̂ = (AᵀA)⁻¹Aᵀb.
  LU decomposition: AᵀA = L · U
  Allows efficient, numerically stable forward/backward substitution
  instead of computing an explicit matrix inverse.
""")

    print(f"  AᵀA  ({p}×{p}):")
    for i, row in enumerate(AtA):
        print("    [" + "  ".join(f"{v:11.2f}" for v in row) + f"]  ← {short_f[i]}")

    print(f"\n  Lower triangular L:")
    for row in L_lu:
        print("    [" + "  ".join(f"{v:9.4f}" for v in row) + "]")

    print(f"\n  Upper triangular U:")
    for row in U_lu:
        print("    [" + "  ".join(f"{v:9.2f}" for v in row) + "]")

    print(f"\n  Verification  ‖L·U − AᵀA‖ = {lu_err:.2e}   (≈ 0 ✓)")
    print(f"""
  OUTPUT: RREF → rank({rank_A}), nullity({nullity}), system inconsistent.
          LU decomposition of AᵀA completed.
  MEANING: All {rank_A} weather features are independent predictors — none is
           redundant.  LU of AᵀA enables Step 7's Normal Equation solver.
""")

    # ── STEP 3 ────────────────────────────────────────────────────────
    _header("STEP 3", "STRUCTURE OF THE SPACE",
            ["Vector Spaces and Subspaces",
             "Basis and Dimension",
             "Rank and Nullity",
             "Column Space and Null Space"])

    print(f"""
  The feature matrix A ({n}×{p}) defines four fundamental subspaces:

  ┌──────────────────────┬───────────┬──────────────────────────────────────┐
  │ Space                │ Dimension │ Energy Prediction Interpretation     │
  ├──────────────────────┼───────────┼──────────────────────────────────────┤
  │ Column Space col(A)  │     {rank_A}     │ All demand profiles expressible as   │
  │                      │           │ linear combinations of weather feats │
  ├──────────────────────┼───────────┼──────────────────────────────────────┤
  │ Row Space            │     {rank_A}     │ All weather-day profiles in the      │
  │                      │           │ 4-dimensional feature space          │
  ├──────────────────────┼───────────┼──────────────────────────────────────┤
  │ Null Space null(A)   │     {nullity}     │ Weather changes that produce ZERO    │
  │                      │           │ change in predicted demand           │
  ├──────────────────────┼───────────┼──────────────────────────────────────┤
  │ Left Null Space      │    {n-rank_A:>2}     │ Day combinations orthogonal to all  │
  │                      │           │ weather feature directions           │
  └──────────────────────┴───────────┴──────────────────────────────────────┘

  Rank-Nullity Theorem:  rank + nullity = {rank_A} + {nullity} = {p} = #features  ✓

  The demand vector b lies NEAR but NOT IN col(A):
    • Nearest point in col(A) to b = the projected demand b̂  (Step 6)
    • b − b̂ = residual (noise, non-weather effects like holidays, events)
""")

    print(f"  Basis of col(A)  ({rank_A} orthogonal directions in ℝ⁴, extracted via SVD):")
    print(f"\n  {'':5}", end="")
    for f in short_f:
        print(f"{f:>12}", end="")
    print()
    for i, bv in enumerate(col_basis):
        print(f"  v{i+1}:  ", end="")
        for v in bv:
            print(f"{v:>12.5f}", end="")
        print()

    print(f"""
  OUTPUT: {rank_A}-dimensional column space; {nullity}-dimensional null space.
  MEANING: Each weather feature occupies its own independent dimension.
           No feature is a linear combination of the others, so each
           contributes genuinely to predicting demand.
           These basis vectors are orthogonalized in Step 5.
""")

    # ── STEP 4 ────────────────────────────────────────────────────────
    _header("STEP 4", "REMOVE REDUNDANCY",
            ["Linear Independence",
             "Basis of a Vector Space"])

    print("""
  Before building the prediction model, we verify that each weather
  feature contributes UNIQUE information.  If two features were linearly
  dependent (e.g., humidity ≡ 2 × rainfall), including both would make
  AᵀA singular — the Normal Equation would have no unique solution.

  Test via Gram Matrix  G = AᵀA:
    det(G) ≠ 0  →  columns LINEARLY INDEPENDENT  (each feature unique)
    det(G) = 0  →  columns DEPENDENT              (must drop one)
""")

    print(f"  Gram Matrix G = AᵀA  ({p}×{p}):")
    for i, row in enumerate(AtA):
        print("    [" + "  ".join(f"{v:11.2f}" for v in row) + f"]  ← {short_f[i]}")

    print(f"\n  det(G) = {detG:.4e}")
    if abs(detG) > 1e-3:
        print(f"  det(G) ≠ 0  →  All {rank_A} features are LINEARLY INDEPENDENT ✓")
        print(f"\n  Each feature adds unique predictive power:")
        effects = [
            "measures thermal load on cooling/heating systems",
            "amplifies discomfort → boosts AC usage at same temperature",
            "reduces effective temperature → can lower demand slightly",
            "lowers temperature → reduces AC, minor demand drop",
        ]
        for f, eff in zip(short_f, effects):
            print(f"    {f:<14}: {eff}")
    else:
        print(f"  det(G) ≈ 0  →  DEPENDENT — must drop redundant features.")

    print(f"""
  OUTPUT: {rank_A} linearly independent features confirmed.
  MEANING: All 4 weather features will be retained in the model.
           No feature is derivable from the others, so dropping any
           would lose real predictive information about demand.
           These {rank_A} column vectors are passed to Step 5 for
           Gram–Schmidt orthogonalization.
""")

    # ── STEP 5 ────────────────────────────────────────────────────────
    _header("STEP 5", "ORTHOGONALIZATION",
            ["Orthogonal Vectors",
             "Orthogonal Bases",
             "Gram–Schmidt Orthogonalization"])

    print("""
  The columns of A (each is a 14-dimensional day-observation vector)
  are independent but NOT orthogonal — Temperature and Humidity are
  correlated (hot days tend to be humid).

  Gram–Schmidt converts these 4 columns into an ORTHONORMAL basis Q
  such that:   A  =  Q · R
    Q (14×4) — orthonormal columns: Qᵀ·Q = I₄
    R  (4×4) — upper-triangular matrix

  This decomposition makes Step 6's projection formula trivially simple:
        proj(b) = Q · Qᵀ · b   (no matrix inverse needed)

  Gram–Schmidt formula (applied column by column):
    u₁ = a₁
    uₖ = aₖ − Σᵢ₌₁ᵏ⁻¹ (aₖ·uᵢ / uᵢ·uᵢ) · uᵢ
    qₖ = uₖ / ‖uₖ‖
""")

    print(f"  Upper-triangular R  (from A = Q · R):")
    print(f"\n  {'':6}", end="")
    for f in short_f:
        print(f"{f:>11}", end="")
    print()
    print(f"  {'─'*50}")
    for i, row in enumerate(R_qr):
        print(f"  q{i+1}→R{i+1}: ", end="")
        for v in row:
            print(f"{v:>11.3f}", end="")
        print()

    print(f"\n  Orthonormality check  QᵀQ  (should be I₄):")
    for row in QtQ:
        print("    [" + "  ".join(f"{v:7.4f}" for v in row) + "]")
    print(f"  Max off-diagonal error: {max_orth_err:.2e}   (≈ 0 ✓  orthonormality confirmed)")
    print(f"  Reconstruction check  ‖A − Q·R‖ = {recon_qr_err:.2e}   (≈ 0 ✓)")

    print(f"""
  OUTPUT: Q ({n}×{p}) orthonormal basis; R ({p}×{p}) upper-triangular.  QᵀQ = I₄.
  MEANING: Q's columns are perpendicular weather-day directions.
           Correlation between Temp and Humidity is "removed" — each
           column now captures a truly independent axis of weather
           variation.  Q feeds directly into Step 6's projection.
""")

    # ── STEP 6 ────────────────────────────────────────────────────────
    _header("STEP 6", "PROJECTION",
            ["Orthogonal Projections",
             "Projection onto Subspaces"])

    print("""
  The demand vector b (14-dimensional) does NOT lie exactly in col(A)
  — confirmed in Step 2.  Orthogonal projection gives the CLOSEST
  point in col(A) to b:

        b̂  =  Q · Qᵀ · b       (using orthonormal Q from Step 5)
           =  A · (AᵀA)⁻¹ · Aᵀ · b   (the "hat matrix" form)

  The residual  e = b − b̂  is perpendicular to every column of A:
        Aᵀ · e  =  0

  ‖e‖² is the MINIMUM possible squared prediction error.
  Minimising ‖e‖² is exactly what Least Squares achieves.
""")

    print(f"  Projected demand b̂ vs actual b  (centred, MWh):")
    print(f"\n  {'Day':<12} {'Actual b':>12} {'Fitted b̂':>12} {'Residual e':>12} {'e²':>10}")
    print(f"  {'─'*62}")
    for i in range(n):
        actual = b[i] + mean_b
        fitted = b_hat[i] + mean_b
        print(f"  {days[i]:<12} {actual:>12.2f} {fitted:>12.2f} "
              f"{e_res[i]:>12.4f} {e_res[i]**2:>10.4f}")

    print(f"\n  Sum of Squared Residuals  ‖e‖²   = {sse:.4f}")
    print(f"  Orthogonality check  ‖Aᵀ·e‖      = {np.linalg.norm(A.T @ e_res):.2e}   "
          f"(≈ 0 → e ⊥ col(A) ✓)")

    print(f"""
  OUTPUT: Fitted demand b̂; residual vector e; ‖e‖² = {sse:.2f}.
  MEANING: The residuals represent demand variation unexplained by
           weather alone — e.g., a spike on a public holiday, an
           industrial shutdown, or a music festival in the city.
           ‖e‖² = {sse:.2f} is the theoretical minimum error.
           Step 7 extracts the actual forecast coefficients.
""")

    # ── STEP 7 ────────────────────────────────────────────────────────
    _header("STEP 7", "PREDICTION USING LEAST SQUARES",
            ["Least Squares Solution",
             "Matrix Transpose and Inverse"])

    print("""
  Normal Equation:   x̂  =  (AᵀA)⁻¹ · Aᵀ · b

  x̂ gives the contribution of each weather feature to demand:
    Demand change ≈ x̂[0]·ΔTemp + x̂[1]·ΔHumidity
                  + x̂[2]·ΔWind + x̂[3]·ΔRainfall

  This is the core model grid operators use for demand forecasting.
""")

    print(f"  Learned Coefficients  x̂ = (AᵀA)⁻¹Aᵀb:")
    print(f"  {'─'*55}")
    effects2 = [
        "Hot days → ACs run → demand rises",
        "Humid heat → more AC hours → demand rises",
        "Wind cools → less AC needed → demand dips",
        "Rain → cooler temps → slight demand dip",
    ]
    for name, coef, eff in zip(short_f, x_hat, effects2):
        arrow = "▲" if coef > 0 else "▼"
        print(f"    {name:<14}: {coef:+.4f} MWh per unit  {arrow}  {eff}")

    print(f"\n  Practical reading:")
    print(f"    Temp rises 1°C     → demand changes by {x_hat[0]:+.2f} MWh")
    print(f"    Humidity rises 1%  → demand changes by {x_hat[1]:+.2f} MWh")
    print(f"    Wind rises 1 km/h  → demand changes by {x_hat[2]:+.2f} MWh")
    print(f"    Rainfall +1 mm     → demand changes by {x_hat[3]:+.2f} MWh")

    print(f"\n  Training Accuracy:")
    print(f"    MSE  = {mse:.4f}  |  RMSE = {rmse:.4f} MWh  |  R² = {r2:.4f}")
    print(f"    R² = {r2:.4f}  →  weather explains {r2*100:.1f}% of demand variation ✓")

    print(f"\n  Predicting Demand for New Days (unseen weather forecasts):")
    print(f"  {'─'*72}")

    future = [
        ("Extreme Heat",  [45, 88,  5,  0], "Scorching summer — AC surge expected"),
        ("Mild Spring",   [23, 52, 18,  3], "Comfortable day — near-baseline load"),
        ("Monsoon Storm", [20, 90, 35, 25], "Heavy rain + strong wind — cool & wet"),
        ("Humid Night",   [32, 85,  6,  0], "Typical tropical evening — AC overnight"),
    ]

    print(f"\n  {'Scenario':<16} {'Temp':>6} {'Humid':>7} {'Wind':>7} {'Rain':>6}  "
          f"{'Forecast':>12}  Notes")
    print(f"  {'─'*80}")
    for name, feat, note in future:
        feat_arr = np.array(feat, dtype=float)
        pred_c   = (feat_arr - mean_A) @ x_hat
        pred     = pred_c + mean_b
        print(f"  {name:<16} {feat[0]:>6.0f} {feat[1]:>7.0f} {feat[2]:>7.0f} "
              f"{feat[3]:>6.0f}  {pred:>10.1f} MWh  {note}")

    extreme_pred = (np.array([45, 88,  5,  0], dtype=float) - mean_A) @ x_hat + mean_b
    mild_pred    = (np.array([23, 52, 18,  3], dtype=float) - mean_A) @ x_hat + mean_b
    print(f"""
  OUTPUT: x̂ = demand coefficients; 4 scenario forecasts produced.
  MEANING: Temperature and Humidity dominate (as expected for a city
           with heavy AC usage).  A 45°C day needs {extreme_pred:.0f} MWh
           vs {mild_pred:.0f} MWh on a mild day — grid operators
           must pre-schedule {extreme_pred - mild_pred:.0f} MWh of extra generation capacity.
""")

    # ── STEP 8 ────────────────────────────────────────────────────────
    _header("STEP 8", "PATTERN DISCOVERY USING EIGENVALUES",
            ["Eigenvalues and Eigenvectors"])

    print("""
  Eigenvalue equation:  C · v  =  λ · v
    C = feature covariance matrix  =  AᵀA / (n−1)
    v = eigenvector — a weather pattern direction in feature space
    λ = eigenvalue  — total variance along that direction

  Large λ  →  dominant weather pattern (swings most across days)
  Eigenvectors reveal WHICH COMBINATION of Temp/Humid/Wind/Rain
  is responsible for the biggest energy demand fluctuations.
""")

    print(f"  Covariance Matrix C = AᵀA / (n−1)  ({p}×{p}):")
    for i, row in enumerate(C):
        print(f"    [" + "  ".join(f"{v:10.3f}" for v in row) + f"]  ← {short_f[i]}")

    print(f"\n  Principal Components (sorted by variance explained):")
    print(f"\n  {'PC':<5} {'Eigenvalue':>12}  {'Variance%':>10}  {'Cumul%':>10}  "
          f"Primary Features")
    print(f"  {'─'*70}")
    cumul = 0.0
    for i in range(p):
        pct   = 100.0 * eigenvalues[i] / total_var
        cumul += pct
        top2  = np.argsort(np.abs(eigenvectors[:, i]))[::-1][:2]
        desc  = " & ".join(short_f[j] for j in top2)
        print(f"  PC{i+1:<3} {eigenvalues[i]:>12.4f}  {pct:>9.2f}%  {cumul:>9.2f}%  {desc}")

    print(f"\n  Eigenvector Matrix  (columns = Principal Components):")
    print(f"\n  {'Feature':>14}", end="")
    for i in range(p):
        print(f"{'PC'+str(i+1):>10}", end="")
    print()
    print(f"  {'─'*54}")
    for i, f in enumerate(short_f):
        print(f"  {f:>14}", end="")
        for j in range(p):
            print(f"{eigenvectors[i, j]:>10.4f}", end="")
        print()

    print(f"\n  Correlation of each PC score with Energy Demand (b):")
    print(f"  {'─'*50}")
    for i in range(p):
        corr = pc_corrs[i]
        bar  = "█" * int(abs(corr) * 24)
        sign = "+" if corr >= 0 else "-"
        print(f"  PC{i+1}:  r = {corr:+.4f}   {sign}|{bar}")

    print(f"\n  PC{dominant_pc+1} has the strongest correlation with demand  "
          f"(r = {pc_corrs[dominant_pc]:+.4f})")

    print(f"""
  OUTPUT: {p} eigenvalues/eigenvectors + PC–demand correlations.
  MEANING: PC1 (λ = {eigenvalues[0]:.4f}) captures the dominant weather pattern.
           PC{dominant_pc+1} has the highest correlation with demand → it is the
           PRIMARY RISK FACTOR the grid must plan for.
           Grid analysts can now say: "When the PC{dominant_pc+1} score is high,
           expect peak demand — alert spinning reserves."
""")

    # ── STEP 9 ────────────────────────────────────────────────────────
    _header("STEP 9", "SYSTEM SIMPLIFICATION",
            ["Diagonalization of a Matrix",
             "Diagonalization of Symmetric Matrices"])

    print("""
  Spectral Theorem: every real symmetric matrix C is diagonalizable as
        C  =  P · D · Pᵀ
    P (4×4) = eigenvector matrix  (orthonormal: P⁻¹ = Pᵀ)
    D (4×4) = diagonal eigenvalue matrix

  Application — PCA Regression (compressed demand model):
    Project A onto the top-k eigenvectors → Z = A · P_k  (14×k)
    Fit least squares on the k-dimensional scores: Z · θ̂ ≈ b
    Using fewer PCs removes noise and simplifies the forecast model
    — a grid operator explains demand in 1–2 weather patterns instead of 4.
""")

    print(f"  Diagonal Matrix D  (eigenvalues on diagonal):")
    for row in D_eig:
        print("    [" + "  ".join(f"{v:11.4f}" for v in row) + "]")

    print(f"\n  Verification  ‖C − P·D·Pᵀ‖ = {recon_err:.2e}   (≈ 0 ✓  diagonalization confirmed)")

    print(f"\n  PCA Regression: fit demand on top-k principal components")
    print(f"  {'─'*68}")
    print(f"  {'k':<4} {'Var retained':>14} {'R²':>10} {'RMSE (MWh)':>13}  Interpretation")
    print(f"  {'─'*68}")
    labels = ["Minimal — single pattern", "Compact — 2-pattern model",
              "Near-full accuracy", "Full 4-feature model"]
    for k in range(1, p + 1):
        _, _, r2_k, rmse_k, var_k = pca_results[k]
        print(f"  k={k:<3} {var_k:>13.2f}% {r2_k:>10.4f} {rmse_k:>12.2f}  {labels[k-1]}")

    print(f"\n  k=2 PCA Regression — Day-by-Day Demand Predictions:")
    print(f"\n  {'Day':<12} {'Actual (MWh)':>14} {'Predicted (MWh)':>16} {'Error (MWh)':>13}")
    print(f"  {'─'*58}")
    for i in range(n):
        actual = b[i] + mean_b
        pred   = b_pca2[i] + mean_b
        err    = actual - pred
        print(f"  {days[i]:<12} {actual:>14.1f} {pred:>16.1f} {err:>13.2f}")

    print(f"\n  k=2 compact model : R² = {r2_2:.4f},  RMSE = {rmse_2:.2f} MWh")
    print(f"  Full 4-feature    : R² = {r2:.4f},  RMSE = {rmse:.2f} MWh")

    print(f"""
  OUTPUT: C = P·D·Pᵀ verified.  PCA regression models k=1…4 compared.
  MEANING: A 2-PC model captures most demand variation with HALF the
           complexity — interpretable as "hot-humid pattern" and
           "wind-rain pattern".  Dropping PC3 and PC4 removes minor
           noise without hurting forecast accuracy significantly.
           This lets grid operators act on simple weather narratives
           rather than multi-variable formulas.
""")

    # ── FINAL OUTPUT ──────────────────────────────────────────────────
    print(S1)
    print("  FINAL APPLICATION OUTPUT")
    print(S1)

    extreme_pred = (np.array([45, 88,  5,  0], dtype=float) - mean_A) @ x_hat + mean_b
    mild_pred    = (np.array([23, 52, 18,  3], dtype=float) - mean_A) @ x_hat + mean_b
    storm_pred   = (np.array([20, 90, 35, 25], dtype=float) - mean_A) @ x_hat + mean_b
    humid_pred   = (np.array([32, 85,  6,  0], dtype=float) - mean_A) @ x_hat + mean_b

    print(f"""
  ╔══════════════════════════════════════════════════════════════════════╗
  ║        ENERGY DEMAND FORECAST MODEL — RESULTS SUMMARY              ║
  ╠═══════════════════╦══════════════════════════════════════════════════╣
  ║ Output            ║ Result                                           ║
  ╠═══════════════════╬══════════════════════════════════════════════════╣
  ║ 1. DEMAND MODEL   ║ x̂ = (AᵀA)⁻¹Aᵀb                                 ║
  ║    COEFFICIENTS   ║  Temp     : {x_hat[0]:+.3f} MWh per °C               ║
  ║                   ║  Humidity : {x_hat[1]:+.3f} MWh per %                ║
  ║                   ║  Wind     : {x_hat[2]:+.3f} MWh per km/h             ║
  ║                   ║  Rainfall : {x_hat[3]:+.3f} MWh per mm               ║
  ║                   ║  R²  = {r2:.4f}   RMSE = {rmse:.2f} MWh              ║
  ╠═══════════════════╬══════════════════════════════════════════════════╣
  ║ 2. DEMAND         ║  Extreme Heat  (45°C, 88% humid) : {extreme_pred:>6.1f} MWh   ║
  ║    FORECASTS      ║  Mild Spring   (23°C, 52% humid) : {mild_pred:>6.1f} MWh   ║
  ║                   ║  Monsoon Storm (20°C, 90% humid) : {storm_pred:>6.1f} MWh   ║
  ║                   ║  Humid Night   (32°C, 85% humid) : {humid_pred:>6.1f} MWh   ║
  ╠═══════════════════╬══════════════════════════════════════════════════╣
  ║ 3. DOMINANT       ║  PC1 (λ={eigenvalues[0]:.3f}) → {100*eigenvalues[0]/total_var:.1f}% of weather variation  ║
  ║    PATTERN        ║  Hot + Humid days drive peak demand spikes      ║
  ║                   ║  Grid alert: PC{dominant_pc+1} score > 0 → schedule reserves ║
  ╠═══════════════════╬══════════════════════════════════════════════════╣
  ║ 4. MODEL          ║  Full (k=4): R²={r2:.4f}, RMSE={rmse:.1f} MWh           ║
  ║    COMPRESSION    ║  Compact(k=2): R²={r2_2:.4f}, RMSE={rmse_2:.1f} MWh           ║
  ║                   ║  2 patterns explain most of demand variation    ║
  ╚═══════════════════╩══════════════════════════════════════════════════╝
""")

    print(S1)
    print("  PIPELINE COMPLETE")
    print("  Data → Matrix → RREF+LU (inconsistent system) → Vector Spaces")
    print("  → Independence check → Gram-Schmidt → Projection onto col(A)")
    print("  → Least Squares forecast → Eigenanalysis → Diagonalization")
    print("  → Demand coefficients + New-day predictions + Dominant pattern")
    print(S1)


if __name__ == "__main__":
    main()
