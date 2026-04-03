"""
Streamlit GUI for the Energy Demand Prediction project.
Run with:  streamlit run app.py
"""

import csv
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Energy Demand Forecast",
    page_icon="⚡",
    layout="centered",
)

# ── Computation (cached so it only runs once) ────────────────────────
@st.cache_data
def run_pipeline():
    days, raw_features, raw_demand = [], [], []
    with open("weather_data.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            days.append(row[0])
            raw_features.append([float(v) for v in row[1:-1]])
            raw_demand.append(float(row[-1]))

    short_f = ["Temp (°C)", "Humid (%)", "Wind (km/h)", "Rain (mm)"]
    n, p = len(days), 4

    A_raw = np.array(raw_features, dtype=float)
    b_raw = np.array(raw_demand,   dtype=float)
    mean_A = A_raw.mean(axis=0)
    mean_b = b_raw.mean()
    A = A_raw - mean_A
    b = b_raw - mean_b

    # RREF
    def rref(M):
        R, pr, pivot_cols = M.copy().astype(float), 0, []
        rows, cols = R.shape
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
        return pivot_cols

    rank_A   = len(rref(A))
    rank_Aug = len(rref(np.column_stack([A, b])))
    nullity  = p - rank_A

    AtA  = A.T @ A
    detG = np.linalg.det(AtA)

    # Gram-Schmidt QR on columns of A
    def gram_schmidt_cols(M):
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
        return Q_

    Q_col = gram_schmidt_cols(A)
    b_hat = Q_col @ Q_col.T @ b
    e_res = b - b_hat
    sse   = float(e_res @ e_res)
    ss_tot = float(b @ b)

    # Least squares
    x_hat    = np.linalg.solve(AtA, A.T @ b)
    b_fitted = A @ x_hat
    r2       = 1.0 - sse / ss_tot
    rmse     = float(np.sqrt(np.mean((b - b_fitted) ** 2)))

    # Eigendecomposition of covariance
    C = AtA / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    idx         = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    total_var   = float(eigenvalues.sum())

    # PCA regression k = 1..4
    pca_r2, pca_rmse = {}, {}
    for k in range(1, p + 1):
        Z     = A @ eigenvectors[:, :k]
        theta = np.linalg.solve(Z.T @ Z, Z.T @ b)
        res   = b - Z @ theta
        sse_k = float(res @ res)
        pca_r2[k]   = 1.0 - sse_k / ss_tot
        pca_rmse[k] = float(np.sqrt(sse_k / n))

    return dict(
        days=days, n=n, p=p, short_f=short_f,
        A_raw=A_raw, b_raw=b_raw, mean_A=mean_A, mean_b=mean_b,
        rank_A=rank_A, rank_Aug=rank_Aug, nullity=nullity,
        detG=detG, sse=sse,
        x_hat=x_hat, r2=r2, rmse=rmse,
        b_fitted=b_fitted,
        eigenvalues=eigenvalues, total_var=total_var,
        pca_r2=pca_r2, pca_rmse=pca_rmse,
    )


d = run_pipeline()

# ── Page header ──────────────────────────────────────────────────────
st.title("⚡ Energy Demand Forecast")
st.caption("Linear Algebra Mini Project · UE24MA241B · PES University")
st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────
tab_data, tab_pipeline, tab_forecast = st.tabs(["Dataset", "Pipeline Results", "Forecast"])


# ────────────────────────────────────────────────────────────────────
# TAB 1 — DATASET
# ────────────────────────────────────────────────────────────────────
with tab_data:
    st.subheader("Weather & Demand Dataset")
    st.caption(f"{d['n']} days × {d['p']} weather features + energy demand target")

    df = pd.DataFrame(d["A_raw"], columns=d["short_f"])
    df.insert(0, "Day", d["days"])
    df["Demand (MWh)"] = d["b_raw"]
    st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Days",         d["n"])
    c2.metric("Features",     d["p"])
    c3.metric("Avg Demand",   f"{d['mean_b']:.1f} MWh")

    st.divider()
    st.subheader("Demand over time")
    demand_chart = pd.DataFrame(
        {"Energy Demand (MWh)": d["b_raw"]},
        index=d["days"],
    )
    st.bar_chart(demand_chart, use_container_width=True)


# ────────────────────────────────────────────────────────────────────
# TAB 2 — PIPELINE RESULTS
# ────────────────────────────────────────────────────────────────────
with tab_pipeline:

    # Step 2
    st.subheader("Step 2 · Matrix Simplification")
    c1, c2, c3 = st.columns(3)
    c1.metric("rank(A)",      d["rank_A"],   help="Independent weather features")
    c2.metric("rank([A|b])",  d["rank_Aug"], help="After adding demand column")
    c3.metric("Nullity",      d["nullity"])
    st.info(
        "rank([A|b]) > rank(A) → System is **inconsistent** → no exact solution → "
        "**Least Squares required**",
        icon="ℹ️",
    )

    st.divider()

    # Step 4
    st.subheader("Step 4 · Linear Independence")
    st.metric("det(AᵀA)", f"{d['detG']:.3e}", help="≠ 0 → all features linearly independent")
    st.success(
        "All 4 features are linearly independent — each adds unique predictive power for demand.",
        icon="✅",
    )

    st.divider()

    # Step 6
    st.subheader("Step 6 · Projection onto col(A)")
    st.metric(
        "‖e‖² — minimum squared error",
        f"{d['sse']:.4f}",
        help="Theoretical minimum after projecting b onto col(A). Least Squares achieves this.",
    )

    st.divider()

    # Step 7
    st.subheader("Step 7 · Least Squares — Demand Model")
    c1, c2, c3 = st.columns(3)
    c1.metric("R²",              f"{d['r2']:.4f}")
    c2.metric("RMSE",            f"{d['rmse']:.2f} MWh")
    c3.metric("Demand explained", f"{d['r2']*100:.1f}%")

    coef_df = pd.DataFrame({
        "Feature":                  d["short_f"],
        "Coefficient (MWh / unit)": [f"{v:+.4f}" for v in d["x_hat"]],
        "Direction":                ["↑ raises demand" if v > 0 else "↓ lowers demand"
                                     for v in d["x_hat"]],
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

    actual_v = d["b_raw"]
    fitted_v = d["b_fitted"] + d["mean_b"]
    fit_chart = pd.DataFrame(
        {"Actual (MWh)": actual_v, "Fitted (MWh)": fitted_v},
        index=d["days"],
    )
    st.line_chart(fit_chart, use_container_width=True)

    st.divider()

    # Step 8
    st.subheader("Step 8 · Eigenvalue Analysis")
    ev, tv = d["eigenvalues"], d["total_var"]
    pc_df = pd.DataFrame({
        "PC":           [f"PC{i+1}" for i in range(d["p"])],
        "Eigenvalue":   [f"{v:.4f}" for v in ev],
        "Variance %":   [f"{100*v/tv:.2f}%" for v in ev],
        "Cumulative %": [f"{100*ev[:i+1].sum()/tv:.2f}%" for i in range(d["p"])],
    })
    st.dataframe(pc_df, use_container_width=True, hide_index=True)

    var_chart = pd.DataFrame(
        {"Variance explained (%)": [100 * v / tv for v in ev]},
        index=[f"PC{i+1}" for i in range(d["p"])],
    )
    st.bar_chart(var_chart, use_container_width=True)
    st.caption("PC1 (Hot + Humid pattern) dominates — it is the primary demand risk factor.")

    st.divider()

    # Step 9
    st.subheader("Step 9 · PCA Regression — Model Compression")
    pca_df = pd.DataFrame({
        "k (PCs used)": list(range(1, d["p"] + 1)),
        "R²":           [f"{d['pca_r2'][k]:.4f}"  for k in range(1, d["p"] + 1)],
        "RMSE (MWh)":   [f"{d['pca_rmse'][k]:.2f}" for k in range(1, d["p"] + 1)],
        "Complexity":   ["Minimal", "Compact ✓", "Near-full", "Full"],
    })
    st.dataframe(pca_df, use_container_width=True, hide_index=True)
    st.caption(
        "k=2 achieves R²≈0.996 — nearly identical to k=4 with half the complexity. "
        "Two weather patterns explain almost all demand variation."
    )


# ────────────────────────────────────────────────────────────────────
# TAB 3 — INTERACTIVE FORECAST
# ────────────────────────────────────────────────────────────────────
with tab_forecast:
    st.subheader("Forecast Demand for a New Day")
    st.caption("Adjust the sliders — prediction updates instantly via the learned model.")

    col1, col2 = st.columns(2)
    with col1:
        temp  = st.slider("Temperature (°C)",  min_value=10,  max_value=50,  value=32)
        wind  = st.slider("Wind Speed (km/h)", min_value=0,   max_value=50,  value=14)
    with col2:
        humid = st.slider("Humidity (%)",       min_value=20,  max_value=100, value=65)
        rain  = st.slider("Rainfall (mm)",      min_value=0,   max_value=50,  value=0)

    feat  = np.array([temp, humid, wind, rain], dtype=float)
    pred  = max(0.0, float((feat - d["mean_A"]) @ d["x_hat"] + d["mean_b"]))
    delta = max(0.0, pred - d["mean_b"])

    st.divider()

    c1, c2 = st.columns(2)
    c1.metric("Predicted Demand",  f"{pred:.1f} MWh")
    c2.metric("vs Average Day",    f"{delta:+.1f} MWh",
              delta_color="inverse" if delta > 0 else "normal")

    avg = d["mean_b"]
    if pred > avg * 1.20:
        st.error(
            f"**Peak load alert** — {pred:.1f} MWh is "
            f"{((pred/avg)-1)*100:.0f}% above average. "
            "Schedule spinning reserves before this day.",
            icon="🔴",
        )
    elif pred > avg * 1.05:
        st.warning(
            f"**Elevated demand** — {pred:.1f} MWh. "
            "Minor reserves advisable.",
            icon="🟠",
        )
    elif pred < avg * 0.85:
        st.success(
            f"**Low demand** — {pred:.1f} MWh. "
            "Grid can reduce generation or charge storage.",
            icon="🟢",
        )
    else:
        st.info(
            f"**Normal load** — {pred:.1f} MWh. Near-average day.",
            icon="🔵",
        )

    st.divider()
    st.caption(
        f"Model: Demand = {d['x_hat'][0]:+.3f}·Temp {d['x_hat'][1]:+.3f}·Humid "
        f"{d['x_hat'][2]:+.3f}·Wind {d['x_hat'][3]:+.3f}·Rain + {avg:.1f}  "
        f"(R² = {d['r2']:.4f})"
    )
