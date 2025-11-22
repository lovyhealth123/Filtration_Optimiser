import streamlit as st
import numpy as np
import pandas as pd
from io import BytesIO
from BTP_Major import predict_efficiency, differential_evolution, bounds, build_objective
import matplotlib.pyplot as plt

# -------------------------- UI CONFIG --------------------------

st.set_page_config(
    page_title="Filtration Optimizer",
    layout="wide",
)

st.markdown("""
<style>
    .big-font { font-size:24px !important; font-weight:600; }
    .section-title { font-size:20px !important; font-weight:600; color:#4CAF50; }
</style>
""", unsafe_allow_html=True)

# -------------------------- SIDEBAR --------------------------

st.sidebar.header("🎚 Desired Target Efficiency (%)")

targets = {}
labels = ["1um", "3um", "5um", "7um", "10um"]
default_values = [90, 95, 97, 98, 99]

for label, default in zip(labels, default_values):
    targets[label] = st.sidebar.slider(label, 5, 100, default)

st.sidebar.write("---")
run_opt = st.sidebar.button("⚡ Run Optimization")

# -------------------------- HEADER --------------------------

st.markdown("<p class='big-font'> Filtration Efficiency Optimization Tool</p>", unsafe_allow_html=True)
st.write("Use AI-driven optimization to determine ideal fiber structure for the desired filtration performance.")

# -------------------------- MAIN OUTPUT --------------------------

if run_opt:

    with st.spinner("⏳ Running Optimization... Please wait"):

        objective_fn = build_objective(targets)
        result = differential_evolution(objective_fn, bounds, maxiter=30, popsize=12, tol=1e-4)

        best_solution = result.x
        predicted = predict_efficiency(best_solution)

    st.success("🔥 Optimization Complete")

    # ------------------------ RESULTS TABLE -------------------------
    st.markdown("<p class='section-title'>🧵 Optimized Fiber Parameters</p>", unsafe_allow_html=True)

    result_df = pd.DataFrame({
        "Parameter": [
            "Average Fiber Diameter (µm)",
            "Basis Weight (g/m²)",
            "Thickness (mm)",
            "Average Pore Diameter (µm)"
        ],
        "Optimized Value": np.round(best_solution, 2)
    })

    st.table(result_df)
    # ------------------------ DOWNLOAD RESULT -------------------------

    output_df = pd.DataFrame({
        "Fiber Diameter (µm)": [best_solution[0]],
        "Basis Weight (g/m²)": [best_solution[1]],
        "Thickness (mm)": [best_solution[2]],
        "Pore Diameter (µm)": [best_solution[3]],
        "Predicted Efficiencies (1–10µm)": [list(np.round(predicted,2))]
    })

    buffer = BytesIO()
    output_df.to_excel(buffer, index=False)
    buffer.seek(0)

    st.download_button(
        label="📥 Download Result as Excel",
        data=buffer,
        file_name="optimized_filter_design.xlsx",
        mime="application/vnd.ms-excel",
    )

else:
    st.info("👈 Adjust efficiency targets on the left and click **Run Optimization**")
