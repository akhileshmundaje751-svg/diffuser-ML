
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from CoolProp.CoolProp import PropsSI


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Diffuser ML Analyzer",
    page_icon="⚙️",
    layout="wide"
)

FLUID = "IF97::Water"

FEATURES = [
    "P1_bar",
    "T1_C",
    "V1_m_s",
    "P2_bar",
    "Mass_Flow_Rate_kg_s"
]

# Random Forest removed
MODELS = [
    "Decision_Tree",
    "ANN"
]

MODEL_LABELS = {
    "Decision_Tree": "Decision Tree",
    "ANN": "Artificial Neural Network"
}

TARGETS = ["V2_m_s", "D2_m"]

UNITS = {
    "V2_m_s": "m/s",
    "D2_m": "m"
}


# ==========================================
# LOAD SAVED FILES
# ==========================================

@st.cache_resource
def load_models():

    loaded = {}

    for target in TARGETS:
        for model_name in MODELS:

            path = f"models/{model_name}_{target}.pkl"

            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing model file: {path}"
                )

            loaded[(model_name, target)] = joblib.load(path)

    return loaded


@st.cache_data
def load_dataset():
    return pd.read_csv("diffuser_dataset.csv")


@st.cache_data
def load_evaluation():

    evaluation_df = pd.read_csv("model_comparison.csv")

    # Keep only Decision Tree and ANN
    evaluation_df = evaluation_df[
        evaluation_df["Model"].isin(MODELS)
    ].copy()

    return evaluation_df


# ==========================================
# THERMODYNAMIC CALCULATION
# ==========================================

def calculate_actual(P1_bar, T1_C, V1, P2_bar, mdot):

    P1 = P1_bar * 1e5
    P2 = P2_bar * 1e5
    T1 = T1_C + 273.15

    h1 = PropsSI("H", "P", P1, "T", T1, FLUID)
    s1 = PropsSI("S", "P", P1, "T", T1, FLUID)
    rho1 = PropsSI("D", "P", P1, "T", T1, FLUID)

    h2 = PropsSI("H", "P", P2, "S", s1, FLUID)
    T2 = PropsSI("T", "P", P2, "S", s1, FLUID)
    rho2 = PropsSI("D", "P", P2, "S", s1, FLUID)

    T_sat = PropsSI("T", "P", P2, "Q", 0, FLUID)

    if T2 <= T_sat + 0.1:
        raise ValueError(
            "Outlet state is not superheated."
        )

    V2_squared = V1**2 - 2 * (h2 - h1)

    if V2_squared <= 0:
        raise ValueError(
            "Insufficient inlet kinetic energy for this pressure rise."
        )

    V2 = np.sqrt(V2_squared)

    A1 = mdot / (rho1 * V1)
    A2 = mdot / (rho2 * V2)

    D1 = np.sqrt(4 * A1 / np.pi)
    D2 = np.sqrt(4 * A2 / np.pi)

    return {
        "T2_C": T2 - 273.15,
        "rho2": rho2,
        "V2_m_s": V2,
        "A1": A1,
        "A2": A2,
        "D1": D1,
        "D2_m": D2
    }


# ==========================================
# HEADER
# ==========================================

st.title("⚙️ Diffuser ML Analyzer")

st.markdown(
    "### Thermodynamic Simulation and Machine Learning Dashboard"
)

st.caption(
    "Water/steam diffuser | CoolProp | "
    "Decision Tree | ANN"
)

st.divider()


# ==========================================
# SIDEBAR INPUTS
# ==========================================

st.sidebar.header("Operating Conditions")

st.sidebar.write(
    "Enter the diffuser inlet and outlet parameters."
)

P1 = st.sidebar.number_input(
    "Inlet Pressure (bar)",
    min_value=10.0,
    max_value=20.0,
    value=15.0,
    step=0.1
)

T1 = st.sidebar.number_input(
    "Inlet Temperature (°C)",
    min_value=230.0,
    max_value=400.0,
    value=300.0,
    step=1.0
)

V1 = st.sidebar.number_input(
    "Inlet Velocity (m/s)",
    min_value=100.0,
    max_value=300.0,
    value=200.0,
    step=1.0
)

P2 = st.sidebar.number_input(
    "Outlet Pressure (bar)",
    min_value=10.01,
    max_value=25.0,
    value=15.1,
    step=0.1
)

mdot = st.sidebar.number_input(
    "Mass Flow Rate (kg/s)",
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.1
)

calculate_button = st.sidebar.button(
    "Calculate Performance",
    type="primary",
    use_container_width=True
)


# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "Diffuser Calculator",
    "Model Evaluation",
    "Dataset Overview"
])


# ==========================================
# TAB 1: CALCULATOR
# ==========================================

with tab1:

    st.subheader("Diffuser Performance Analysis")

    st.write(
        "Enter operating conditions in the sidebar "
        "and calculate the diffuser performance."
    )

    if calculate_button:

        try:

            if P2 <= P1:
                raise ValueError(
                    "Outlet pressure must be greater than inlet pressure."
                )

            actual = calculate_actual(
                P1, T1, V1, P2, mdot
            )

            models = load_models()

            input_data = pd.DataFrame(
                [[P1, T1, V1, P2, mdot]],
                columns=FEATURES
            )

            st.success(
                "Thermodynamic calculation completed successfully."
            )

            st.subheader("Actual Thermodynamic Outputs")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Outlet Velocity",
                f"{actual['V2_m_s']:.4f} m/s"
            )

            c2.metric(
                "Outlet Diameter",
                f"{actual['D2_m']:.6f} m"
            )

            c3.metric(
                "Outlet Temperature",
                f"{actual['T2_C']:.2f} °C"
            )

            c4, c5, c6 = st.columns(3)

            c4.metric(
                "Outlet Density",
                f"{actual['rho2']:.3f} kg/m³"
            )

            c5.metric(
                "Outlet Area",
                f"{actual['A2']:.6f} m²"
            )

            c6.metric(
                "Inlet Area",
                f"{actual['A1']:.6f} m²"
            )

            st.divider()

            # ==================================
            # ML PREDICTIONS
            # ==================================

            st.subheader("Machine Learning Predictions")

            results = []

            for target in TARGETS:

                actual_value = actual[target]

                for model_name in MODELS:

                    model = models[(model_name, target)]

                    predicted = float(
                        model.predict(input_data)[0]
                    )

                    error = abs(
                        actual_value - predicted
                    )

                    percentage_error = (
                        error / abs(actual_value) * 100
                        if actual_value != 0 else np.nan
                    )

                    results.append({
                        "Output": target,
                        "Model": MODEL_LABELS[model_name],
                        "Actual": actual_value,
                        "Predicted": predicted,
                        "Absolute Error": error,
                        "Percentage Error (%)": percentage_error
                    })

            results_df = pd.DataFrame(results)

            for target, output_title in [
                ("V2_m_s", "Outlet Velocity Comparison"),
                ("D2_m", "Outlet Diameter Comparison")
            ]:

                st.markdown(f"#### {output_title}")

                display_df = results_df[
                    results_df["Output"] == target
                ].copy()

                display_df = display_df.drop(
                    columns=["Output"]
                )

                st.dataframe(
                    display_df.style.format({
                        "Actual": "{:.6f}",
                        "Predicted": "{:.6f}",
                        "Absolute Error": "{:.6f}",
                        "Percentage Error (%)": "{:.4f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            st.divider()

            # ==================================
            # ACTUAL VS PREDICTED CHARTS
            # ==================================

            st.subheader("Actual vs Predicted")

            st.write(
                "Compare the Decision Tree and ANN predictions "
                "against the thermodynamic reference values."
            )

            velocity_chart = pd.DataFrame({
                "Actual": [actual["V2_m_s"]],
                "Decision Tree": [
                    results_df.query(
                        "Output == 'V2_m_s' and Model == 'Decision Tree'"
                    )["Predicted"].iloc[0]
                ],
                "ANN": [
                    results_df.query(
                        "Output == 'V2_m_s' and Model == 'Artificial Neural Network'"
                    )["Predicted"].iloc[0]
                ]
            }, index=["Outlet Velocity"])

            st.markdown("#### Outlet Velocity")

            st.bar_chart(velocity_chart.T)

            diameter_chart = pd.DataFrame({
                "Actual": [actual["D2_m"]],
                "Decision Tree": [
                    results_df.query(
                        "Output == 'D2_m' and Model == 'Decision Tree'"
                    )["Predicted"].iloc[0]
                ],
                "ANN": [
                    results_df.query(
                        "Output == 'D2_m' and Model == 'Artificial Neural Network'"
                    )["Predicted"].iloc[0]
                ]
            }, index=["Outlet Diameter"])

            st.markdown("#### Outlet Diameter")

            st.bar_chart(diameter_chart.T)

            # ==================================
            # DOWNLOAD REPORT
            # ==================================

            csv = results_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Prediction Report",
                data=csv,
                file_name="diffuser_prediction_report.csv",
                mime="text/csv"
            )

            st.caption(
                "Actual values are calculated using the idealized "
                "isentropic diffuser model. They are not experimental measurements."
            )

        except Exception as error:

            st.error(f"Calculation error: {error}")

    else:

        st.info(
            "Enter your operating conditions in the sidebar "
            "and click Calculate Performance."
        )


# ==========================================
# TAB 2: MODEL EVALUATION
# ==========================================

with tab2:

    st.subheader("Machine Learning Model Evaluation")

    try:

        evaluation_df = load_evaluation()

        if evaluation_df.empty:
            st.warning(
                "No Decision Tree or ANN evaluation records were found."
            )
        else:

            st.dataframe(
                evaluation_df.style.format({
                    "MAE": "{:.6f}",
                    "RMSE": "{:.6f}",
                    "R2_Score": "{:.6f}"
                }),
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Actual vs Predicted Graphs")

        graph_files = [
            ("evaluation_plots/actual_vs_predicted_V2_m_s.png",
             "Outlet Velocity"),
            ("evaluation_plots/actual_vs_predicted_D2_m.png",
             "Outlet Diameter")
        ]

        for graph_path, graph_title in graph_files:

            if os.path.exists(graph_path):

                st.markdown(f"#### {graph_title}")

                st.image(
                    graph_path,
                    use_container_width=True
                )
            else:
                st.warning(
                    f"Graph not found: {graph_path}"
                )

        st.divider()

        st.subheader("Residual Analysis")

        residual_files = [
            ("evaluation_plots/residuals_V2_m_s.png",
             "Outlet Velocity Residuals"),
            ("evaluation_plots/residuals_D2_m.png",
             "Outlet Diameter Residuals")
        ]

        for graph_path, graph_title in residual_files:

            if os.path.exists(graph_path):

                st.markdown(f"#### {graph_title}")

                st.image(
                    graph_path,
                    use_container_width=True
                )
            else:
                st.warning(
                    f"Graph not found: {graph_path}"
                )

    except Exception as error:

        st.error(
            f"Could not load evaluation results: {error}"
        )


# ==========================================
# TAB 3: DATASET OVERVIEW
# ==========================================

with tab3:

    st.subheader("Training Dataset Overview")

    try:

        dataset = load_dataset()

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Samples",
            f"{len(dataset):,}"
        )

        c2.metric(
            "Total Parameters",
            len(dataset.columns)
        )

        st.markdown("#### Dataset Preview")

        st.dataframe(
            dataset.head(20),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Statistical Summary")

        st.dataframe(
            dataset.describe().T,
            use_container_width=True
        )

        st.download_button(
            "Download Training Dataset",
            data=dataset.to_csv(index=False).encode("utf-8"),
            file_name="diffuser_dataset.csv",
            mime="text/csv"
        )

    except Exception as error:

        st.error(
            f"Could not load dataset: {error}"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Diffuser ML Analyzer | "
    "Thermodynamic calculations and machine learning predictions | "
    "Academic simulation project"
)
