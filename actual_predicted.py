
import numpy as np
import pandas as pd
import joblib

from CoolProp.CoolProp import PropsSI


# --------------------------------
# CONFIGURATION
# --------------------------------

FLUID = "IF97::Water"

FEATURES = [
    "P1_bar",
    "T1_C",
    "V1_m_s",
    "P2_bar",
    "Mass_Flow_Rate_kg_s"
]

MODELS = [
    "Decision_Tree",
    "Random_Forest",
    "ANN"
]

TARGETS = ["V2_m_s", "D2_m"]


# --------------------------------
# GET USER INPUTS
# --------------------------------

print("\n===== DIFFUSER INPUT PARAMETERS =====\n")

P1_bar = float(input("Enter inlet pressure (bar): "))
T1_C = float(input("Enter inlet temperature (C): "))
V1 = float(input("Enter inlet velocity (m/s): "))
P2_bar = float(input("Enter outlet pressure (bar): "))
mdot = float(input("Enter mass flow rate (kg/s): "))


# --------------------------------
# VALIDATE INPUTS
# --------------------------------

if not (10 <= P1_bar <= 20):
    raise ValueError("Inlet pressure must be between 10 and 20 bar.")

if not (230 <= T1_C <= 400):
    raise ValueError("Inlet temperature must be between 230 and 400 C.")

if not (100 <= V1 <= 300):
    raise ValueError("Inlet velocity must be between 100 and 300 m/s.")

if not (0.5 <= mdot <= 5):
    raise ValueError("Mass flow rate must be between 0.5 and 5 kg/s.")

if not (P1_bar < P2_bar <= 25):
    raise ValueError("Outlet pressure must be greater than inlet pressure and at most 25 bar.")


# --------------------------------
# ACTUAL THERMODYNAMIC CALCULATION
# --------------------------------

P1 = P1_bar * 1e5
P2 = P2_bar * 1e5
T1 = T1_C + 273.15

try:

    # Inlet properties
    h1 = PropsSI("H", "P", P1, "T", T1, FLUID)
    s1 = PropsSI("S", "P", P1, "T", T1, FLUID)
    rho1 = PropsSI("D", "P", P1, "T", T1, FLUID)

    # Outlet properties: isentropic assumption
    h2 = PropsSI("H", "P", P2, "S", s1, FLUID)
    T2 = PropsSI("T", "P", P2, "S", s1, FLUID)
    rho2 = PropsSI("D", "P", P2, "S", s1, FLUID)

    # Ensure outlet remains superheated
    T_sat = PropsSI("T", "P", P2, "Q", 0, FLUID)

    if T2 <= T_sat + 0.1:
        raise ValueError("Outlet state is not in the superheated region.")

    # Steady-flow energy equation
    V2_squared = V1**2 - 2 * (h2 - h1)

    if V2_squared <= 0:
        raise ValueError(
            "Physically infeasible conditions: "
            "insufficient inlet kinetic energy for this pressure rise."
        )

    V2_actual = np.sqrt(V2_squared)

    # Continuity equation
    A2_actual = mdot / (rho2 * V2_actual)

    D2_actual = np.sqrt(4 * A2_actual / np.pi)

except ValueError:
    raise

except Exception as error:
    raise ValueError(
        f"Could not calculate the thermodynamic state: {error}"
    )


# --------------------------------
# PREPARE INPUT FOR ML MODELS
# --------------------------------

input_data = pd.DataFrame(
    [[P1_bar, T1_C, V1, P2_bar, mdot]],
    columns=FEATURES
)


# --------------------------------
# DISPLAY ACTUAL VALUES
# --------------------------------

actual_values = {
    "V2_m_s": V2_actual,
    "D2_m": D2_actual
}

print("\n===== ACTUAL DIFFUSER OUTPUTS =====")

print(f"Outlet temperature : {T2 - 273.15:.4f} C")
print(f"Outlet density     : {rho2:.4f} kg/m3")
print(f"Outlet velocity    : {V2_actual:.4f} m/s")
print(f"Outlet area        : {A2_actual:.6f} m2")
print(f"Outlet diameter    : {D2_actual:.6f} m")


# --------------------------------
# PREDICTION AND COMPARISON
# --------------------------------

results = []

for target in TARGETS:

    actual = actual_values[target]

    print(f"\n===== {target} COMPARISON =====")

    for model_name in MODELS:

        model_path = f"models/{model_name}_{target}.pkl"

        model = joblib.load(model_path)

        predicted = float(model.predict(input_data)[0])

        absolute_error = abs(actual - predicted)

        percentage_error = (
            absolute_error / abs(actual) * 100
            if actual != 0 else float("nan")
        )

        results.append({
            "Output": target,
            "Model": model_name,
            "Actual": actual,
            "Predicted": predicted,
            "Absolute_Error": absolute_error,
            "Percentage_Error": percentage_error
        })

        print(f"\nModel: {model_name}")
        print(f"Actual value     : {actual:.6f}")
        print(f"Predicted value  : {predicted:.6f}")
        print(f"Absolute error   : {absolute_error:.6f}")
        print(f"Percentage error : {percentage_error:.4f}%")


# --------------------------------
# SAVE COMPARISON
# --------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "prediction_comparison.csv",
    index=False
)

print("\n================================")
print("PREDICTION COMPARISON COMPLETED")
print("================================")

print("\nResults saved to prediction_comparison.csv")
