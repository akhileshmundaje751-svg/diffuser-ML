
import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

# --------------------------------
# DIFFUSER DATASET CONFIGURATION
# --------------------------------

FLUID = "IF97::Water"

NUMBER_OF_SAMPLES = 5000
RANDOM_SEED = 42

P1_MIN = 10       # bar
P1_MAX = 20       # bar

P2_MAX = 25       # bar

T1_MIN = 230      # Celsius
T1_MAX = 400      # Celsius

V1_MIN = 100      # m/s
V1_MAX = 300      # m/s

MDOT_MIN = 0.5    # kg/s
MDOT_MAX = 5.0    # kg/s

rng = np.random.default_rng(RANDOM_SEED)


# --------------------------------
# FIND MAXIMUM FEASIBLE OUTLET PRESSURE
# --------------------------------

def is_feasible(P2_bar, P1, h1, s1, V1):

    try:
        P2 = P2_bar * 1e5

        h2 = PropsSI("H", "P", P2, "S", s1, FLUID)
        T2 = PropsSI("T", "P", P2, "S", s1, FLUID)

        T_sat = PropsSI("T", "P", P2, "Q", 0, FLUID)

        # Require superheated steam at outlet
        if T2 <= T_sat + 0.1:
            return False

        delta_h = h2 - h1

        # Steady-flow energy equation
        V2_squared = V1**2 - 2 * delta_h

        return V2_squared > 0

    except Exception:
        return False


def find_max_pressure(P1, h1, s1, V1):

    if is_feasible(P2_MAX, P1, h1, s1, V1):
        return P2_MAX

    low = P1
    high = P2_MAX

    for _ in range(60):

        mid = (low + high) / 2

        if is_feasible(mid, P1, h1, s1, V1):
            low = mid
        else:
            high = mid

    return low


# --------------------------------
# GENERATE DATASET
# --------------------------------

data = []
attempts = 0
MAX_ATTEMPTS = 500000

while len(data) < NUMBER_OF_SAMPLES and attempts < MAX_ATTEMPTS:

    attempts += 1

    try:
        # Randomly generate inlet conditions
        P1_bar = rng.uniform(P1_MIN, P1_MAX)
        T1_C = rng.uniform(T1_MIN, T1_MAX)
        V1 = rng.uniform(V1_MIN, V1_MAX)
        mdot = rng.uniform(MDOT_MIN, MDOT_MAX)

        P1 = P1_bar * 1e5
        T1 = T1_C + 273.15

        # Inlet thermodynamic properties
        h1 = PropsSI("H", "P", P1, "T", T1, FLUID)
        s1 = PropsSI("S", "P", P1, "T", T1, FLUID)
        rho1 = PropsSI("D", "P", P1, "T", T1, FLUID)

        # Find maximum feasible outlet pressure
        P2_feasible_max = find_max_pressure(
            P1_bar, h1, s1, V1
        )

        # Require a meaningful pressure rise
        if P2_feasible_max <= P1_bar + 0.02:
            continue

        # Randomly choose outlet pressure within feasible range
        fraction = rng.uniform(0.05, 0.85)

        P2_bar = P1_bar + fraction * (
            P2_feasible_max - P1_bar
        )

        P2 = P2_bar * 1e5

        # Outlet thermodynamic properties
        h2 = PropsSI("H", "P", P2, "S", s1, FLUID)
        T2 = PropsSI("T", "P", P2, "S", s1, FLUID)
        rho2 = PropsSI("D", "P", P2, "S", s1, FLUID)

        # Steady-flow energy equation
        V2_squared = V1**2 - 2 * (h2 - h1)

        if V2_squared <= 0:
            continue

        V2 = np.sqrt(V2_squared)

        # Continuity equation
        A1 = mdot / (rho1 * V1)
        A2 = mdot / (rho2 * V2)

        D1 = np.sqrt(4 * A1 / np.pi)
        D2 = np.sqrt(4 * A2 / np.pi)

        # Final diffuser checks
        if P2 <= P1:
            continue

        if V2 >= V1:
            continue

        # Store input and output values
        data.append({

            "P1_bar": P1_bar,
            "T1_C": T1_C,
            "V1_m_s": V1,
            "P2_bar": P2_bar,
            "Mass_Flow_Rate_kg_s": mdot,

            "T2_C": T2 - 273.15,
            "h2_kJ_kg": h2 / 1000,
            "rho2_kg_m3": rho2,
            "V2_m_s": V2,

            "A1_m2": A1,
            "A2_m2": A2,

            "D1_m": D1,
            "D2_m": D2
        })

    except Exception:
        continue


# --------------------------------
# SAVE DATASET
# --------------------------------

if len(data) < NUMBER_OF_SAMPLES:

    raise RuntimeError(
        f"Only generated {len(data)} valid samples. "
        "Try increasing MAX_ATTEMPTS or review the ranges."
    )
df = pd.DataFrame(data)

df.to_csv("diffuser_dataset.csv", index=False)

print("DIFFUSER DATASET GENERATED SUCCESSFULLY")
print("---------------------------------------")
print("Total valid samples:", len(df))
print("Total attempts:", attempts)
print("Dataset saved as: diffuser_dataset.csv")
print()
print(df.head())
