
import numpy as np
from CoolProp.CoolProp import PropsSI


# ==========================================
# 1. CONFIGURATION
# ==========================================

FLUID = "IF97::Water"


# ==========================================
# 2. USER INPUT FUNCTION
# ==========================================

def get_input(message, unit):

    while True:
        try:
            value = float(input(f"Enter {message} ({unit}): "))

            if value <= 0:
                print("Please enter a positive value.")
                continue

            return value

        except ValueError:
            print("Invalid input. Please enter a number.")


# ==========================================
# 3. DIFFUSER CALCULATION FUNCTION
# ==========================================

def calculate_diffuser(P1_bar, T1_C, V1, P2_bar, mdot):

    # Convert inputs into SI units

    P1 = P1_bar * 100000
    P2 = P2_bar * 100000

    T1 = T1_C + 273.15

    # Check diffuser pressure condition

    if P2 <= P1:
        raise ValueError(
            "For a diffuser, exit pressure must be greater than inlet pressure."
        )

    # ======================================
    # INLET THERMODYNAMIC PROPERTIES
    # ======================================

    h1 = PropsSI("H", "P", P1, "T", T1, FLUID)

    s1 = PropsSI("S", "P", P1, "T", T1, FLUID)

    rho1 = PropsSI("D", "P", P1, "T", T1, FLUID)

    v1 = 1 / rho1

    # ======================================
    # EXIT THERMODYNAMIC PROPERTIES
    # ======================================

    # Isentropic condition: s1 = s2

    h2 = PropsSI("H", "P", P2, "S", s1, FLUID)

    T2 = PropsSI("T", "P", P2, "S", s1, FLUID)

    rho2 = PropsSI("D", "P", P2, "S", s1, FLUID)

    s2 = s1

    v2 = 1 / rho2

    # ======================================
    # STEADY FLOW ENERGY EQUATION
    # ======================================

    V2_squared = V1**2 - 2 * (h2 - h1)

    if V2_squared <= 0:
        raise ValueError(
            "Invalid operating condition. The specified pressure rise "
            "requires more energy than the inlet kinetic energy provides."
        )

    V2 = np.sqrt(V2_squared)

    # ======================================
    # CONTINUITY EQUATION
    # ======================================

    # Inlet area

    A1 = (mdot * v1) / V1

    # Exit area

    A2 = (mdot * v2) / V2

    # ======================================
    # DIAMETER CALCULATIONS
    # ======================================

    D1 = np.sqrt((4 * A1) / np.pi)

    D2 = np.sqrt((4 * A2) / np.pi)

    # ======================================
    # RETURN ALL RESULTS
    # ======================================

    results = {

        "Inlet Pressure": P1_bar,
        "Inlet Temperature": T1_C,
        "Inlet Velocity": V1,

        "Inlet Enthalpy": h1 / 1000,
        "Inlet Entropy": s1 / 1000,
        "Inlet Specific Volume": v1,
        "Inlet Density": rho1,

        "Exit Pressure": P2_bar,
        "Exit Temperature": T2 - 273.15,
        "Exit Velocity": V2,

        "Exit Enthalpy": h2 / 1000,
        "Exit Entropy": s2 / 1000,
        "Exit Specific Volume": v2,
        "Exit Density": rho2,

        "Mass Flow Rate": mdot,

        "Inlet Area": A1,
        "Exit Area": A2,

        "Inlet Diameter": D1,
        "Exit Diameter": D2

    }

    return results


# ==========================================
# 4. MAIN PROGRAM
# ==========================================

def main():

    print("\n========================================")
    print("       STEAM DIFFUSER CALCULATOR")
    print("========================================")

    print("\nENTER THE OPERATING CONDITIONS\n")

    P1 = get_input("Inlet Pressure", "bar")

    T1 = get_input("Inlet Temperature", "degree C")

    V1 = get_input("Inlet Velocity", "m/s")

    P2 = get_input("Exit Pressure", "bar")

    mdot = get_input("Mass Flow Rate", "kg/s")

    print("\nCalculating diffuser performance...")

    try:

        results = calculate_diffuser(
            P1, T1, V1, P2, mdot
        )

        print("\n========================================")
        print("          DIFFUSER RESULTS")
        print("========================================")

        print("\nINLET PARAMETERS")

        print("----------------------------------------")

        print(f"Inlet Pressure       : {results['Inlet Pressure']:.4f} bar")

        print(f"Inlet Temperature    : {results['Inlet Temperature']:.4f} °C")

        print(f"Inlet Velocity       : {results['Inlet Velocity']:.4f} m/s")

        print(f"Inlet Enthalpy       : {results['Inlet Enthalpy']:.4f} kJ/kg")

        print(f"Inlet Entropy        : {results['Inlet Entropy']:.6f} kJ/kg K")

        print(f"Inlet Specific Volume: {results['Inlet Specific Volume']:.6f} m3/kg")

        print(f"Inlet Density        : {results['Inlet Density']:.4f} kg/m3")

        print(f"Inlet Area           : {results['Inlet Area']:.6f} m2")

        print(f"Inlet Diameter       : {results['Inlet Diameter']:.6f} m")


        print("\nEXIT PARAMETERS")

        print("----------------------------------------")

        print(f"Exit Pressure        : {results['Exit Pressure']:.4f} bar")

        print(f"Exit Temperature     : {results['Exit Temperature']:.4f} °C")

        print(f"Exit Velocity        : {results['Exit Velocity']:.4f} m/s")

        print(f"Exit Enthalpy        : {results['Exit Enthalpy']:.4f} kJ/kg")

        print(f"Exit Entropy         : {results['Exit Entropy']:.6f} kJ/kg K")

        print(f"Exit Specific Volume : {results['Exit Specific Volume']:.6f} m3/kg")

        print(f"Exit Density         : {results['Exit Density']:.4f} kg/m3")

        print(f"Exit Area            : {results['Exit Area']:.6f} m2")

        print(f"Exit Diameter        : {results['Exit Diameter']:.6f} m")


        print("\nOTHER PARAMETERS")

        print("----------------------------------------")

        print(f"Mass Flow Rate       : {results['Mass Flow Rate']:.4f} kg/s")

        print("\n========================================")
        print("       CALCULATION COMPLETED")
        print("========================================")

    except Exception as error:

        print("\nCALCULATION ERROR")

        print(error)


# ==========================================
# 5. EXECUTE PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
