
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------
# CONFIGURATION
# --------------------------------

DATASET_FILE = "diffuser_dataset.csv"
MODEL_FOLDER = "models"

TARGETS = ["V2_m_s", "D2_m"]

MODEL_NAMES = [
    "Decision_Tree",
    "Random_Forest",
    "ANN"
]

os.makedirs("evaluation_plots", exist_ok=True)


# --------------------------------
# LOAD DATASET
# --------------------------------

df = pd.read_csv(DATASET_FILE)

FEATURES = [
    "P1_bar",
    "T1_C",
    "V1_m_s",
    "P2_bar",
    "Mass_Flow_Rate_kg_s"
]

X = df[FEATURES]

# Repeat exactly the same split used during training
X_train, X_test, indices_train, indices_test = train_test_split(
    X,
    df.index,
    test_size=0.20,
    random_state=42
)

print("TEST DATASET SAMPLES:", len(X_test))


# --------------------------------
# EVALUATE MODELS
# --------------------------------

metrics = []
prediction_data = df.loc[indices_test, FEATURES].copy()

for target in TARGETS:

    print("\nEvaluating output:", target)

    y_test = df.loc[indices_test, target]

    # Store predictions from each model
    predictions = {}

    for model_name in MODEL_NAMES:

        model_path = os.path.join(
            MODEL_FOLDER,
            f"{model_name}_{target}.pkl"
        )

        model = joblib.load(model_path)

        y_pred = model.predict(X_test)

        predictions[model_name] = y_pred

        # Evaluation metrics
        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )

        r2 = r2_score(y_test, y_pred)

        metrics.append({
            "Output": target,
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2_Score": r2
        })

        print("\nModel:", model_name)
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2 Score:", r2)

        prediction_data[f"{target}_Predicted_{model_name}"] = y_pred

    # Store actual values
    prediction_data[f"{target}_Actual"] = y_test.values

    # --------------------------------
    # ACTUAL VS PREDICTED GRAPHS
    # --------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    actual_min = min(
        y_test.min(),
        min(np.min(p) for p in predictions.values())
    )

    actual_max = max(
        y_test.max(),
        max(np.max(p) for p in predictions.values())
    )

    for ax, model_name in zip(axes, MODEL_NAMES):

        y_pred = predictions[model_name]

        ax.scatter(
            y_test,
            y_pred,
            alpha=0.65
        )

        ax.plot(
            [actual_min, actual_max],
            [actual_min, actual_max],
            linestyle="--"
        )

        ax.set_title(model_name)
        ax.set_xlabel("Actual Values")
        ax.set_ylabel("Predicted Values")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Actual vs Predicted - {target}"
    )

    plt.tight_layout()

    plt.savefig(
        f"evaluation_plots/actual_vs_predicted_{target}.png",
        dpi=300
    )

    plt.close()

    # --------------------------------
    # RESIDUAL PLOTS
    # --------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    for ax, model_name in zip(axes, MODEL_NAMES):

        y_pred = predictions[model_name]
        residuals = y_test.values - y_pred

        ax.scatter(
            y_pred,
            residuals,
            alpha=0.65
        )

        ax.axhline(
            y=0,
            linestyle="--"
        )

        ax.set_title(model_name)
        ax.set_xlabel("Predicted Values")
        ax.set_ylabel("Residuals")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Residual Analysis - {target}"
    )

    plt.tight_layout()

    plt.savefig(
        f"evaluation_plots/residuals_{target}.png",
        dpi=300
    )

    plt.close()


# --------------------------------
# SAVE EVALUATION RESULTS
# --------------------------------

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    "evaluation_results.csv",
    index=False
)

prediction_data.to_csv(
    "test_predictions.csv",
    index=False
)


# --------------------------------
# DISPLAY FINAL COMPARISON
# --------------------------------

print("\n================================")
print("MODEL EVALUATION COMPLETED")
print("================================")

print(metrics_df.to_string(index=False))

print("\nFiles generated:")
print("1. evaluation_results.csv")
print("2. test_predictions.csv")
print("3. Graphs inside evaluation_plots folder")
