
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------
# LOAD DATASET
# --------------------------------

df = pd.read_csv("diffuser_dataset.csv")

# Five input parameters
X = df[
    [
        "P1_bar",
        "T1_C",
        "V1_m_s",
        "P2_bar",
        "Mass_Flow_Rate_kg_s"
    ]
]

# Two outputs to predict
targets = ["V2_m_s", "D2_m"]

# Create models folder
os.makedirs("models", exist_ok=True)


# --------------------------------
# SPLIT DATASET
# --------------------------------

X_train, X_test, indices_train, indices_test = train_test_split(
    X,
    df.index,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------
# DEFINE ML MODELS
# --------------------------------

def create_models():

    return {
        "Decision_Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random_Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "ANN": TransformedTargetRegressor(
            regressor=Pipeline([
                ("scaler", StandardScaler()),
                ("ann", MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    max_iter=2000,
                    early_stopping=True,
                    random_state=42
                ))
            ]),
            transformer=StandardScaler()
        )
    }


# --------------------------------
# TRAIN AND EVALUATE
# --------------------------------

results = []

for target in targets:

    print("\nTraining models for:", target)

    y = df[target]

    y_train = y.loc[indices_train]
    y_test = y.loc[indices_test]

    models = create_models()

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(
            y_test, predictions
        ) ** 0.5
        r2 = r2_score(y_test, predictions)

        # Save trained model
        filename = f"models/{model_name}_{target}.pkl"
        joblib.dump(model, filename)

        results.append({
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


# --------------------------------
# SAVE COMPARISON RESULTS
# --------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "model_comparison.csv",
    index=False
)

print("\n--------------------------------")
print("MODEL TRAINING COMPLETED")
print("--------------------------------")

print(results_df.to_string(index=False))

print("\nModels saved inside the models folder.")
print("Comparison saved as model_comparison.csv")
