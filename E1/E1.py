import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.metrics as metrics
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def plot_explained_variance(input_data, component_list):
    full_pca = PCA(n_components=None)
    full_pca.fit(input_data)
    component_list_indices = np.array(component_list) - 1  # zero indexed
    explained_variances = np.cumsum(full_pca.explained_variance_ratio_)
    plt.figure(figsize=(8, 6))
    plt.plot(np.arange(1, len(explained_variances) + 1), explained_variances)
    plt.scatter(component_list, explained_variances[component_list_indices])
    for i, component in enumerate(component_list):
        plt.text(
            min(component + 0.5, 22.5),
            explained_variances[component_list_indices][i] - 0.05,
            f"{explained_variances[component_list_indices][i]:.3f}",
        )
    plt.xlabel("Number of components")
    plt.ylabel("Explained variance ratio")
    plt.title("Explained Variance vs Number of PCA Components")
    plt.legend(["Explained Variance", "Selected Components"])
    plt.grid()
    plt.savefig("results/explained_variance.pdf")
    plt.close()


def plot_results(model_name, predictions, target_real, n_components, save_dir):
    mse = metrics.mean_squared_error(target_real, predictions)
    r2 = metrics.r2_score(target_real, predictions)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"Predictions vs True Values ({model_name}, PCA: {n_components}, MSE: {mse:.3f}, R2: {r2:.3f})"
    )
    output_labels = [r"$u_{a,k-1}$", r"$u_{b,k-1}$", r"$u_{c,k-1}$"]

    for i in range(3):
        ax = axes[i]
        real_values = target_real[:, i]
        pred_values = predictions[:, i]
        ax.scatter(real_values, pred_values, alpha=0.5)
        min_val = min(min(real_values), min(pred_values))
        max_val = max(max(real_values), max(pred_values))
        buffer = 0.05 * (max_val - min_val)
        min_val -= buffer
        max_val += buffer
        ax.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Prediction")
        ax.set_title(f"Target Variable {output_labels[i]}")
        ax.set_xlabel("True Values")
        ax.set_ylabel("Predicted Values")
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_pca_{n_components}.png"))
    plt.close()


def main():
    PCA_component_list = [2, 6, 10, 23]
    perform_grid_search = True

    os.makedirs("results", exist_ok=True)
    os.makedirs("results/linear_regression", exist_ok=True)
    os.makedirs("results/random_forest", exist_ok=True)
    os.makedirs("results/mlp", exist_ok=True)
    df = pd.read_csv("Inverter Data Set.csv")
    print(df.describe())
    df = df.sample(frac=1).reset_index(drop=True)  # Shuffle the dataset
    # Last three columns are target variables
    df_input = df.iloc[:, :-3]
    df_target = df.iloc[:, -3:]

    # Split the data into training, validation, and test sets (stricly speaking the validation might not be needed here due to CV grid search)

    n_total = len(df)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)

    train_input = df_input.iloc[:n_train].values
    val_input = df_input.iloc[n_train : n_train + n_val].values
    test_input = df_input.iloc[n_train + n_val :].values

    train_target = df_target.iloc[:n_train].values
    val_target = df_target.iloc[n_train : n_train + n_val].values
    test_target = df_target.iloc[n_train + n_val :].values

    # Normalize the input variables
    train_scaler = StandardScaler()
    train_scaler.fit(train_input)
    train_input_scaled = train_scaler.transform(train_input)
    val_input_scaled = train_scaler.transform(val_input)
    test_input_scaled = train_scaler.transform(test_input)

    plot_explained_variance(train_input_scaled, PCA_component_list)

    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=50,
            max_depth=20,
            random_state=42,
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(32, 32),
            random_state=42,
            early_stopping=True,
            alpha=0.001,
            max_iter=500,
        ),
    }
    param_grids = {
        "Linear regression": {},
        "Random forest": {
            "n_estimators": [50, 100, 150],
            "max_depth": [10, 20, None],
        },
        "MLP": {
            "hidden_layer_sizes": [(32,), (32, 32, 32), (32, 32, 32, 32, 32)],
            "alpha": [0.0001, 0.001, 0.01],
        },
    }
    results = []
    best_params_log = []

    for n_components in PCA_component_list:
        component_label = "All" if n_components == 23 else str(n_components)
        if n_components == 23:
            current_train_input = train_input_scaled
            current_val_input = val_input_scaled
            current_test_input = test_input_scaled
        else:
            pca = PCA(n_components=n_components)
            pca.fit(train_input_scaled)
            current_train_input = pca.transform(train_input_scaled)
            current_val_input = pca.transform(val_input_scaled)
            current_test_input = pca.transform(test_input_scaled)

        for model_name, model in models.items():
            if perform_grid_search:
                grid_search = GridSearchCV(
                    model,
                    param_grids[model_name],
                    scoring="neg_mean_squared_error",
                    cv=3,
                    n_jobs=2,
                    verbose=2,
                )
                grid_search.fit(current_train_input, train_target)
                best_model = grid_search.best_estimator_
                current_best_params = grid_search.best_params_
                print(
                    f"Best parameters for {model_name} with PCA components {component_label}: {current_best_params}"
                )
            else:
                best_model = clone(model)
                best_model.fit(current_train_input, train_target)
                current_best_params = "Default parameters"

            best_params_log.append(
                {
                    "Model": model_name,
                    "PCA Components": component_label,
                    "Best Parameters": current_best_params,
                }
            )

            train_predictions = best_model.predict(current_train_input)
            val_predictions = best_model.predict(current_val_input)
            test_predictions = best_model.predict(current_test_input)
            plot_results(
                model_name,
                test_predictions,
                test_target,
                component_label,
                os.path.join("results", model_name.replace(" ", "_").lower()),
            )

            train_mse = metrics.mean_squared_error(train_target, train_predictions)
            train_r2 = metrics.r2_score(train_target, train_predictions)
            val_mse = metrics.mean_squared_error(val_target, val_predictions)
            val_r2 = metrics.r2_score(val_target, val_predictions)
            test_mse = metrics.mean_squared_error(test_target, test_predictions)
            test_r2 = metrics.r2_score(test_target, test_predictions)

            results.append(
                {
                    "Model": model_name,
                    "PCA Components": component_label,
                    "Train MSE": train_mse,
                    "Train R2": train_r2,
                    "Validation MSE": val_mse,
                    "Validation R2": val_r2,
                    "Test MSE": test_mse,
                    "Test R2": test_r2,
                }
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        "results/model_performance_summary.csv", index=False, float_format="%.3f"
    )

    best_params_df = pd.DataFrame(best_params_log)
    best_params_df.to_csv("results/best_model_parameters.csv", index=False)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
        }
    )

    main()
