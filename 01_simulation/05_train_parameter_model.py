import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def train_hybrid_parameter_model():
    """
    Analyzes affine transformation parameters to construct a predictive hybrid
    parameter model. Fits second-degree polynomials to relate dynamic parameters
    (h1, h3, v3) directly to the vertical angle (zenith distance) of the TS.
    """
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    print("Loading data...")
    df_affine = pd.read_csv('data/affine_parameters_over_time.csv')
    df_ms60 = pd.read_csv('data/simulated_ms60_measurements.csv')

    df_merged = pd.merge(df_affine, df_ms60, on='t', how='inner')
    V_angles = df_merged['V_deg'].values

    models = {}
    degree = 2

    print("\nCalculating 1D polynomials (dependent only on V)...")
    for param in ['h1', 'h3', 'v3']:
        models[param] = np.polyfit(V_angles, df_merged[param].values, degree)

    for param in ['h2', 'v1', 'v2']:
        models[param] = [0.0, 0.0, df_merged[param].mean()]

    def plot_poly(param_name, title, y_label):
        plt.figure(figsize=(8, 6))
        plt.scatter(V_angles, df_merged[param_name].values, label=f'True {param_name} values', color='gray', alpha=0.5, s=15)

        p = np.poly1d(models[param_name])
        sort_idx = np.argsort(V_angles)
        plt.plot(V_angles[sort_idx], p(V_angles[sort_idx]), label='Polynomial Fit (only V)', color='red', linewidth=2)

        plt.title(title)
        plt.xlabel('Vertical Angle V [Degrees]')
        plt.ylabel(y_label)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plot_path = f'plots/05_{param_name}_model_fit.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"-> Fit plot saved: {plot_path}")

    plot_poly('h1', 'Dependency of parameter h1 on vertical angle V', 'Parameter h1 [Gon / px]')
    plot_poly('h3', 'Dependency of offset h3 on vertical angle V', 'Offset h3 [Gon]')
    plot_poly('v3', 'Dependency of offset v3 on vertical angle V', 'Offset v3 [Gon]')

    df_models = pd.DataFrame(models, index=[f'V^{degree}', f'V^{degree - 1}', 'Constant'])
    csv_path = 'models/hybrid_parameter_model.csv'
    df_models.to_csv(csv_path)

    print(f"\nModel matrix successfully saved at '{csv_path}'")
    print(df_models)

if __name__ == "__main__":
    train_hybrid_parameter_model()