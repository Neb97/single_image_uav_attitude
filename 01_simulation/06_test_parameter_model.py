import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def verify_hybrid_model():
    """
    Validates the 1D hybrid polynomial parameter model by comparing its modeled
    predictions against the true least-squares affine parameters over time.
    Calculates and visualizes the Root Mean Square Error (RMSE).
    """
    os.makedirs('plots', exist_ok=True)
    print("Loading data for verification...")

    df_affine = pd.read_csv('data/affine_parameters_over_time.csv')
    df_ms60 = pd.read_csv('data/simulated_ms60_measurements.csv')
    df_merged = pd.merge(df_affine, df_ms60, on='t', how='inner')

    t_vals = df_merged['t'].values
    V_angles = df_merged['V_deg'].values
    df_models = pd.read_csv('models/hybrid_parameter_model.csv', index_col=0)

    parameters = ['h1', 'h2', 'h3', 'v1', 'v2', 'v3']
    modeled_vals = {}
    means = {}

    for param in parameters:
        c = df_models[param]
        p = np.poly1d([c.iloc[0], c.iloc[1], c.iloc[2]])
        modeled_vals[param] = p(V_angles)
        means[param] = df_merged[param].mean()

    print("Creating centered comparison plot...")
    fig, axs = plt.subplots(3, 2, figsize=(15, 12), sharex=True, sharey=True)

    def format_subplot(ax, col_name, title_base):
        mean_val = means[col_name]
        true_centered = df_merged[col_name] - mean_val
        model_centered = modeled_vals[col_name] - mean_val

        ax.plot(t_vals, model_centered, label='1D Polynomial (V)', color='red', linewidth=2.0, zorder=1)
        ax.plot(t_vals, true_centered, label='True (Least Squares)', color='black', alpha=0.8, linestyle='--',
                linewidth=1.5, zorder=2)

        rmse = np.sqrt(np.mean((df_merged[col_name] - modeled_vals[col_name]) ** 2))
        ax.set_title(f"{title_base}\n(Mean: {mean_val:.4e} | RMSE: {rmse:.2e})")
        ax.grid(True, linestyle='--', alpha=0.7)
        if col_name == 'h1': ax.legend()

    format_subplot(axs[0, 0], 'h1', 'h1 (Dependent on V)')
    axs[0, 0].set_ylabel('Dev. from Mean [Gon / px]')
    format_subplot(axs[1, 0], 'h2', 'h2 (Constant)')
    axs[1, 0].set_ylabel('Dev. from Mean [Gon / px]')
    format_subplot(axs[2, 0], 'h3', 'h3 Offset (Dependent on V)')
    axs[2, 0].set_ylabel('Dev. from Mean [Gon]')
    axs[2, 0].set_xlabel('Time (t)')

    format_subplot(axs[0, 1], 'v1', 'v1 (Constant)')
    format_subplot(axs[1, 1], 'v2', 'v2 (Constant)')
    format_subplot(axs[2, 1], 'v3', 'v3 Offset (Dependent on V)')
    axs[2, 1].set_xlabel('Time (t)')

    fig.suptitle('Verification of the 1D Model', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)

    plot_path = 'plots/06_model_verification_1d.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot successfully saved at '{plot_path}'!")


if __name__ == "__main__":
    verify_hybrid_model()