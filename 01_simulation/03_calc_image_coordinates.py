import pandas as pd
import numpy as np
import os

STATION_COORDS = np.array([319.1614, 642.5654, 222.4327])
FOCAL_LENGTH_MM = 231.0
PIXEL_SIZE_MM = 0.0022  # 2.2 µm Pixel Pitch

def compute_camera_axes(dY, dX, dZ):
    """
    Computes the right, up, and forward axes for the camera mounted on the
    Total Station, which dynamically aligns itself with the tracked prism.
    """
    dist_2d = np.sqrt(dX ** 2 + dY ** 2)
    hz_rad = np.arctan2(dY, dX)
    v_rad = np.arctan2(dZ, dist_2d)

    fwd = np.array([np.sin(hz_rad) * np.cos(v_rad), np.cos(hz_rad) * np.cos(v_rad), np.sin(v_rad)])
    right = np.array([np.cos(hz_rad), -np.sin(hz_rad), 0.0])
    up = np.array([-np.sin(hz_rad) * np.sin(v_rad), -np.cos(hz_rad) * np.sin(v_rad), np.cos(v_rad)])
    return right, up, fwd

def main():
    """
    Projects the 3D target coordinates onto the 2D image plane (in pixels) of the
    Total Station's co-axial camera. Exports ideal and noisy (Gaussian) projections.
    """
    os.makedirs('data', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    input_file = 'data/targets_global_trajectory.csv'
    if not os.path.exists(input_file): return

    df = pd.read_csv(input_file)
    results = []

    print("Calculating image coordinates (x, y) in PIXELS for each time step...")
    for idx, row in df.iterrows():
        p_pos = np.array([row['Prism_Y'], row['Prism_X'], row['Prism_Z']])
        vec_prism = p_pos - STATION_COORDS
        cam_right, cam_up, cam_fwd = compute_camera_axes(vec_prism[0], vec_prism[1], vec_prism[2])

        res_row = {'t': row['t']}

        for tid in [f'T{i}' for i in range(1, 11)]:
            t_pos = np.array([row[f'{tid}_Y'], row[f'{tid}_X'], row[f'{tid}_Z']])
            vec_target = t_pos - STATION_COORDS

            X_cam = np.dot(vec_target, cam_right)
            Y_cam = np.dot(vec_target, cam_up)
            Z_cam = np.dot(vec_target, cam_fwd)

            x_img_px = (FOCAL_LENGTH_MM * (X_cam / Z_cam)) / PIXEL_SIZE_MM
            y_img_px = (FOCAL_LENGTH_MM * (Y_cam / Z_cam)) / PIXEL_SIZE_MM

            res_row[f'{tid}_x'] = x_img_px
            res_row[f'{tid}_y'] = y_img_px

        results.append(res_row)

    df_pixels = pd.DataFrame(results)
    output_file = 'data/simulated_image_coordinates_px.csv'
    df_pixels.to_csv(output_file, index=False)
    print(f"Image measurements successfully calculated and saved in '{output_file}")

    # Add pixel noise
    noise_sigma_px = 0.5
    df_pixels_noise = df_pixels.copy()

    for tid in ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10']:
        if f'{tid}_x' in df_pixels_noise.columns:
            df_pixels_noise[f'{tid}_x'] += np.random.normal(0, noise_sigma_px, len(df_pixels))
            df_pixels_noise[f'{tid}_y'] += np.random.normal(0, noise_sigma_px, len(df_pixels))

    output_file_noise = 'data/simulated_image_coordinates_px_noise.csv'
    df_pixels_noise.to_csv(output_file_noise, index=False)
    print(f"Noisy image measurements successfully calculated and saved in '{output_file_noise}")

if __name__ == "__main__":
    main()