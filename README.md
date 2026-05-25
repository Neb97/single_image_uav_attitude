# single_image_uav_attitude

Simulation and processing framework for UAV attitude estimation using single-image photogrammetry and a prototypical image-assisted total station. The code simulates measurement data, estimates UAV attitude from simulated observations, and processes real measured data for validation and analysis.

## 01_simulation: Theoretical Framework & Synthetic Data
The simulation module is designed to validate the theoretical feasibility of hybrid geodetic-photogrammetric tracking. It generates a synthetic UAV flight trajectory and simulates both the geodetic measurements (horizontal/zenith angles and slope distance from a Total Station) and the photogrammetric observations (2D pixel coordinates of target spheres). 

* **Noise Modeling:** Evaluates the system's robustness by applying artificial noise to the Total Station (RTS) and camera images based on real-world manufacturer specifications.
* **Ablation Studies:** Isolates the impact of different error sources (RTS noise vs. image noise) on the final 3D position and 6-DoF attitude (Roll, Pitch, Yaw).
* **Parameter Modeling:** Trains and verifies a 1D hybrid polynomial model to compensate for spherical distortion during relative affine transformations.

## 02_experiment: Empirical Validation & Real-World Data
The experiment module applies the developed algorithms to real-world data to benchmark the system's practical performance. It processes physical observations captured by a Leica Nova MS60 Total Station and its integrated camera, as well as an external Raspberry Pi Camera.

* **System Calibration:** Computes the scale, angular resolution, and affine transformation parameters for both internal (autofocus) and external (fixed focus) camera systems.
* **6-DoF Optimization:** Utilizes Least-Squares Adjustment (LSM) combined with combinatorial ambiguity resolution to accurately determine the UAV's spatial pose based on an asymmetrical target frame.
* **Ground Truth Benchmarking:** Assesses the calculated positions and angular orientations against highly accurate, independent reference data captured by a Laser Tracker, providing a comprehensive evaluation of the system's absolute accuracy.