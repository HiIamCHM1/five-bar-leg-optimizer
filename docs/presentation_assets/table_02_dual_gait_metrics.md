# Table 2 - dual-gait metrics of the showcase candidates

| candidate | path | n_points | path_length_mm | x_min_mm | x_max_mm | y_min_mm | y_max_mm | ground_guard_mm | worst_knee_guard_margin_mm | min_clearance_mm | clearance_passed | mu1_min | mu2_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Path A (Flat Walk) | 35 | 173.741 | 16.155 | 93.331 | -120.000 | -98.029 | 8.000 | 35.412 | 20.391 | True | 0.639 | 0.489 |
| Baseline | Path B (Stair Step) | 54 | 268.000 | 20.000 | 84.000 | -120.000 | -50.000 | 8.000 | 9.046 | 20.391 | True | 0.590 | 0.489 |
| Minimize Size | Path A (Flat Walk) | 35 | 173.741 | 16.155 | 93.331 | -120.000 | -98.029 | 8.000 | 33.855 | -8.752 | False | 0.093 | 0.093 |
| Minimize Size | Path B (Stair Step) | 54 | 268.000 | 20.000 | 84.000 | -120.000 | -50.000 | 8.000 | 5.618 | -8.752 | False | 0.232 | 0.147 |
| Balanced | Path A (Flat Walk) | 35 | 173.741 | 16.155 | 93.331 | -120.000 | -98.029 | 8.000 | 31.744 | 23.421 | True | 0.659 | 0.547 |
| Balanced | Path B (Stair Step) | 54 | 268.000 | 20.000 | 84.000 | -120.000 | -50.000 | 8.000 | 0.782 | 23.421 | True | 0.554 | 0.547 |
| Maximize Robustness | Path A (Flat Walk) | 35 | 173.741 | 16.155 | 93.331 | -120.000 | -98.029 | 8.000 | 48.690 | 16.871 | True | 0.868 | 0.601 |
| Maximize Robustness | Path B (Stair Step) | 54 | 268.000 | 20.000 | 84.000 | -120.000 | -50.000 | 8.000 | 36.788 | 16.871 | True | 0.609 | 0.601 |
| Asymmetric + Toe | Path A (Flat Walk) | 35 | 173.741 | 16.155 | 93.331 | -120.000 | -98.029 | 8.000 | 41.825 | 3.000 | True | 0.897 | 0.704 |
| Asymmetric + Toe | Path B (Stair Step) | 54 | 268.000 | 20.000 | 84.000 | -120.000 | -50.000 | 8.000 | 30.277 | 3.000 | True | 0.535 | 0.722 |

- The knee ground-strike guard demands that no knee drops more than 8.0 mm below the lowest point of the end effector.
- worst_knee_guard_margin_mm is the smallest (lowest knee - guard line) over the sampled poses; a negative value is a ground-strike failure.
- The path extents are in chassis coordinates.
