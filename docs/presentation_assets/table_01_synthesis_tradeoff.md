# Table 1 - synthesis trade-off of the showcase candidates

| candidate | source | d_mm | a_l_mm | b_l_mm | a_r_mm | b_r_mm | toe_length_mm | toe_angle_deg | total_moving_length_mm | extended_feasible | dense_verified_feasible | mu1_min_observed | mu2_min_observed | worst_margin | tol_pass_count_pm0.5mm | tol_total_count | tol_pass_ratio | tol_worst_margin | min_clearance_mm | clearance_passed | closest_pair | min_hinge_angle_deg | active_body_pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | declared reference design | 110.0000 | 95.0000 | 65.0000 | 95.0000 | 65.0000 | 0.0000 | 0.0000 | 320.0000 | True | True | 0.5898 | 0.4888 | 0.4888 | 4 | 4 | 1.0000 | 0.4626 | 20.3910 | True | spacer_E / spacer_F | 22.9615 | 43 |
| Minimize Size | differential evolution, objective 'size' | 110.0000 | 91.6837 | 59.3013 | 91.6837 | 59.3013 | 0.0000 | 0.0000 | 301.9701 | True | True | 0.0931 | 0.0932 | 0.0931 | 3 | 4 | 0.7500 | 0.0000 | -8.7519 | False | spacer_E / spacer_F | 3.1387 | 43 |
| Balanced | differential evolution, objective 'balanced' | 110.0000 | 97.7934 | 62.8276 | 97.7934 | 62.8276 | 0.0000 | 0.0000 | 321.2419 | True | True | 0.5535 | 0.5466 | 0.5466 | 3 | 4 | 0.7500 | 0.0000 | 23.4208 | True | spacer_E / spacer_F | 24.0249 | 43 |
| Maximize Robustness | differential evolution, objective 'robust' | 110.0000 | 93.4386 | 80.7843 | 93.4386 | 80.7843 | 0.0000 | 0.0000 | 348.4457 | True | True | 0.6085 | 0.6011 | 0.6011 | 4 | 4 | 1.0000 | 0.5877 | 16.8711 | True | spacer_A / spacer_F | 13.3955 | 43 |
| Asymmetric + Toe | asymmetric differential evolution, then a deterministic pattern search that attaches and verifies the rigid toe | 110.0000 | 99.7222 | 63.6434 | 86.5263 | 71.8652 | 16.0000 | 28.1250 | 337.7571 | True | True | 0.5347 | 0.7044 | 0.5347 | 16 | 16 | 1.0000 | 0.5295 | 3.0000 | True | dist_L / foot_pad | 10.3129 | 46 |

- All numbers are produced by the production engine in src/five_bar.
- The tolerance columns perturb only the four moving-link lengths by +-0.5 mm and re-evaluate every corner on both arena paths.
- A symmetric design has four tolerance corners; an asymmetric design has sixteen.
- mu1_min_observed / mu2_min_observed are the smallest margins seen over the valid samples of both paths.
