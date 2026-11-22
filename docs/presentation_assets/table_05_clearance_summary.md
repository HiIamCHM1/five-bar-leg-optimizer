# Table 5 - physical clearance summary of the showcase candidates

| candidate | closest_pair | min_clearance_mm | worst_time_s | worst_phase | worst_sample_index | min_hinge_angle_deg | critical_hinge | active_body_pairs | checked_pairs | verdict | findings |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | spacer_E / spacer_F | 20.391 | 0.615 | swing | 123 | 22.961 | A | 43 | 113 | pass |  |
| Minimize Size | spacer_E / spacer_F | -8.752 | 0.625 | swing | 125 | 3.139 | P | 43 | 113 | fail | bolt_E-bolt_F · swing · 0.62 s · body collision: the two parts overlap in the XY projection by 4.75189 mm at zero axial gap \| bolt_E-spacer_F · swing · 0.62 s · body collision: the two parts overlap in the XY projection by 6.75189 mm at zero axial gap \| bolt_F-spacer_E · swing · 0.62 s · body collision: the two parts overlap in the XY projection by 6.75189 mm at zero axial gap \| spacer_E-spacer_F · swing · 0.62 s · body collision: the two parts overlap in the XY projection by 8.75189 mm at zero axial gap \| P · swing · 0.62 s · folding angle below the minimum (0.0547799 rad < 0.0872665 rad) |
| Balanced | spacer_E / spacer_F | 23.421 | 0.985 | swing | 197 | 24.025 | B | 43 | 113 | pass |  |
| Maximize Robustness | spacer_A / spacer_F | 16.871 | 0.760 | swing | 152 | 13.396 | A | 43 | 113 | pass |  |
| Asymmetric + Toe | dist_L / foot_pad | 3.000 | 0.115 | early_stance | 23 | 10.313 | B | 46 | 128 | pass |  |

- The clearance check is the production 2.5D body-pair and hinge check of five_bar.clearance.
- A pair whose axial gap exceeds the axial clearance is skipped; only the Z-active pairs are measured.
- min_clearance_mm is the smallest measured surface-to-surface distance over the whole cycle.
