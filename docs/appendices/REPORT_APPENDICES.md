# Report Appendices — Five-Bar Leg Studio V2

All values below were read programmatically from the repository (branch v2-only, commit e68cf5a) and cross-checked against benchmark_report_bundle/case2/. Values are reproduced at full stored precision; no vendor citations have been added beyond what the source files contain.

## Appendix A — Material Input Table (leg_studio_v2/data/materials.json)

Default material: PLA. Units declared in file: strength = MPa, Young's modulus = MPa, density = kg/m³. materials.json contains no vendor, datasheet, or URL fields.

**Table A.1 — PLA properties used in Level 2C structural screening**

| Property | Value | Unit | JSON key | Use in engineering/structural.py | Origin |
|---|---|---|---|---|---|
| Elastic (Young's) modulus, E | 3500.0 | MPa | youngs_modulus_mpa | Euler buckling P_cr = π²·E·I / L² (pinned–pinned, K = 1), I = w·t³/12 | Assumed nominal input (application material library; no vendor datasheet) |
| Tensile yield strength, σ_y | 50.0 | MPa | tensile_yield_mpa | Net-section tension SF; proximal-link combined bending + axial SF (tension side) | Assumed nominal input (application material library; no vendor datasheet) |
| Compressive strength, σ_c | 60.0 | MPa | compressive_strength_mpa | Gross-section compressive yield SF; hole-bearing SF = σ_c·d·t / F_max; bending SF (compression side) | Assumed nominal input (application material library; no vendor datasheet) |
| Shear strength, τ_y | 30.0 | MPa | shear_strength_mpa | Tear-out SF = τ_y·2·t·((w − d)/2) / F_max | Assumed nominal input (application material library; no vendor datasheet) |
| Density, ρ | 1240.0 | kg/m³ | density_kg_m3 | Link mass = 2·(A_a + A_b)·t·ρ (capsule outline less two bores) | Assumed nominal input (application material library; no vendor datasheet) |
| Note (verbatim) | Placeholder bulk properties. Print orientation, layer adhesion, and infill require test coupons. | — | note | Informational only | materials.json |

Steel pin shear is not a PLA property: pin-shear SF uses the screw's shear_strength_mpa from hardware_library.json (250.0 MPa, matching DEFAULT_PIN_SHEAR_STRENGTH_MPA in structural.py) acting on single-shear area π·d²/4.

Verification: with E = 3500.0 MPa, w = 20.0 mm, t = 3.0 mm (I = 45.0000 mm⁴) and the Run S3 source design (b = 143.790050 mm, a = 86.910292 mm), P_cr,b = 75.183516 N and P_cr,a = 205.796452 N, matching buckling_critical_b_n / buckling_critical_a_n in structural_runs.csv to < 1e-9 N; P_cr,b / peak compression (28.137748 N) = 2.6719805595, identical to check GOV-S3 (expected 2.6719805595, pass = true) in structural_reference_checks.csv. The stored density also reproduces link_mass_g = 38.6289 g.

**Table A.2 — All materials available in materials.json (origin for all rows: assumed nominal input, no vendor datasheet)**

| Material | E (MPa) | σ_y (MPa) | σ_c (MPa) | τ_y (MPa) | ρ (kg/m³) | Note (verbatim) |
|---|---|---|---|---|---|---|
| PLA | 3500.0 | 50.0 | 60.0 | 30.0 | 1240.0 | Placeholder bulk properties. Print orientation, layer adhesion, and infill require test coupons. |
| PETG | 2100.0 | 50.0 | 55.0 | 28.0 | 1270.0 | Editable placeholder for initial sizing only. |
| Aluminum 6061-T6 | 68900.0 | 276.0 | 276.0 | 207.0 | 2700.0 | Typical wrought material properties; verify the supplied temper and certificate. |

## Appendix B — Motor Catalog & Datasheet Provenance (leg_studio_v2/data/motor_catalog.csv)

- Total motors in catalog: 66 rows (32 columns).
- Columns stored (exact order): motor_id, manufacturer, model, part_number, actuator_type, rated_voltage_v, gear_ratio, rating_shaft, kv_rpm_per_v, width_mm, height_mm, depth_mm, mass_g, stall_torque_nm, peak_torque_nm, peak_duration_s, continuous_torque_nm, no_load_speed_rpm, max_speed_rpm, torque_speed_curve_url, mounting_drawing_url, driver_or_interface, price, currency, price_date, price_url, datasheet_url, source_location, notes, kv, diameter_mm, size_mm.
- Source/datasheet URLs ARE present in the CSV: datasheet_url is populated for 66 of 66 rows, source_location for 66 of 66; price_url for 31, torque_speed_curve_url for 9, mounting_drawing_url for 9.
- URLs are reproduced verbatim from the CSV and were not re-checked online for this appendix. Some entries point to a product-family or comparison page rather than a model-specific datasheet (e.g., several CubeMars rows share one product page); source_location records which table/page the values came from.
- Speed column: the application uses max_speed_rpm when present, otherwise no_load_speed_rpm (libraries.load_motor_catalog). Values marked “(no-load)” come from no_load_speed_rpm. “—” = field blank in the CSV (not published / not recorded).
- Torque column lists Peak / Stall / Continuous as stored; the rating_shaft column records whether figures refer to the geared output.

**Table B.1 — Complete motor catalog (66 motors)**

| # | Manufacturer | Model | Type / Gear ratio | Torque Peak / Stall / Cont. (N·m) | Max rated speed (RPM) | Mass (g) | Size (mm) | Voltage (V) | Datasheet URL (datasheet_url) | Source location |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | CubeMars | AK40-10 V3.0 KV170 | integrated_geared_actuator / 10:1 | 4.1 / — / 1.3 | 435 (no-load) | 190 | 53 x 53 x 40.2 mm | 24 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Product Comparison table |
| 2 | CubeMars | AK45-10 V3.0 KV75 | integrated_geared_actuator / 10:1 | 7.0 / — / 2.5 | 180 (no-load) | 262 | 53 x 53 x 45.2 mm | 24 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Product Comparison table |
| 3 | CubeMars | AK60-6 V3.0 KV80 | integrated_geared_actuator / 6:1 | 9.0 / — / 3.0 | 640 (no-load) | 380 | 79 x 79 x 43.0 mm | 48 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Core Data & Product Highlights |
| 4 | CubeMars | AK70-10 KV100 | integrated_geared_actuator / 10:1 | 24.8 / — / 8.3 | 480 (no-load) | 621 | 89 x 89 x 50.25 mm | 48 | https://www.cubemars.com/categorys/ak-series-robotic-actuator | AK Series catalog & AK70 comparison table |
| 5 | CubeMars | AK80-6 KV100 | integrated_geared_actuator / 6:1 | 12.0 / — / 6.0 | 800 (no-load) | 485 | 98 x 98 x 38.5 mm | 48 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Product Comparison table |
| 6 | CubeMars | AK80-8 KV60 | integrated_geared_actuator / 8:1 | 25.0 / — / 10.0 | 360 (no-load) | 575 | 98 x 98 x 43.9 mm | 48 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Product Comparison table |
| 7 | CubeMars | AK80-9 V3.0 KV100 | integrated_geared_actuator / 9:1 | 22.0 / — / 9.0 | 570 (no-load) | 490 | 98 x 98 x 38.5 mm | 48 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Product Comparison table |
| 8 | CubeMars | AK10-9 V3.0 KV60 | integrated_geared_actuator / 9:1 | 53.0 / — / 18.0 | 320 (no-load) | 940 | 98 x 98 x 61.7 mm | 48 | https://www.cubemars.com/product/ak60-6-v3-0-kv80-robotic-actuator.html | Product Comparison table |
| 9 | Unitree Robotics | GO-M8010-6 | integrated_geared_actuator / 6.33:1 | 23.7 / — / — | 286.5 | 530 | 96.5 x 92.5 x 42.3 mm | 24 | https://www.unitree.com/mobile/go1/motor | Product Parameters |
| 10 | ROBOTIS | DYNAMIXEL XL430-W250-T | smart_servo / 258.5:1 | — / 1.4 / — | 57 (no-load) | 57.2 | 28.5 x 46.5 x 34.0 mm | 11.1 | https://docs.robotis.com/docs/dxl/model_reference/x_series/xl_series/xl430-w250/ | Specifications table |
| 11 | ROBOTIS | DYNAMIXEL XM430-W210-T | smart_servo / 212.6:1 | — / 3.0 / — | 77 (no-load) | 82 | 28.5 x 46.5 x 34.0 mm | 12 | https://www.robotis.com/en/product/dynamixel-xm.php | Line Up specifications table |
| 12 | ROBOTIS | DYNAMIXEL XM430-W350-T | smart_servo / 353.5:1 | — / 4.1 / — | 46 (no-load) | 82 | 28.5 x 46.5 x 34.0 mm | 12 | https://robotis.us/products/dynamixel-xm430-w350-t | Specifications table |
| 13 | Feetech | STS3215 (12V 30kg.cm) | smart_servo / — | — / 2.942 / 0.981 | 45.05 (no-load) | 55 | N/A | 12 | https://www.robotshop.com/products/feetech-12v-30kgcm-magnetic-encoding-servo-sts3215 | Specifications list |
| 14 | Pololu | 37D 30:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 30:1 | — / 1.373 / — | 330 (no-load) | — | 37 x 37 x 68.0 mm | 12 | https://www.pololu.com/file/0J1736/pololu-37d-metal-gearmotors-rev-1-2.pdf | Performance Summary p.1 & Dimensions p.2 |
| 15 | Pololu | 37D 50:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 50:1 | — / 2.059 / — | 200 (no-load) | — | 37 x 37 x 70.0 mm | 12 | https://www.pololu.com/file/0J1736/pololu-37d-metal-gearmotors-rev-1-2.pdf | Performance Summary p.1 & Dimensions p.2 |
| 16 | RobStride | RS00 | integrated_geared_actuator / 10:1 | 14.0 / — / 5.0 | 315 (no-load) | 310 | N/A | 48 | https://github.com/RobStride/Product_Information | Product Selection table |
| 17 | RobStride | RS01 | integrated_geared_actuator / 7.75:1 | 17.0 / — / 7.0 | 315 (no-load) | 380 | N/A | 36 | https://github.com/RobStride/Product_Information | Product Selection table |
| 18 | RobStride | RS02 | integrated_geared_actuator / 7.75:1 | 17.0 / — / 7.0 | 410 (no-load) | 380 | 78.5 x 78.5 x 45.5 mm | 48 | https://github.com/RobStride/Product_Information | Product Selection table |
| 19 | RobStride | RS02-IP67 | integrated_geared_actuator / 7.75:1 | 17.0 / — / 7.0 | 410 (no-load) | 490 | N/A | 48 | https://github.com/RobStride/Product_Information | Product Selection table |
| 20 | RobStride | RS03 | integrated_geared_actuator / 9:1 | 60.0 / — / 20.0 | 195 (no-load) | 880 | 106 x 106 x 56.0 mm | 48 | https://robstride.com/products/robStride03 | Product Parameters |
| 21 | RobStride | RS04 | integrated_geared_actuator / 9:1 | 120.0 / — / 40.0 | 200 (no-load) | 1420 | 120 x 120 x 56.0 mm | 48 | https://www.robstride.com/products/robStride04 | Product Parameters |
| 22 | RobStride | RS05 | integrated_geared_actuator / 7.75:1 | 5.5 / — / 1.8 | 480 (no-load) | 191 | N/A | 48 | https://github.com/RobStride/Product_Information | Product Selection table |
| 23 | RobStride | RS06 | integrated_geared_actuator / 9:1 | 36.0 / — / 11.0 | 480 (no-load) | 621 | N/A | 48 | https://github.com/RobStride/Product_Information | Product Selection table |
| 24 | MyActuator | RMD-X6-8 V3 | integrated_geared_actuator / 8:1 | 8.0 / — / 4.5 | — | 490 | N/A | 48 | https://aifitlab.com/products/myactuator-rmd-x6-8-motor | Technical Specifications |
| 25 | Damiao | DM-J4310-2EC V1.1 | integrated_geared_actuator / 10:1 | 7.0 / — / 3.0 | 200 (no-load) | 325 | N/A | 24 | https://files.seeedstudio.com/products/Damiao/DM-J4310-en.pdf | Motor Parameters |
| 26 | Damiao | DM-J4310-2EC V1.2 (48V) | integrated_geared_actuator / 10:1 | 12.5 / — / 3.5 | 450 (no-load) | 325 | 57 x 57 x 46.0 mm | 48 | https://www.ebay.com/itm/117276385268 | Characteristic Parameters |
| 27 | Damiao | DM-J8009-2EC | integrated_geared_actuator / — | 40.0 / — / 20.0 | — | — | N/A | 24 | https://robotopian.com/products/damiao-dm-j8009-2ec-servo-motor | PARAMETER table |
| 28 | mjbots | qdd100 beta 3 | integrated_geared_actuator / — | 16.0 / — / 3.3 | 383.3 | 507 | 100 x 100 x 44.0 mm | 24 | https://mjbots.com/products/qdd100-beta-3 | Specifications |
| 29 | ROBOTIS | DYNAMIXEL XH430-W210-T | smart_servo / 212.6:1 | — / 2.5 / — | 50 (no-load) | 82 | 28.5 x 46.5 x 34.0 mm | 12 | https://docs.robotis.com/docs/dxl/model_reference/x_series/xh_series/xh430-w210/ | Specifications table |
| 30 | ROBOTIS | DYNAMIXEL XH430-W350-T | smart_servo / 353.5:1 | — / 3.4 / — | 30 (no-load) | 82 | 28.5 x 46.5 x 34.0 mm | 12 | https://www.robotis.com/zh/product/dynamixel-xh.php | Line Up specifications table |
| 31 | ROBOTIS | DYNAMIXEL XH430-V350-R | smart_servo / 353.5:1 | — / 3.3 / — | 31 (no-load) | 82 | 28.5 x 46.5 x 34.0 mm | 24 | https://docs.robotis.com/docs/dxl/model_reference/x_series/ | XH Series table |
| 32 | ROBOTIS | DYNAMIXEL XM540-W270-T | smart_servo / 272.5:1 | — / 10.6 / — | 30 (no-load) | 165 | 33.5 x 58.5 x 44.0 mm | 12 | https://docs.robotis.com/docs/dxl/model_reference/x_series/xm_series/xm540-w270/ | Specifications table |
| 33 | ROBOTIS | DYNAMIXEL XH540-W150-T | smart_servo / — | — / 7.1 / — | 70 (no-load) | 165 | 33.5 x 58.5 x 44.0 mm | 12 | https://docs.robotis.com/docs/dxl/model_reference/x_series/ | XH Series table |
| 34 | ROBOTIS | DYNAMIXEL XL330-M077-T | smart_servo / 77.5:1 | — / 0.215 / — | 383 (no-load) | 18 | 20.0 x 34.0 x 25.0 mm | 5 | https://tribotix.com/product/xl330-m077-t/ | Specifications table |
| 35 | ROBOTIS | DYNAMIXEL XL330-M288-T | smart_servo / — | — / 0.52 / — | 103 (no-load) | 18 | 20.0 x 34.0 x 25.0 mm | 5 | https://docs.robotis.com/docs/dxl/model_reference/x_series/xl_series/xl330-m288/ | Specifications table |
| 36 | ROBOTIS | DYNAMIXEL XC330-M181-T | smart_servo / 180.6:1 | — / 0.60 / — | 129 (no-load) | 23 | 20.0 x 34.0 x 26.0 mm | 5 | https://www.robotshop.com/products/robotis-dynamixel-xc330-m181-t-smart-servo-actuator | Specifications |
| 37 | ROBOTIS | DYNAMIXEL XC430-W150-T | smart_servo / 159.5:1 | — / 1.60 / — | 106 (no-load) | 65 | 28.5 x 46.5 x 34.0 mm | 12 | https://www.robotis.com/en/product/dynamixel-xc.php | Line Up specifications table |
| 38 | ROBOTIS | DYNAMIXEL XC430-W240-T | smart_servo / 245.2:1 | — / 1.90 / — | 70 (no-load) | 65 | 28.5 x 46.5 x 34.0 mm | 12 | https://www.robotis.com/en/product/dynamixel-xc.php | Line Up specifications table |
| 39 | ROBOTIS | DYNAMIXEL MX-28R | smart_servo / 193:1 | — / 2.50 / — | 55 (no-load) | 72 | 35.6 x 50.6 x 35.5 mm | 12 | https://www.robotis.com/en/product/dynamixel-mx.php | Line Up specifications table |
| 40 | ROBOTIS | DYNAMIXEL MX-64T | smart_servo / 200:1 | — / 6.00 / — | 63 (no-load) | 126 | 40.2 x 61.1 x 41.0 mm | 12 | https://www.robotis.com/en/product/dynamixel-mx.php | Line Up specifications table |
| 41 | ROBOTIS | DYNAMIXEL MX-106T | smart_servo / 225:1 | — / 8.40 / — | 45 (no-load) | 153 | 40.2 x 65.1 x 46.0 mm | 12 | https://www.robotis.com/en/product/dynamixel-mx.php | Line Up specifications table |
| 42 | ROBOTIS | DYNAMIXEL XL-320 | smart_servo / 238:1 | — / 0.39 / — | 114 (no-load) | 17 | 24.0 x 36.0 x 27.0 mm | 7.4 | https://www.robotis.com/en/product/dynamixel-xl.php | Line Up specifications table |
| 43 | goBILDA | 5203 Yellow Jacket 3.7:1 (1620 RPM) | motor_gearbox_assembly / 3.7:1 | — / 0.530 / — | 1620 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 44 | goBILDA | 5203 Yellow Jacket 5.2:1 (1150 RPM) | motor_gearbox_assembly / 5.2:1 | — / 0.775 / — | 1150 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 45 | goBILDA | 5203 Yellow Jacket 13.7:1 (435 RPM) | motor_gearbox_assembly / 13.7:1 | — / 1.834 / — | 435 (no-load) | 438 | 36 x 36 mm | 12 | https://www.gobilda.com/5203-series-yellow-jacket-planetary-gear-motor-13-7-1-ratio-24mm-length-8mm-rex-shaft-435-rpm-3-3-5v-encoder/ | Specs table |
| 46 | goBILDA | 5203 Yellow Jacket 19.2:1 (312 RPM) | motor_gearbox_assembly / 19.2:1 | — / 2.383 / — | 312 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 47 | goBILDA | 5203 Yellow Jacket 26.9:1 (223 RPM) | motor_gearbox_assembly / 26.9:1 | — / 3.727 / — | 223 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 48 | goBILDA | 5203 Yellow Jacket 50.9:1 (117 RPM) | motor_gearbox_assembly / 50.9:1 | — / 6.708 / — | 117 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 49 | goBILDA | 5203 Yellow Jacket 71.2:1 (84 RPM) | motor_gearbox_assembly / 71.2:1 | — / 9.179 / — | 84 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 50 | goBILDA | 5203 Yellow Jacket 99.5:1 (60 RPM) | motor_gearbox_assembly / 99.5:1 | — / 13.062 / — | 60 (no-load) | — | 36 x 36 mm | 12 | https://www.gobilda.com/yellow-jacket-planetary-gear-motors | 5203 Series table |
| 51 | goBILDA | 5203 Yellow Jacket 139:1 (43 RPM) | motor_gearbox_assembly / 139:1 | — / 18.142 / — | 43 (no-load) | 485 | 36 x 36 mm | 12 | https://www.gobilda.com/5203-series-yellow-jacket-planetary-gear-motor-139-1-ratio-24mm-length-8mm-rex-shaft-43-rpm-3-3-5v-encoder/ | Specs table |
| 52 | goBILDA | 5203 Yellow Jacket 188:1 (30 RPM) | motor_gearbox_assembly / 188:1 | — / 24.517 / — | 30 (no-load) | 528 | 36 x 36 mm | 12 | https://www.robotshop.com/products/5203-series-yellow-jacket-planetary-gear-motor-1881-30-rpm-33-5v-encoder | Specifications |
| 53 | Pololu | 37D 6.3:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 6.25:1 | — / 0.294 / — | 1600 (no-load) | — | 37 x 37 x 65.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 54 | Pololu | 37D 10:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 10:1 | — / 0.481 / — | 1000 (no-load) | — | 37 x 37 x 65.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 55 | Pololu | 37D 19:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 18.75:1 | — / 0.834 / — | 530 (no-load) | — | 37 x 37 x 68.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 56 | Pololu | 37D 70:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 70:1 | — / 2.648 / — | 150 (no-load) | — | 37 x 37 x 70.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 57 | Pololu | 37D 100:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 102.08:1 | — / 3.334 / — | 100 (no-load) | — | 37 x 37 x 73.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 58 | Pololu | 37D 131:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 131.25:1 | — / 4.413 / — | 76 (no-load) | — | 37 x 37 x 73.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 59 | Pololu | 37D 150:1 12V Metal Gearmotor w/ 64 CPR Encoder | motor_gearbox_assembly / 150:1 | — / 4.805 / — | 67 (no-load) | — | 37 x 37 x 73.0 mm | 12 | https://www.pololu.com/category/271/12v-37d-metal-gearmotors | 12V 37D table & Rev 1.2 PDF |
| 60 | Pololu | 25D HP 4.4:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 4.4:1 | — / 0.167 / — | 2200 (no-load) | — | 25 x 25 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |
| 61 | Pololu | 25D HP 9.7:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 9.68:1 | — / 0.382 / — | 1000 (no-load) | — | 25 x 25 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |
| 62 | Pololu | 25D HP 20.4:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 20.4:1 | — / 0.726 / — | 500 (no-load) | — | 25 x 25 x 65.0 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |
| 63 | Pololu | 25D HP 34:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 34.014:1 | — / 1.079 / — | 300 (no-load) | — | 25 x 25 x 67.0 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |
| 64 | Pololu | 25D HP 47:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 46.85:1 | — / 1.471 / — | 220 (no-load) | — | 25 x 25 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |
| 65 | Pololu | 25D HP 75:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 74.83:1 | — / 2.157 / — | 130 (no-load) | — | 25 x 25 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |
| 66 | Pololu | 25D HP 99:1 12V Metal Gearmotor w/ 48 CPR Encoder | motor_gearbox_assembly / 98.78:1 | — / 2.844 / — | 100 (no-load) | — | 25 x 25 mm | 12 | https://www.pololu.com/category/186/12v-high-power-hp-25d-mm-gearmotors | High-Power (HP) 12V table |

## Appendix C — Hardware Library & Level 2C (Run S3) Assembly BOM

hardware_library.json stores nominal library dimensions only: entries carry an internal id (e.g., screw_m4x20), metric size, and nominal dimensions/material. It contains no vendor SKU, part number, supplier, or URL fields. Therefore all hardware below is described as nominal library parts, not purchased catalog SKUs.

**Table C.1a — Hardware library nominal specifications, M2–M8 (all dimensions in mm)**

| Size | Screw / pin | Nut | Bearing (bore × OD × width) | Spacer | Vendor SKU |
|---|---|---|---|---|---|
| M2 | screw_m2x12: Ø2.0 × 12.0, pitch 0.4 mm, ISO 8.8 / A2-70 Steel, τ = 250.0 MPa | nut_m2: AF 4.0, t 1.6 | bearing_682 (682): 2.0 × 5.0 × 2.3 | spacer_m2_2mm: bore 2.2, OD 4.5, L 2.0 | None (nominal library entry) |
| M3 | screw_m3x16: Ø3.0 × 16.0, pitch 0.5 mm, ISO 8.8 / A2-70 Steel, τ = 250.0 MPa | nut_m3: AF 5.5, t 2.4 | bearing_683 (683): 3.0 × 7.0 × 2.0 | spacer_m3_3mm: bore 3.2, OD 6.0, L 3.0 | None (nominal library entry) |
| M4 | screw_m4x20: Ø4.0 × 20.0, pitch 0.7 mm, ISO 8.8 / A2-70 Steel, τ = 250.0 MPa | nut_m4: AF 7.0, t 3.2 | bearing_684 (684): 4.0 × 9.0 × 2.5 | spacer_m4_4mm: bore 4.2, OD 8.0, L 4.0 | None (nominal library entry) |
| M5 | screw_m5x25: Ø5.0 × 25.0, pitch 0.8 mm, ISO 8.8 / A2-70 Steel, τ = 250.0 MPa | nut_m5: AF 8.0, t 4.0 | bearing_685 (685): 5.0 × 11.0 × 3.0 | spacer_m5_5mm: bore 5.2, OD 10.0, L 5.0 | None (nominal library entry) |
| M6 | screw_m6x30: Ø6.0 × 30.0, pitch 1.0 mm, ISO 8.8 / A2-70 Steel, τ = 250.0 MPa | nut_m6: AF 10.0, t 5.0 | bearing_686 (686): 6.0 × 13.0 × 3.5 | spacer_m6_6mm: bore 6.2, OD 12.0, L 6.0 | None (nominal library entry) |
| M8 | screw_m8x40: Ø8.0 × 40.0, pitch 1.25 mm, ISO 8.8 / A2-70 Steel, τ = 250.0 MPa | nut_m8: AF 13.0, t 6.5 | bearing_688 (688): 8.0 × 16.0 × 4.0 | spacer_m8_8mm: bore 8.2, OD 14.0, L 8.0 | None (nominal library entry) |

**Table C.1b — All bearings in hardware_library.json**

| id | Designation | Bore (mm) | OD (mm) | Width (mm) | Vendor SKU |
|---|---|---|---|---|---|
| bearing_682 | 682 | 2.0 | 5.0 | 2.3 | None |
| bearing_683 | 683 | 3.0 | 7.0 | 2.0 | None |
| bearing_684 | 684 | 4.0 | 9.0 | 2.5 | None |
| bearing_685 | 685 | 5.0 | 11.0 | 3.0 | None |
| bearing_686 | 686 | 6.0 | 13.0 | 3.5 | None |
| bearing_688 | 688 | 8.0 | 16.0 | 4.0 | None |
| bearing_608 | 608 | 8.0 | 22.0 | 7.0 | None |

**Table C.1c — Mounting plates in hardware_library.json**

| id | Material | Thickness (mm) | Description | Vendor SKU |
|---|---|---|---|---|
| plate_3mm | PLA | 3.0 | Hip mounting plate pair | None |
| plate_5mm | PLA | 5.0 | Reinforced hip mounting plate pair | None |
| plate_8mm | 6061-T6 | 8.0 | High-load hip mounting plate pair | None |

Run S3 (C2C-S3, “Balanced” source design C2A-BAL-S1): material PLA, auto thickness = true, t = 3.0 mm, link width w = 20.0 mm, bore d = 4.0 mm, fastener M4, pocket cutout = false, stance load 15.0 N, landing load 30.0 N, overall SF = 2.6720 (governing: Buckling (Link b)), meets target SF 2 = true. BOM regenerated in memory with engineering.structural.recommend_bom(t = 3.0, d = 4.0, hardware_library.json).

**Table C.2a — Level 2C (Run S3) assembly BOM**

| Category | Item id | Description / specification | Qty | Source |
|---|---|---|---|---|
| Fabricated link | link_a (proximal, ×2) | PLA capsule, centre distance a = 86.9103 mm, w = 20.0 mm, t = 3.0 mm, 2 × Ø4.0 bores | 2 | Fabricated (STL/STEP export) |
| Fabricated link | link_b (distal, ×2) | PLA capsule, centre distance b = 143.7901 mm, w = 20.0 mm, t = 3.0 mm, 2 × Ø4.0 bores | 2 | Fabricated (STL/STEP export) |
| screws | m4_motor_pair_computed_pin | M4 motor_a/b pin/screw, 26.7 mm including 3.2 mm nut; L = 26.7 mm; library nominal L = 20.0 mm; joint motor_a/b; z -3.0–23.7 mm | 2 | Nominal library part (screw_m4x20) |
| screws | m4_knee_left_computed_pin | M4 knee_left pin/screw, 13.2 mm including 3.2 mm nut; L = 13.2 mm; library nominal L = 20.0 mm; joint knee_left; z 0.0–13.2 mm | 1 | Nominal library part (screw_m4x20) |
| screws | m4_knee_right_computed_pin | M4 knee_right pin/screw, 16.7 mm including 3.2 mm nut; L = 16.7 mm; library nominal L = 20.0 mm; joint knee_right; z 0.0–16.7 mm | 1 | Nominal library part (screw_m4x20) |
| screws | m4_foot_computed_pin | M4 foot pin/screw, 9.7 mm including 3.2 mm nut; L = 9.7 mm; library nominal L = 20.0 mm; joint foot; z 7.0–16.7 mm | 1 | Nominal library part (screw_m4x20) |
| nuts | nut_m4 | M4 nut; AF 7.0 mm, t 3.2 mm | 5 | Nominal library part (nut_m4) |
| bearings | bearing_684 | 684 bearing, 4.0 mm bore; 4.0 × 9.0 × 2.5 mm | 10 | Nominal library part (bearing_684) |
| spacers | spacer_m4_4mm_motor_pair | M4 motor stand-off, 14.5 mm; L = 14.5 mm; library nominal L = 4.0 mm; joint motor_a/b; z 3.0–17.5 mm | 2 | Nominal library part (spacer_m4_4mm) |
| spacers | spacer_m4_4mm_knee_left_base | M4 left-knee base spacer, 4.0 mm; L = 4.0 mm; library nominal L = 4.0 mm; joint knee_left; z 3.0–7.0 mm | 1 | Nominal library part (spacer_m4_4mm) |
| spacers | spacer_m4_4mm_knee_right_base | M4 right-knee base spacer, 4.0 mm; L = 4.0 mm; library nominal L = 4.0 mm; joint knee_right; z 3.0–7.0 mm | 1 | Nominal library part (spacer_m4_4mm) |
| spacers | spacer_m4_4mm_knee_right_extra | M4 right-knee extra spacer (link thickness + washer gap), 3.5 mm; L = 3.5 mm; library nominal L = 4.0 mm; joint knee_right; z 7.0–10.5 mm | 1 | Nominal library part (spacer_m4_4mm) |
| washers | spacer_m4_4mm_foot_washer | M4 foot washer, 0.5 mm; L = 0.5 mm; library nominal L = 4.0 mm; joint foot; z 10.0–10.5 mm | 1 | Nominal library part (spacer_m4_4mm) |
| plates | plate_3mm | Hip mounting plate pair; PLA, t 3.0 mm | 2 | Nominal library part (plate_3mm) |

Z-stack (verbatim from recommend_bom): +Z from back motor plate — L1 proximal A/B: 0.0–3.0 mm; L2 left distal: 7.0–10.0 mm on 684; foot washer: 0.5 mm; L3 right distal: 10.5–13.5 mm on 684; left/right knee spacer totals: 4.0/7.5 mm (right = 4.0 base + 3.5 extra); joint-specific pins include traversed plates, links, spacers, washers, and nut.

Link mass (all four links) from structural_runs.csv: 38.6289 g. Motors are selected separately in Level 2 and are not part of the generated hardware BOM.

**Table C.2b — Motor-joint pin-stack length vs. nominal M4 × 20 comparison screw (bom_pin_length_check.csv)**

| Run | Item | Description | Fastener | Link t (mm) | Computed motor pin stack (mm) | Nominal M4 × 20 comparison screw (mm) | Difference (mm) | Exceeds 20 mm |
|---|---|---|---|---|---|---|---|---|
| C2C-S3 | m4_motor_pair_computed_pin | M4 motor_a/b pin/screw, 26.7 mm including 3.2 mm nut | M4 | 3.0 | 26.7 | 20.0 | 6.7 | true |

Result: the motor_a/b pin stack (26.7 mm, including the 3.2 mm nut) exceeds the nominal M4 × 20 comparison screw (library id screw_m4x20) by 6.7 mm, so a longer M4 screw/pin must be specified for the motor joints. The 20 mm value is a nominal library length, not a purchased vendor SKU. Regenerated BOM value (26.7 mm) matches the CSV.
