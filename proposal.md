Project Proposal: Task-Based Kinematic Analysis and Dimensional Optimization of a Planar Five-Bar Mechanism  
**Team members:** CHAN Hei Ming, KONG Pui Ying

**1\. possible CAD/CAM/CAE problems**  
We considered three problems for preliminary five-bar robot-leg design: foot-trajectory synthesis, workspace and singularity analysis, and task-based dimensional optimization. We selected task-based dimensional optimization to develop a CAD/CAE application that helps designers choose leg dimensions for a prescribed stepping trajectory.

**Specific Problem and Software Solution**  
Given a prescribed 2D foot trajectory, chassis mounting constraints, and link-length bounds, the software will search for dimensions that minimize total moving-link length while maintaining sampled-path reachability, continuous motion, and a specified singularity margin. It will output the selected dimensions, required motor-angle sequences, an animated motion preview, and a feasibility report. The application addresses preliminary kinematic leg design—not full-robot walking, balance, or dynamic performance.

**2\. Existing Software and Related Approaches:**  
We had previously worked on four-bar-rs, an open-source four-bar simulation and synthesis tool whose cited methods include EFD-based path synthesis. This provides experience in target-curve representation, mechanism evaluation, optimization, and visualization. However, the proposed application is not a direct implementation of the same synthesis objective: its target path remains fixed, and inverse kinematics determines the two required input motions.

Existing five-bar workflows demonstrate the separation between forward kinematics for mechanism/workspace analysis and inverse kinematics for calculating joint configurations along prescribed trajectories. MathWorks provides such a five-bar example, while an open-source MATLAB/Simscape project demonstrates inverse-kinematics-based endpoint control. They are useful references for kinematic behavior and verification, rather than substitutes for the proposed dimensional optimizer.

Related research has investigated dimensional optimization of five-bar robot legs. Bai et al., in Optimal Design of a Five-Bar Leg Mechanism for a Quadruped Robot, optimized link lengths to reduce required motor torque and angular velocity under specified load and walking-speed conditions. Our project adopts a narrower scope: optimizing dimensions for prescribed foot-path feasibility, motion continuity, and singularity margins, without modeling loads or walking dynamics. Other five-bar studies identify multiple configurations and internal workspace boundaries, motivating explicit continuity and singularity checks rather than reachability checks alone

**3\. Application Definition and Scope**  
**Mechanism model:**  
The application will model a planar five-bar robot leg comprising two chassis-mounted pivots, four moving rigid links, and five revolute joints. The two base joints are actuated, and the shared distal joint represents the foot point. In a chassis-fixed coordinate system, the base pivots are A=(0,0) and B=(d,0), where d is the pivot spacing. The initial implementation will use equal proximal-link lengths aaa and equal distal-link lengths b, giving the design variables x=\[d,a,b\].

**Inputs, computations and outputs:**

| Category | Specification |
| :---- | :---- |
| **Task input** | Ordered 2D foot-path points in millimetres, expressed relative to the chassis and supplied through CSV or built-in stepping-path examples |
| **Mounting input** | Fixed chassis coordinate system and permitted base-pivot spacing |
| **Design constraints** | Link-length bounds, selected working mode, singularity thresholds, and optional joint limits |
| **Computational functions** | Path resampling, IK, continuous configuration tracking, FK reconstruction checks, singularity evaluation, and constrained optimization |
| **Design outputs** | Selected link dimensions and base-pivot spacing |
| **Motion outputs** | Two motor-angle sequences indexed by path progress |
| **Analysis outputs** | Reachability status, reconstruction error, singularity margins, objective value, and runtime |
| **Visual outputs** | Leg-motion animation, target foot-path overlay, diagnostic plots, and baseline-versus-optimized comparison |
| **Export** | Geometry parameters and sampled motion data in JSON/CSV |

The target’s size and placement relative to the base will remain fixed during each optimization run. This avoids ambiguity about whether a satisfactory result depends on an undisclosed scale or pose transformation. Motor-angle sequences will be indexed by path progress rather than time; the minimum implementation will not predict motor speed or stepping frequency.

**Scope exclusion:**  
The minimum application will not include full-body walking, balance, ground-contact forces, dynamics, actuator sizing, structural deformation, backlash, collision checking, manufacturing tolerances, or hardware control. Results represent preliminary kinematic leg designs and do not establish load-bearing capacity, walking stability, safety, or fabrication readiness.

**4\. Computational Methods and Software Tools**  
**4.1 Kinematics and continuous path evaluation**  
The target foot path will be resampled at approximately uniform arc-length intervals. For each candidate geometry, inverse kinematics will calculate the available joint configurations at each sampled position. The evaluator will track a compatible solution sequence through a selected working mode rather than independently selecting solutions at each point. Candidates will be rejected if the path is unreachable, violates enabled joint limits, or cannot be tracked continuously. Closed paths will additionally be checked for configuration consistency at the cycle boundary. Forward kinematics will reconstruct the endpoint from the calculated motor angles. Reconstruction residuals and loop-closure residuals will be recorded as numerical verification measures. Foot paths will be evaluated relative to a fixed chassis frame, the animation will demonstrate leg motion rather than simulate whole-robot locomotion.

**4.2 Singularity assessment**  
The implementation will derive and evaluate the differential kinematic relationship: A(q,x)p˙​=B(q,x)q˙​, where p is the 2D foot position and q contains the two actuated angles and dots denote time derivatives. Both relevant singularity conditions will be assessed using explicitly defined, appropriately normalized metrics. Their definitions and thresholds will be documented and checked against known singular configurations. This follows the need to distinguish forward and inverse kinematic singularities in mechanism optimization. The selected design will be re-evaluated on a denser path sampling than that used during optimization. This is sampled-path verification, not a proof of continuous feasibility between all samples.

**4.3 Optimization:**  
For the symmetric mechanism, the initial objective will be: min(x=\[d,a,b\]), L(x) \= 2a+2b, subject to complete sampled-path reachability, continuous motion in the selected working mode, specified geometry bounds, minimum singularity margins and optional joint-angle limits. The total moving-link length is used as a simple size proxy, it will not be described as the actual mechanism footprint or mass. This objective seeks a shorter-link design satisfying the prescribed foot task, it does not optimize load capacity, energy consumption, or walking performance.  
SciPy’s differential evolution will be the initial optimizer. It supports bounded and constrained optimization and does not require objective gradients. Because it is stochastic and may require many function evaluations, results will be evaluated across multiple random seeds under a fixed computational budget. No global-optimality guarantee will be claimed.

**4.4 Software architecture**  
The software stack is:  
Python and NumPy for geometric and numerical computation.  
SciPy for optimization.  
Matplotlib for plots and animation.  
PySide6 for a desktop graphics interface.  
pytest for automated numerical and regression tests.

The implementation will separate the kinematic solver, candidate evaluator, optimizer, and interface. This allows the core computations to be tested independently and enables an “Analyze current design” workflow before automatic optimization is complete.

**5\. Validation and Success Criteria**  
Validation will assess correctness, constraint handling, and design usefulness.

| Area | Proposed success criterion |
| :---- | :---- |
| Kinematic correctness | Analytical test configurations and loop-closure/FK reconstruction checks pass a documented numerical tolerance |
| Failure detection | Deliberately unreachable and known singular configurations are identified correctly |
| Motion continuity | Accepted paths show no unexplained working-mode changes or configuration jumps |
| Optimization reliability | Feasible solutions are obtained for predefined feasible benchmark tasks; success rates are reported across repeated seeds |
| Design improvement | Optimized feasible designs improve the size objective relative to a declared feasible baseline, or the absence of improvement is explained |
| Application completeness | Import, analysis, optimization, visualization, comparison, and export operate end to end |

**6\. Tentative Development Plan:**

| Week | Main activities | Deliverable |
| :---- | :---- | :---- |
| 1 | Finalize geometry conventions; implement FK/IK; build analytical tests | Tested kinematic core |
| 2 | Implement continuous path evaluation, rejection reasons, and singularity metrics | Working design-analysis engine |
| 3 | Integrate differential evolution; establish feasible baselines | Verified optimized result for one task |
| 4 | Develop interface, animation, diagnostic plots, and export | End-to-end application |
| 5 | Stepping path benchmark results and drafting report | Results tables and draft report |
| 6 | Resolve bugs, improve reproducibility, prepare demonstration | Final application and presentation |

