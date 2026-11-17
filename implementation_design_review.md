# Five-Bar Implementation Design Review

## 6. Places where independent implementations could diverge

These remain unclear or internally inconsistent after reconciling the specification with the public types.

1. **Tangent roots produce `sign(0)`, but zero is forbidden by the branch contracts.**  
   IK and FK both become tangent at valid mathematical boundaries, yet `ik_modes` and `fk_branches` are documented as containing only \(-1,+1\). One engineer might retain tangent roots with zero, another discard them, and another classify them with an epsilon. That changes reachability, candidate counts, mode mismatches, and feasibility. [spec.md:57–69](spec.md#L57-L69) [spec.md:85–95](spec.md#L85-L95) [types.py:247–254](src/five_bar/types.py#L247-L254)

2. **Coincident-circle degeneracies contradict the “at most two/four roots” model.**  
   If \(E=F\), the FK circles are coincident and have infinitely many intersections. Likewise, \(P=H\) with \(a=b\) makes an IK chain’s circles coincident. No rejection or special-case policy is given.

3. **The FK “tracked branch” is not concretely defined or stored.**  
   Path tracking stores the requested IK mode, but `PathEvalReport` has no per-sample \(\sigma_{\mathrm{FK}}\). An implementer could invent an invalid mode-to-FK-sign mapping instead of carrying the sign computed from the original IK geometry. [spec.md:224–231](spec.md#L224-L231) [types.py:315–357](src/five_bar/types.py#L315-L357)

4. **Penalty evaluation is undefined when no requested branch exists.**  
   At an unreachable or mode-missing sample, there may be no selected \(q,\phi,\mu\), or FK root. Nevertheless, the penalty asks for margins, limits, and residuals, while the report expects per-sample arrays of length \(N\). Early exit, partial-prefix evaluation, alternate-branch substitution, NaNs, and sentinel values would produce different scores. [spec.md:211–218](spec.md#L211-L218) [spec.md:257–270](spec.md#L257-L270) [types.py:295–337](src/five_bar/types.py#L295-L337)

5. **The angle-step metric is not precisely defined.**  
   “The step” could mean the maximum absolute wrapped step over \(q_1,q_2\), separate per-joint checks, or a vector norm. The most natural scalar report is
   \[
   \max_{k,j}\left|\operatorname{wrap}(q_{k+1,j}-q_{k,j})\right|,
   \]
   but the specification does not say this explicitly. [spec.md:215–222](spec.md#L215-L222)

6. **Step failure has no corresponding violation term.**  
   Excessive angle step makes a design infeasible, but the penalty table contains no `step` term or weight. One implementation might correctly use only the base penalty plus other listed terms; another might add a step penalty and thereby change optimization rankings. A step-only failure can otherwise have no severity-sensitive violation signal. [spec.md:215–218](spec.md#L215-L218) [spec.md:257–281](spec.md#L257-L281)

7. **“Approximately uniform arc-length” is not a complete resampling algorithm.**  
   Unspecified details include piecewise-linear interpolation, rounding of \(N\), mandatory endpoint inclusion, closing-segment treatment, repeated input points, zero-length paths, and an already-duplicated closing point. Whether “5× denser” means spacing divided by five or approximately five times as many points can also change sample placement. [spec.md:203–207](spec.md#L203-L207) [spec.md:220–222](spec.md#L220-L222)

8. **Closed-path angular closure is underspecified.**  
   It is unclear whether “mode preserved” adds anything beyond both endpoint samples matching the requested mode. A wrapped final step can be small even when unwrapped angles differ by \(2\pi\); the specification does not say whether such winding is acceptable. [spec.md:220–222](spec.md#L220-L222)

9. **Joint-limit checks do not say wrapped versus unwrapped \(q\).**  
   Both representations are public. They disagree after a full revolution or at angle wrapping, so feasibility can differ unless limits are explicitly assigned to one representation. [spec.md:233–235](spec.md#L233-L235) [types.py:315–318](src/five_bar/types.py#L315-L318)

10. **Residual aggregation and tolerance boundary are ambiguous.**  
    “Sum of excess FK/loop residuals” could mean summing excesses over every sample and loop equation, or adding the excesses of the two reported maxima. “Below tolerance” also leaves strict `<` versus inclusive `<=` open at exact equality. [spec.md:224–231](spec.md#L224-L231) [spec.md:268](spec.md#L268)

11. **It is unclear whether \(y<0\) is a hard constraint.**  
    It is stated as the operating convention, but no path-feasibility check or violation term enforces it, and `TaskPath` accepts finite points with nonnegative \(y\). One implementation could reject such paths while another evaluates them normally. [spec.md:18](spec.md#L18) [types.py:130–138](src/five_bar/types.py#L130-L138)

12. **Dense-verification failure has no selection semantics.**  
    If the optimization-density report is feasible but the denser verification is not, the specification does not say whether to mark the run unsuccessful, select the next-best design, or merely return the failed verification report. `OptimizationResult.success` only says that a seed produced a feasible design. [spec.md:201](spec.md#L201) [spec.md:299](spec.md#L299) [types.py:374–391](src/five_bar/types.py#L374-L391)

13. **Candidate ordering is unspecified despite being publicly observable.**  
    `KinematicsResult` exposes candidate arrays and `selected_index`, but no ordering is prescribed for left/right IK combinations or the two FK roots. Geometry selected by signs can agree while serialized indices and arrays differ. [types.py:247–256](src/five_bar/types.py#L247-L256)

14. **Custom violation weights are not validated.**  
    The public configuration does not enforce required keys, finite values, or nonnegativity. Negative custom weights can invalidate the guarantee that every infeasible candidate loses to every feasible one. [types.py:169–170](src/five_bar/types.py#L169-L170) [types.py:185–207](src/five_bar/types.py#L185-L207) [spec.md:245–255](spec.md#L245-L255)

15. **Some public output and optimization details remain non-reproducible.**  
    `rejection_reasons` must be stable and sorted, but no allowed reason-code vocabulary is defined. The optimizer also has a “fixed budget” without specifying population, iteration/evaluation limits, convergence tolerances, polishing, or tie-breaking among equal-length designs. These choices can produce different externally visible results while remaining nominally compliant. [types.py:310–313](src/five_bar/types.py#L310-L313) [spec.md:285–299](spec.md#L285-L299)

The highest-priority clarifications are **tangent/degenerate-root policy, explicit FK branch tracking, missing-sample penalty semantics, resampling rules, and the angle-step metric**; those directly change both feasibility and optimization rankings.

---

## Act On

### 1. Correct the mathematical gates and complete the branch/degeneracy contract

**Raised by:** Reviewers 1 and 2; absolute-orientation test gap raised by Reviewer 2.  
**Why act:** A mathematically correct implementation currently cannot pass all required tests.

- **The `det_B` gate is wrong.**  
  Since \(B=a\widetilde B\) and these are \(2\times2\) matrices,

  \[
  \boxed{\det B=a^2\det\widetilde B}
  \]

  not \(a\det\widetilde B\). For example, with \(a=90,\det\widetilde B=0.12\), the correct determinant is \(972\), while the test expects \(10.8\). Fix [Task 01:77](tasks/task_01_kinematics.md#L77).

- **Coincident equal circles are unrepresentable.**  
  The root contract allows zero, one, or two roots, but \(L=0,r_0=r_1\) has infinitely many. This is reachable through FK when \(E=F\), and through IK when \(P=H\) and \(a=b\). Returning an empty array would incorrectly report “unreachable.” Define an explicit indeterminate/singular outcome or exception and its evaluator classification. [Task 01:18–28](tasks/task_01_kinematics.md#L18-L28) [types.py:247–254](src/five_bar/types.py#L247-L254)

- **Internal tangency needs an explicit gate.**  
  \(L=|r_0-r_1|>0\) must return one root. The current containment test uses concentric unequal circles and does not exercise ordinary internal tangency. [Task 01:38–45](tasks/task_01_kinematics.md#L38-L45)

- **FK tangency still lacks a branch-label policy.**  
  Task 01 assigns `+1` to a tangent **IK chain**, but tangent FK also has cross product zero. Specify its `sigma_FK` and reconstruction behavior instead of letting selection fail because no `±1` label matches. [Task 01:24–28](tasks/task_01_kinematics.md#L24-L28)

- **Normalize the exact `atan2` branch cut.**  
  NumPy returns `-π` for the antipodal negative direction, violating the required \((-\pi,\pi]\). Map an exact `-π` result to `+π`, and test both `angle_diff(π,0)` and `angle_diff(-π,0)` or equivalent antipodal pairs. [spec.md:23–25](spec.md#L23-L25) [Task 01:40–41](tasks/task_01_kinematics.md#L40-L41)

- **The FK sign tests are partly self-referential.**  
  Opposite labels and selecting by a previously returned label still pass if every FK label is flipped. Add a literal orientation test: for \(E=(0,0),F=(1,0)\), the upper root must be `+1`, the lower root `-1`. The claim that any sign flip fails the gates is currently unsupported. [Task 01:52–55](tasks/task_01_kinematics.md#L52-L55) [Task 01:87](tasks/task_01_kinematics.md#L87)

- **Make mirror-branch tracking explicit.**  
  IK mode \((\sigma_L,\sigma_R)\) does not determine \(\sigma_{\mathrm{FK}}\). During reconstruction, compute

  \[
  \sigma_{\mathrm{FK}}^{*}
  =\operatorname{sign}\big((F-E)\times(P_{\text{target}}-E)\big)
  \]

  from the tracked IK geometry, then select the FK root with that sign. Do not substitute either IK sign. [Task 02:29](tasks/task_02_evaluator.md#L29)

---

### 2. Rewrite the evaluator’s sampling, continuity, and failed-sample rules before implementing it

**Raised by:** Reviewers 1 and 2; invalid per-sample representation raised by Reviewer 1.  
**Why act:** Several required outcomes are impossible under the specified resampler, and continuity currently cannot be represented in the penalty.

#### The resampler drops real open-path endpoints

For path length \(L\) and spacing \(h\), the last grid position is \(\lfloor L/h\rfloor h\le L\). The stated endpoint rule therefore includes the exact endpoint only when it was already on the grid.

A 205 mm line at 10 mm spacing samples \(0,\ldots,200\) and omits 205 mm. An unreachable or singular endpoint can remain invisible at every density. Always append an open path’s exact endpoint when it is not already sampled, or explicitly justify a different task-domain contract. [Task 02:18](tasks/task_02_evaluator.md#L18)

#### Multiple test expectations were calculated without mandatory resampling

- **Continuity rejection:** the stated endpoint-to-endpoint path is approximately 141.421356 mm long and produces **29 samples**. Both reviewers independently calculated a maximum adjacent step of approximately **6.69221°**, not 104.06°. The asserted `continuity` rejection will not occur. The 104° value is essentially total endpoint motion, not the largest adjacent-sample step. [Task 02:104](tasks/task_02_evaluator.md#L104)

- **Closed ellipse:** Reviewer 1 found that the stated 72-point ellipse resamples to **26 points**, with closing-step components approximately \([-1.2954°,+1.0128°]\), not the asserted 0.71°. The expected value appears to come from the original 72 input vertices. [Task 02:102](tasks/task_02_evaluator.md#L102)

- **Dense tangent verification:** I independently confirmed that the stated start-to-tangent distance is **33.455012875 mm**. The specified grids end at arc position **30 mm** for 5 mm spacing and **33 mm** for 1 mm spacing. Neither lands on the tangent endpoint, so the claimed dense-only failure does not occur. Reviewer 2 calculated the dense minimum \(\mu_1\approx0.158234\), above the 0.05 threshold. [Task 02:131](tasks/task_02_evaluator.md#L131)

- **Singular-path sample count:** the gate describes three samples, but the mandatory 5 mm grid produces seven and generally hits neither the supplied midpoint nor the tangent endpoint. [Task 02:84](tasks/task_02_evaluator.md#L84)

All expectations should be generated from the actual resampled points, with fixtures deliberately constructed to place intended events on sample positions.

#### `continuity` is missing from the penalty schema

`continuity` is a rejection reason, but there is no corresponding violation or weight:

- Adding it makes `penalty_from_violations` reject an unknown key.
- Omitting it violates the requirement that every infeasible verdict have a nonzero violation.
- A step-only failure otherwise has no severity-sensitive penalty signal.

Define an excess-wrapped-step violation, include the \(N-1\rightarrow0\) step, and assign a finite nonnegative weight. [spec.md:257–281](spec.md#L257-L281) [types.py:47–56](src/five_bar/types.py#L47-L56) [Task 02:45](tasks/task_02_evaluator.md#L45) [Task 02:139](tasks/task_02_evaluator.md#L139)

#### Failed samples have no valid report representation

Unreachable or mode-missing samples have no tracked \(q,P,\mu_1,\mu_2\), but the report requires all arrays to have length \(N\). NaNs violate the documented margin range and poison ordinary minima; zeros fabricate safe-looking or unsafe-looking measurements; truncation violates the shape contract.

Add a validity mask and explicit missing-value semantics. Define aggregation over valid samples and the empty-valid-set case for every margin, residual, and limit term. [types.py:295–357](src/five_bar/types.py#L295-L357) [Task 02:27–31](tasks/task_02_evaluator.md#L27-L31)

#### Zero-length path behavior is contradictory

Two coincident reachable points can have valid IK, positive margins, zero angle steps, and no listed violations. Nevertheless, the optimizer gate requires failure. Either:

- reject zero-total-length paths explicitly with a documented reason and penalty, or
- accept that a stationary path is kinematically feasible and remove that gate.

Do not hide an undocumented special case inside the optimizer. [types.py:130–138](src/five_bar/types.py#L130-L138) [Task 03:70](tasks/task_03_optimizer.md#L70)

---

### 3. Repair public result contracts that cannot serve their required consumers

**Raised by:** Reviewers 1 and 2; deep-copy conflict independently found by the lead.  
**Why act:** These interfaces lack information that no implementation can reconstruct locally.

- **Failure export has no guaranteed source for rejection reasons.**  
  When no feasible design exists, the optimizer may return `report=None`, NaN design rows, and infinite objectives. Yet the end-to-end application must export an infeasibility reason, violations, margins, and sampled data. Retain the best-scoring infeasible design and its full report on failure. [types.py:374–403](src/five_bar/types.py#L374-L403) [Task 04:127](tasks/task_04_ui_app.md#L127)

- **Nonfinite failure values need a JSON policy.**  
  NaN and Infinity are not standard JSON values. Serialize them as `null` or another documented representation rather than relying on nonstandard JSON extensions. **Raised by Reviewer 2.**

- **`plot_margins(report)` lacks the configured thresholds.**  
  `report.mu1_min` and `mu2_min` are observed path minima, not `EvalConfig` thresholds. Passing only the report makes custom threshold lines impossible. Pass the config or store thresholds in the report; preferably rename the observed-minimum properties to remove the naming collision. [types.py:359–365](src/five_bar/types.py#L359-L365) [Task 04:45](tasks/task_04_ui_app.md#L45)

- **`plot_comparison` cannot reconstruct link geometry.**  
  Two reports contain \(2a+2b\), but not separate \(d,a,b\). Pass both `MechanismParams` objects as well as their reports. [Task 04:46](tasks/task_04_ui_app.md#L46)

- **`plot_mechanism(params,q)` has a mirror ambiguity.**  
  Given only \(q\), FK still has two possible foot roots. Pass the tracked foot or FK branch. **Raised by Reviewer 2.** [Task 04:44](tasks/task_04_ui_app.md#L44)

- **The default weights mapping breaks the required deep-copy test.**  
  I verified that `copy.deepcopy(MappingProxyType(...))` raises:

  ```text
  TypeError: cannot pickle 'mappingproxy' object
  ```

  Therefore a normal `copy.deepcopy(EvalConfig())` can fail before the optimizer’s non-mutation assertion runs. A fresh ordinary dictionary via `default_factory` is simpler and compatible with the stated test; the optimizer must then treat it as read-only by convention. [types.py:47–56](src/five_bar/types.py#L47-L56) [types.py:185](src/five_bar/types.py#L185) [Task 03:71](tasks/task_03_optimizer.md#L71)

---

### 4. Enforce the assumptions behind penalty dominance

**Raised by:** Reviewers 1 and 2.  
**Why act:** The proof is valid for finite nonnegative weights, but the public configuration accepts values that destroy it.

With default bounds, \(L_{\max}=640\). Take \(a=b=500\), so:

\[
L=2000,\qquad
v_{\text{bounds}}=(500-200)+(500-120)=680.
\]

Set `w_bounds=-2`, leave other applicable violations zero, and the formula gives:

\[
P=640+1000-2(680)+0.01(2000)=300.
\]

That infeasible candidate scores below the largest feasible default-bounds design, whose length is 640. This configuration is currently accepted. [types.py:185–207](src/five_bar/types.py#L185-L207)

The exact “valid large-link” scenario also breaks under custom weights. If bounds are expanded so \(a=b=500\) is feasible, then \(L_{\max}\ge2000\). With \(L_{\max}=2000\), an infeasible length-300 candidate with one unit of reach violation and `w_reach=-4000` receives:

\[
P=2000+1000-4000+3=-997<2000.
\]

Require:

- exact recognized weight keys;
- every weight finite and nonnegative;
- every violation finite and nonnegative;
- finite positive residual tolerances;
- finite positive sample spacing and finite verification density.

The current tolerance and spacing validation also admits some NaN/infinite configurations. [types.py:187–207](src/five_bar/types.py#L187-L207)

---

### 5. Close the proposal-to-contract traceability gaps

**Raised by:** Lead cross-check, supported by both reviewers’ diagnostic/export findings.  
**Why act:** Some promised inputs and outputs exist only as unused fields, while several validation criteria have no effective executable gate.

#### Section 3 — every Inputs/Computations/Outputs row

Source: [proposal.md:21–35](proposal.md#L21-L35).

| Proposal row | Coverage | Finding |
|---|---|---|
| **Task input** | **Mostly covered** | `TaskPath`, CSV loading, and built-in open/closed examples exist. CSV import has no documented way to supply the `closed` flag; the in-memory loader has one, but the disk format/UI workflow does not. [Task 04:32–34](tasks/task_04_ui_app.md#L32-L34) |
| **Mounting input** | **Partial** | Fixed chassis coordinates and `d_bounds` exist in the core. The GUI design panel does not expose permitted base-spacing bounds. [Task 04:56](tasks/task_04_ui_app.md#L56) |
| **Design constraints** | **Partial** | Working mode, thresholds, limits, and all bounds exist in `EvalConfig`; the GUI omits editable link-length and base-spacing bounds. [types.py:173–185](src/five_bar/types.py#L173-L185) |
| **Computational functions** | **Specified but blocked** | Every function is assigned to Tasks 01–03, but the mathematical, resampling, continuity, and failure-state defects above prevent a correct implementation from satisfying all gates. |
| **Design outputs** | **Covered for successful runs** | `OptimizationResult.x` contains \([d,a,b]\), and JSON export includes the design vector. Failure-result representation remains unresolved. [types.py:376–379](src/five_bar/types.py#L376-L379) |
| **Motion outputs** | **Partial** | The report has \(N\times2\) motor angles and CSV has normalized progress. Closed-path `progress=1` on the nonduplicated last sample is not true cumulative arc-length progress; wrapped versus unwrapped exported motor commands also needs a decision. [Task 04:36](tasks/task_04_ui_app.md#L36) |
| **Analysis outputs** | **Partial** | Feasibility, residuals, margins, objective, and runtime fields exist. The JSON contract omits runtime and both reconstruction residuals, and the GUI gates do not require displaying them. [types.py:327–355](src/five_bar/types.py#L327-L355) [types.py:384–385](src/five_bar/types.py#L384-L385) |
| **Visual outputs** | **Partial** | Animation, overlays, diagnostics, and comparison are requested, but two plotting signatures lack necessary inputs and animation/comparison behavior has no substantive gate. [Task 04:44–47](tasks/task_04_ui_app.md#L44-L47) |
| **Export** | **Partial** | Successful-run geometry and sampled motion are covered. Failure reasons are not guaranteed to be retained, nonfinite JSON is undefined, and the export does not clearly expose the dense-verification verdict. [Task 04:35–38](tasks/task_04_ui_app.md#L35-L38) |

#### Section 5 — every Validation Criterion

Source: [proposal.md:61–71](proposal.md#L61-L71).

| Proposal criterion | Coverage | Finding |
|---|---|---|
| **Kinematic correctness** | **Partial** | Strong analytical and round-trip tests exist, but the `det_B` assertion is wrong, absolute FK orientation is not tested, and degenerate circle behavior is incomplete. |
| **Failure detection** | **Partial** | Ordinary unreachable and singular cases are present, but coincident circles and nonzero-center internal tangency lack gates; the dense tangent and singular-path fixtures do not produce their claimed samples. |
| **Motion continuity** | **Partial** | Wrapped-step and closed-boundary fields exist. The main continuity test uses total endpoint change rather than adjacent steps, and no gate proves that a bad closed-cycle boundary is actually rejected. |
| **Optimization reliability** | **Partial** | There is one feasible benchmark and per-seed arrays. No required multiseed benchmark reports an actual success rate, and JSON export omits the per-seed outcomes. [types.py:386–391](src/five_bar/types.py#L386-L391) [Task 03:41–47](tasks/task_03_optimizer.md#L41-L47) |
| **Design improvement** | **Covered with one caveat** | Baseline objective and signed improvement are tested, including negative improvement. Explicitly validate that the declared baseline is feasible; otherwise a penalty-valued baseline can make “improvement” misleading. [Task 03:24](tasks/task_03_optimizer.md#L24) [Task 03:49–56](tasks/task_03_optimizer.md#L49-L56) |
| **Application completeness** | **Partial** | Import/analyze/export and figure-construction tests exist, but the end-to-end gate does not exercise animation, real comparison content, background optimization/progress, or failure export with a guaranteed diagnostic report. [Task 04:122–134](tasks/task_04_ui_app.md#L122-L134) |

## Consider

### 1. Separate “found feasible at optimization density” from “passed verification”

**Raised by:** Reviewer 1.  
**Category rationale:** This is an API-semantics decision, but the current behavior is explicitly tested rather than accidental.

The current contract allows `success=True` while `verified_report.feasible=False`. Keeping the candidate and both reports is useful and honest, but exporting an unqualified feasible verdict is not. Either derive overall success from dense verification or expose two clearly named states such as `found_feasible` and `verified_feasible`. [Task 03:62–64](tasks/task_03_optimizer.md#L62-L64)

### 2. Simplify the hot path to signed, vectorized NumPy roots

**Raised by:** Reviewers 1 and 2.  
**Tradeoff:** This should reduce per-sample allocation without sacrificing the general all-candidate diagnostics API.

`KinematicsResult` is the main over-engineered abstraction: one class combines two different operations, optional selected duplicates, unused empty arrays, and partially enforced invariants. The evaluator should not construct one for every path sample.

For a chain with requested sign \(\sigma\), compute the desired knee directly on an \((N,2)\) array:

\[
e=(P-H)/L,\quad n=(-e_y,e_x),
\]
\[
x=\frac{a^2-b^2+L^2}{2L},\qquad
h=\sqrt{\max(0,a^2-x^2)},
\]
\[
\boxed{K=H+xe+\sigma hn}.
\]

The \(\sigma hn\) term directly implements the specified working-mode sign. FK can similarly select its signed mirror root directly. Keep a general circle solver for diagnostics, but let fixed-mode evaluation operate on arrays of \(P,E,F,q,\mu_1,\mu_2\). [types.py:225–292](src/five_bar/types.py#L225-L292)

Additional simplifications:

- Derive selected candidates by indexing rather than duplicating `q/E/F/p` alongside candidate arrays.
- Store unwrapped `q`; compute `q_wrapped` with a vectorized property only when needed.
- Keep `p` and `p_target` only if one is explicitly actual FK output and the other desired input; otherwise they are redundant.
- Do **not** replace every dataclass with raw arrays. `MechanismParams`, `EvalConfig`, and top-level reports are useful system boundaries.

### 3. Make immutability real or stop implying it

**Raised by:** Lead.  
Frozen dataclasses do not freeze NumPy buffers or custom mutable weight dictionaries. Arrays are only documented as read-only, and `np.asarray` may retain external aliases. Either enforce read-only arrays with `setflags(write=False)` and copy boundary inputs, or simplify the documentation and treat mutation as forbidden by convention. [types.py:6–9](src/five_bar/types.py#L6-L9) [types.py:130–138](src/five_bar/types.py#L130-L138)

## Noted

### Checks that withstand scrutiny

- **The differential-kinematics signs are correct.**  
  With \(u_i=(P-K_i)/b\),

  \[
  u_i\cdot\dot K_i
  =a[-\cos\phi_i\sin q_i+\sin\phi_i\cos q_i]\dot q_i
  =a\sin(\phi_i-q_i)\dot q_i.
  \]

  Thus \(A\dot P=B\dot q\) has the stated signs. [spec.md:112–163](spec.md#L112-L163)

- **The singularity formulas are correct away from degeneracies:**

  \[
  \mu_1=\min_i|\sin(\phi_i-q_i)|,\qquad
  \mu_2=|\det A|=|\sin(\phi_2-\phi_1)|.
  \]

  The warning not to substitute `sigma_min(A)` for \(\mu_2\) is also correct.

- **Circle edge behavior, apart from coincident equal circles:**

  | Condition | Correct result |
  |---|---|
  | \(L=0,r_0\ne r_1\) | No roots |
  | \(L=0,r_0=r_1\) | Infinitely many; must be special-cased |
  | \(L>r_0+r_1\) or \(L<|r_0-r_1|\) | No roots |
  | \(L=r_0+r_1\) | One external-tangency root |
  | \(L=|r_0-r_1|>0\) | One internal-tangency root |
  | Otherwise | Two roots |

  With \(e=(c_1-c_0)/L\), external tangency gives \(c_0+r_0e\). Internal tangency gives \(c_0+r_0e\) when \(r_0>r_1\), and \(c_0-r_0e\) when \(r_1>r_0\).

- **The FK mirror signs are consistent.**  
  Writing the roots as \(P=E+(L/2)e\pm hn\) gives cross products \(\pm Lh\), so distinct mirrors have opposite \(\sigma_{\mathrm{FK}}\).

- **The closed-path index itself is correct.**  
  With samples `0..N-1` and no repeated first point, the boundary is exactly:

  ```python
  delta = angle_diff(q[0], q[N - 1])
  boundary_step_deg = rad2deg(max(abs(delta)))
  ```

  Interior steps use `q[1:] - q[:-1]` through `angle_diff`; the boundary must not be omitted or replaced by an already duplicated endpoint. The defect is the test fixture/expected value, not the \(N-1\rightarrow0\) index. [Task 02:18](tasks/task_02_evaluator.md#L18) [Task 02:45](tasks/task_02_evaluator.md#L45)

- **Default penalty dominance is valid.**  
  For finite nonnegative weights and violations,

  \[
  P\ge L_{\max}+1000+0.01L>L_{\max}\ge L_{\text{feasible}}.
  \]

  Zero weights do not break this. If \(a=b=500\) is evaluated under default bounds, its bounds-only penalty is **681,660**, not a low score. If bounds are expanded to make it feasible, \(L_{\max}\) rises to at least 2000 and the same proof still holds.

## Dismissed

- **“The default weights let an infeasible design beat a valid \(a=b=500\) design.”**  
  Dismissed under the default or any fixed nonnegative-weight configuration. The comparison is invalid if the large design is called feasible while ignoring the bounds used to compute \(L_{\max}\). Negative custom weights are the real defect.

- **“The core Jacobian has a trigonometric sign error.”**  
  Dismissed. The sine differences and determinant signs are correct. The actual algebra error is the test’s linear rather than quadratic scaling of `det_B`.

- **“The closed boundary has an off-by-one error.”**  
  Dismissed. \(N-1\rightarrow0\) is the correct nonduplicated-cycle edge. The ellipse expectation is wrong because it bypasses mandatory resampling.

- **“All dataclasses are academic overhead and should become arrays.”**  
  Dismissed as too broad. Boundary validation and report metadata are useful. The combined per-query `KinematicsResult` and duplicated per-sample representations are the worthwhile simplification targets.

## Agreement Map

- **Strong consensus:** Both reviewers independently identified the wrong determinant gate, negative-weight dominance failure, dropped open endpoint, resampling-invalid continuity/verification tests, missing continuity violation, coincident-circle failure, zero-length-path contradiction, missing failure report, insufficient diagnostic arguments, `atan2` endpoint violation, and the `KinematicsResult` complexity problem.
- **Reviewer 1 only:** Missing per-sample failure representation, coarse-success/dense-failure semantics, and additional numerical contradictions in the ellipse and three-sample singular-path gates. These were credible; the first two are reflected as **Act On** and **Consider**, respectively.
- **Reviewer 2 only:** Self-referential absolute FK-sign tests, mirror ambiguity in `plot_mechanism`, and nonstandard NaN/Infinity JSON. These have concrete execution paths and are included as **Act On**.
- **Lead additions:** The `MappingProxyType` deep-copy failure, insufficient UI exposure of bounds, missing runtime/residual reporting, absent multiseed success-rate reporting, path-progress semantics, and the full Section 3/Section 5 coverage matrices.
- **Disagreement:** Reviewer 1 classified zero-length paths as a warning; Reviewer 2 called them critical. I side with **Act On** because the current rules can accept exactly the case the required optimizer gate says must fail.
- **Overall verdict:** **Do not start implementation against these documents unchanged.** The ordinary, nondegenerate kinematic equations are sound, and the default penalty proof is sound. The blockers are inconsistent executable contracts, incomplete degeneracy/failure semantics, insufficient report data, and tests whose numerical fixtures contradict mandatory resampling.
