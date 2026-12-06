# Formal Mathematical Summary (from Lean 4 Proofs) & Code Mapping

All theorems below are machine-checked in Lean 4 (except where marked `[sorry]`).

---

## 1. Entropic Potential, Fisher Metric & Boundary Deceleration
* **Gaussian Error Potential (`shannon_entropy`, `physical_potential_deriv_from_shannon`):**
  For channel variance $\sigma^2(\theta) = C_0(1 - K(\theta)^2)$ and potential $V(\theta) = \gamma \cdot \frac{1}{2}\ln(2\pi e \sigma^2(\theta))$, physical constants $(2, \pi, e, C_0)$ cancel under differentiation:
  $$V'(\theta) = -\frac{\gamma K(\theta) K'(\theta)}{1 - K(\theta)^2}$$
  For 1D $V(x) = -\frac{1}{2}\ln(1 - x^2)$, $V'(x) = \frac{x}{1-x^2}$ and $V''(0) = 1$ (`entropic_potential_deriv`, `entropic_force_linear_near_zero`).
* **Pullback Fisher / Poincaré Metric (`correlation_metric`, `poincare_metric_tensor`, `pullback_correlation_metric`):**
  $$g(r) = \frac{1}{(1 - r^2)^2}, \qquad G(\theta) = \frac{K'(\theta)^2}{(1 - K(\theta)^2)^2}$$
* **Singularity Cancellation & Boundary Deceleration (`natural_gradient_singularity_free`):**
  Multiplying $G(\theta)^{-1} V'(\theta)$ cancels the $1/(1-K^2)$ blow-up:
  $$G(\theta)^{-1} V'(\theta) = -\gamma \frac{K(\theta)(1 - K(\theta)^2)}{K'(\theta)}$$
  The $(1 - K^2)$ factor naturally decelerates updates near the manifold boundary $|K| \to 1$.
  * **Code link:** Spherical reprojection in `kfinder_reproject_step` and `_engine_reproject_core` uses `r = (C * M).sum(...)`, `decel = (1.0 - r^2)`, and tangent step `(alpha * decel) * t_tan`.
* **Tikhonov Damping & Global Bounds (`damped_natural_gradient_stable`, `multidimensional_natural_gradient_stable`, `damped_force_globally_bounded`, `preconditioned_noise_variance_bound`):**
  Using $G_{\text{damped}} = G + \lambda I$ ($\lambda > 0$) eliminates the $K' \to 0$ saddle-point explosion, bounds the coefficient globally by $\left|\frac{ab}{a^2 + \lambda b^2}\right| \le \frac{1}{2\sqrt{\lambda}}$, and bounds preconditioned noise variance by $\sigma^2/\lambda^2$.

---

## 2. Discrete-Time Contraction & Input-to-State Stability (ISS)
* **Linearized Step (`linear_self_correction`, `linear_trajectory_safe_bounds`):**
  $x_{n+1} = x_n - \Delta t \cdot c \cdot x_n$ converges to $0$ and remains in $(-R, R)$ iff $\Delta t \cdot c < 2$.
* **Nonlinear Entropic Contraction (`entropic_nonlinear_discrete_stability`, `multidimensional_nonlinear_contraction_2d`, `multidimensional_entropic_contraction`):**
  On compact $[-R_0, R_0]$ ($R_0 < 1$), $f(x) = x - \frac{\Delta t \cdot \gamma x}{1 - x^2}$ is a strict $k$-contraction ($k < 1$) and maps $[-R_0, R_0] \to [-R_0, R_0]$ when $\Delta t \cdot \gamma < 2(1 - R_0^2)$.
* **Input-to-State Stability / Boundary Censorship (`input_to_state_stability`, `hypercubic_input_to_state_stability`, `stochastic_boundary_censorship`):**
  Under bounded external drift/noise $|g_n| \le B$, the perturbed trajectory $x_{n+1} = f(x_n) - \Delta t \cdot g_n$ stays inside $[-R_0, R_0] \subset (-1, 1)$ for all steps $n$ whenever:
  $$\Delta t \cdot B \le (1 - k) R_0$$
  * **Code link:** Motivates the ISS-damped centroid/variance adaptation $\alpha = \frac{w_{\text{sum}}}{w_{\text{sum}} + \text{prior\_weight}}$ in `kvars_reproject_step`, `kfinder_reproject_step`, and `_engine_reproject_core`.

---

## 3. Sherman-Morrison Inversion & Curl-Free Sandwiched Preconditioning
* **Rank-1 Operator Inversion (`sherman_morrison_identity`, `sliced_sherman_morrison_identity`):**
  For unit vector $u$ ($\langle u, u\rangle = 1$), $G(x) = \lambda x + \alpha \langle u, x\rangle u$ has exact inverse:
  $$H(y) = \frac{1}{\lambda} y - \frac{\alpha}{\lambda(\lambda + \alpha)} \langle u, y\rangle u$$
  which inverts block-diagonally across independent parameter slices.
  * **Code link:** Underpins `K-Vars` rank-1 precision/Mahalanobis scoring (`assign_and_weights` with `V_diag` + `rank1`, and `estimate_rank1_whitened`).
* **Non-Commutativity Generates Rotational Curl (`hybrid_metric_product_symmetric_iff_commute`, `hybrid_update_has_non_zero_curl`, `hybrid_update_is_non_conservative`, `adamw_has_non_zero_curl_on_coupled_loss`, `rms_sgd_curl_formula`):**
  * For symmetric $A, B$, $AB$ is symmetric iff $AB = BA$. Anisotropic diagonal preconditioning $D = \text{diag}(a, b)$ ($a \ne b$) on coupled losses ($H_{xy} \ne 0$) induces curl $(a - b)H_{xy} \ne 0$ (non-conservative flow).
  * Even isotropic RMS gradient scaling induces curl $-\frac{1}{2}s^3 (\nabla L \times H\nabla L)$ unless $\nabla L$ is an eigenvector of $H$.
* **Curl Elimination via Symmetric Sandwiching (`symmetric_sandwich_self_adjoint`, `sherman_morrison_sandwich_self_adjoint`, `adam_matrix_sandwich_fix`, `row_wise_channel_operator_is_symm`, `row_wise_block_matrix_has_zero_curl`):**
  Instead of non-symmetric $A H$ (or dual-pass Jordan $\frac{1}{2}(HA + AH)$), sandwiching any symmetric/rank-1 operator $H$ between symmetric square-root preconditioners $A^{1/2}$:
  $$S = A^{1/2} H A^{1/2}$$
  is strictly self-adjoint ($\langle Sx, y\rangle = \langle x, Sy\rangle$) both per-channel and across block-diagonal channels, guaranteeing **zero rotational curl**.
  * **Code link:** Directly justifies K-Vars' "Sandwiched Diagonal + Rank-1 Sherman-Morrison" covariance: $V_{\text{diag}}^{1/2} (I + \text{rank-1}) V_{\text{diag}}^{1/2}$ estimated in whitened space (`estimate_rank1_whitened` + `assign_and_weights`).

---

## 4. Smooth Ball Map, Tangent Transport & Spherical Holonomy
* **Origin Discontinuity vs. Smooth Softsign (`radial_metric_discontinuous_at_origin`, `smooth_softsign_deriv_at_zero`):**
  The directional radial tensor $T(x, y) = \frac{xy}{x^2 + y^2}$ has no limit at $(0, 0)$ ($0$ at origin vs. $1/2$ along $x=y$). The pseudo-absolute softsign $\psi(x) = \frac{x}{\sqrt{x^2 + \delta} + 1}$ ($\delta > 0$) removes the crease and is smooth at $0$ with $\psi'(0) = \frac{1}{\sqrt{\delta} + 1}$.
  * **Code link:** `to_softsign_ball` in `triton_utils.py`: $X / (\sqrt{\|X\|^2 + \delta s^2} + s)$, clamped inside $B^D$. (Poincaré barycenters use `einstein_midpoint_from_klein` via Klein coordinates.)
* **Tangent Space Projection (`sphere_vector_transport_orthogonal`):**
  $P = v - \langle u, v\rangle u$ ($\|u\|=1$) is strictly orthogonal to $u$ ($\langle u, P\rangle = 0$).
  * **Code link:** Used in `project_tangent_sphere` (multi-probe valley detection) and spherical reprojection (`t_tan = M - r * C`).
* **Non-Trivial Spherical Holonomy (`spherical_holonomy_is_non_trivial`):**
  Parallel transport around a 3-right-angle spherical loop yields net rotation $R(3\pi/2) \ne I$, proving static end-point projections suffer path-dependent drift and motivating ISS-damped manifold reprojection.

---

## 5. Additional RKHS / Theory Items (Mostly Unrelated to Clustering)
* **Proven:** `kernel_operator_injective`, `exist_cs_opt`, `rkhs_norm_minimizer_property` (any interpolant in an RKHS has norm $\ge$ the subspace minimum-norm interpolant).
* **Unproven `[sorry]`:** `rkhs_implicit_bias_gradient_flow` (1 `sorry` on ODE convergence), `superposition_sparsity_phase_transition` (`sorry`), `double_descent_benign_overfitting_bound` (`sorry`).


addendum due to errors from conciseness:

I have read and analyzed the Lean 4 code in full.

Here is the exact mathematical breakdown of what the Lean code proves, why the Python test failed with `AssertionError: rad < 0.20, got 0.481841`, and the precise structure of the entire theoretical framework.

---

### 1. Diagnosis of the Python Failure (`Theorem 2.3 Violation`)

The failure in `mf_test.py`:
```
Theorem 2.3 | Final Noise Radius under Drift: 0.481841 (Bound < 0.20)
AssertionError: rad < 0.20, got 0.481841
```
was caused by an **erroneous formulation of the test harness**, which did not match the conditions of Lean theorem `input_to_state_stability` / `exists_stable_dt_lambda`:

1. **Dimensional Scaling of Gaussian Noise:**
   The test generated noise via `torch.randn((1, 32)) * 0.10`. In $D = 32$ dimensions, the expected Euclidean norm of standard normal noise is:
   $$\mathbb{E}[\|\xi\|] \approx 0.10 \times \sqrt{32} \approx 0.5657$$
   Injecting disturbances with norm $B \approx 0.57$ into an exponential moving average update with step $\alpha = \frac{10}{10 + 5} = \frac{2}{3}$ produces a stationary state radius of:
   $$\mathbb{E}[\|C\|^2] = \frac{\alpha^2}{1 - (1 - \alpha)^2} \sigma^2 D = \frac{4/9}{8/9} (0.01 \times 32) = 0.16 \implies \|C\| \approx 0.40\text{--}0.48$$
2. **What Lean's Theorem Actually Proves:**
   In Lean, `input_to_state_stability` states that for an isolated $k$-contraction $f$ ($k < 1$) on a domain $[-R_0, R_0]$ under bounded noise $|g_n| \le B$:
   $$|x_{n+1}| \le |f(x_n)| + dt \cdot B \le k |x_n| + dt \cdot B$$
   The trajectory is guaranteed to remain bounded inside the ball of radius $R_0$ **if and only if** the disturbance satisfies:
   $$dt \cdot B \le (1 - k) R_0 \iff R_0 \ge \frac{dt \cdot B}{1 - k}$$
   In the Python test, setting an arbitrary threshold `assert rad < 0.20` violated this condition because the injected noise ($B \approx 0.57$) was larger than the stability envelope $(1 - k)R_0$ for $R_0 = 0.20$. To correctly test the theorem, either $B$ must be bounded such that $B \le \frac{(1 - k)R_0}{dt}$, or the asserted radius must be the theoretical bound $R_0$.

---

### 2. Comprehensive Structure of the Lean 4 Proofs

The Lean code builds a complete, machine-checked bridge from Shannon information theory to curl-free manifold optimization across four stages:

#### Stage 1: Information Potential & Singularity Cancellation
* **`physical_potential_deriv_from_shannon`:**
  Defines $V(\theta) = \gamma H(\sigma^2(\theta))$ where $H(\sigma^2) = \frac{1}{2}\ln(2\pi e \sigma^2)$ is the 1D Gaussian differential entropy and $\sigma^2(\theta) = C_0(1 - K(\theta)^2)$.
  The proof establishes that physical constants $(2, \pi, e, C_0)$ vanish identically under differentiation:
  $$V'(\theta) = -\gamma \frac{K(\theta) K'(\theta)}{1 - K(\theta)^2}$$
* **`pullback_correlation_metric`:**
  Pulls back the canonical correlation Fisher metric $g(r) = \frac{1}{(1 - r^2)^2}$ via parameter map $K(\theta)$, yielding:
  $$G(\theta) = \frac{(K'(\theta))^2}{(1 - K(\theta)^2)^2}$$
* **`natural_gradient_singularity_free`:**
  Inverting the Fisher metric analytically cancels the boundary singularity in the gradient:
  $$G(\theta)^{-1} V'(\theta) = -\gamma \frac{K(\theta)(1 - K(\theta)^2)}{K'(\theta)}$$
  The remaining factor $(1 - K^2)$ acts as a natural **boundary decelerator** as $|K| \to 1$.
* **`damped_natural_gradient_stable` & `damped_force_globally_bounded`:**
  Adds Tikhonov damping $\lambda > 0$ to $G$:
  $$G_{\text{damped}}^{-1} V' = -\gamma \frac{K K' (1 - K^2)}{(K')^2 + \lambda (1 - K^2)^2}$$
  As $K' \to 0$ (saddle point / plateau), the update smoothly vanishes instead of exploding. Furthermore, the algebraic lemma proves the coefficient is globally bounded for all $a, b$:
  $$\left|\frac{ab}{a^2 + \lambda b^2}\right| \le \frac{1}{2\sqrt{\lambda}}$$
* **`preconditioned_noise_variance_bound`:**
  Proves that preconditioned gradient noise covariance under damped metric $G + \lambda I$ is strictly bounded by $\frac{\sigma^2}{\lambda^2}$, preventing noise explosion.

---

#### Stage 2: Discrete Stability, ISS, and Boundary Censorship
* **`linear_self_correction` & `linear_trajectory_safe_bounds`:**
  The 1D Euler discretization $x_{n+1} = (1 - dt \cdot c) x_n$ converges to $0$ and remains within $(-R, R)$ iff $dt \cdot c < 2$.
* **`entropic_potential_deriv` & `entropic_force_linear_near_zero`:**
  For $V(x) = -\frac{1}{2}\ln(1 - x^2)$, $V'(x) = \frac{x}{1 - x^2}$ and $V''(0) = 1$, formally proving that the restoring force simplifies to standard linear weight decay near the origin.
* **`entropic_nonlinear_discrete_stability`:**
  On compact $[-R_0, R_0] \subset (-1, 1)$, the nonlinear map $f(x) = x - dt \frac{\gamma x}{1 - x^2}$ is a strict contraction mapping $[-R_0, R_0]$ into itself whenever $dt \cdot \gamma < 2(1 - R_0^2)$, with explicit contraction factor $k < 1$.
* **`input_to_state_stability` & `stochastic_boundary_censorship`:**
  Under persistent bounded noise $|g_n| \le B$, the discrete trajectory stays inside $[-R_0, R_0] \subset (-1, 1)$ for all $n$ provided $dt \cdot B \le (1 - k)R_0$.
* **`hypercubic_input_to_state_stability`:**
  Extends coordinate-wise ISS to multi-dimensional hypercubes $[-R_0, R_0]^n$.

---

#### Stage 3: Operator Inversion & The Sherman-Morrison Identity
* **`sherman_morrison_identity` & `sliced_sherman_morrison_identity`:**
  Proves analytic operator inversion on real Hilbert spaces for rank-1 perturbations:
  $$G(x) = \lambda x + \alpha \langle u, x\rangle u \implies G^{-1}(y) = \frac{1}{\lambda} y - \frac{\alpha}{\lambda(\lambda + \alpha)} \langle u, y\rangle u \quad (\|u\|=1)$$
  Proves this inversion holds independently across coordinate slices on product spaces $E_1 \times E_2$.

---

#### Stage 4: Geometric Metrics, Holonomy, and Curl Elimination
* **`radial_metric_discontinuous_at_origin`:**
  Proves that the Cartesian directional tensor $T(x, y) = \frac{xy}{x^2 + y^2}$ has **no limit** at $(0, 0)$ ($T(0,0) = 0$, but along $x=y$, $T \to 1/2$).
* **`smooth_softsign_deriv_at_zero`:**
  Proves that the pseudo-absolute softsign $\psi(x) = \frac{x}{\sqrt{x^2 + \delta} + 1}$ resolves this metric crease and is differentiable at the origin with $\psi'(0) = \frac{1}{\sqrt{\delta} + 1}$.
* **`spherical_holonomy_is_non_trivial`:**
  Proves that parallel transport along a spherical triangle with 3 right angles produces net rotation $R(3\pi/2) \ne I$, proving path-dependent drift under naive updates.
* **`sphere_vector_transport_orthogonal`:**
  Proves $P = v - \langle u, v\rangle u$ is strictly orthogonal to unit vector $u$.
* **Rotational Curl Theorems (`adamw_has_non_zero_curl_on_coupled_loss`, `rms_sgd_curl_formula`, `rms_sgd_has_non_zero_curl`):**
  * Matrix product $AB$ is symmetric iff $AB = BA$.
  * Anisotropic diagonal scaling $D = \text{diag}(a, b)$ ($a \ne b$) on coupled loss ($H_{xy} \ne 0$) produces non-symmetric Jacobian with curl $(a - b)H_{xy} \ne 0$.
  * Scalar RMS gradient scaling produces curl $-\frac{1}{2} s^3 [\nabla L \times (H \nabla L)] \ne 0$ unless $\nabla L$ is an eigenvector of $H$.
* **The Symmetrization & Sandwich Fixes (`symmetric_sandwich_self_adjoint`, `adam_matrix_sandwich_fix`, `sherman_morrison_sandwich_self_adjoint`, `row_wise_block_matrix_has_zero_curl`):**
  * Proves that Jordan symmetrization $S = \frac{1}{2}(AH + HA)$ is symmetric.
  * Proves that symmetric sandwiching $S = A^{1/2} H A^{1/2}$ is strictly self-adjoint for general operators, matrices, and Sherman-Morrison rank-1 filters, **eliminating rotational curl** across channels and globally on block-diagonal systems.
