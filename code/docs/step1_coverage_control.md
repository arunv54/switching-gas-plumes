# Step 1 — Technical Description

## Project idea

This project studies decentralized multi-robot environmental monitoring. A team of N = 10 mobile robots is deployed in a bounded planar workspace Q ⊂ ℝ² that contains two static gas-plume leaks. The leak intensity is modeled as an importance (density) field φ: Q → ℝ⁺, given by an isotropic two-component Gaussian mixture on top of a constant background floor: φ(q) = ε + Σᵢ₌₁² wᵢ · exp(−‖q − μᵢ‖² / 2σᵢ²). Here μᵢ ∈ ℝ² is the center of plume i, σᵢ² is its spread (a single variance per plume, so the plumes are round), wᵢ is its relative strength, and ε > 0 keeps the density positive everywhere, so robots far from either plume still help cover the area. The weights are adjustable parameters and are currently set equal (w₁ = w₂). The team positions itself using Lloyd's-algorithm-based coverage control: each robot moves to place more sensing effort where φ is high. In the full project the plume parameters (μ₁, σ₁², μ₂, σ₂²) are not known ahead of time. The robots estimate them online by fusing their local concentration measurements, and those estimates feed back into the coverage controller so that the team converges on the leak regions as early as possible.

## Step 1: coverage control with a known density

The first step assumes the true parameters (μᵢ, σᵢ², wᵢ, ε) are known. The goal is to build and validate the decentralized coverage controller in a standalone simulation. With robot positions p = {p₁, …, p_N}, the team minimizes the locational cost H(p) = Σⱼ ∫_{Vⱼ} ‖q − pⱼ‖² φ(q) dq, where Vⱼ is robot j's Voronoi cell. For each cell, the controller computes the mass M_Vⱼ = ∫_{Vⱼ} φ(q) dq and the centroid C_Vⱼ = (1/M_Vⱼ) ∫_{Vⱼ} q φ(q) dq, using numerical integration over a uniform grid of Q. Each robot then follows the single-integrator law ṗⱼ = −k(pⱼ − C_Vⱼ), which is gradient descent on H, with its speed capped at v_max = 0.2 m/s. The controller is decentralized: each robot computes its own cell from the positions of its Voronoi (Delaunay) neighbors only, or, under limited-range communication, from robots within radius r using the r-limited cell Vⱼ ∩ B(pⱼ, r/2). There is no central planner. The deliverables of this step are a simulation module with the density parameters exposed as inputs (so Step 2 can swap in its estimates (μ̂ᵢ, σ̂ᵢ²) through `set_density` without changing the controller), convergence to a centroidal Voronoi configuration concentrated around the two plumes, and logged trajectories, H(p) over time, and plume-arrival and convergence times for the analysis stage.

## Implementation notes

- Integration grid: 0.02 m cell-center samples (160 × 100). Cell membership uses the half-plane test (n − p)·q ≤ (‖n‖² − ‖p‖²)/2 for every neighbor n.
- Discrete-time update: p_{k+1} = p_k + dt · sat(u_k) with dt = 0.033 s; positions are clipped to the arena minus one robot radius.
- Convergence criterion: max_j ‖p_j − C_j‖ < 0.01 m.
- Global quantities (H, minimum separation, robots near each plume) are computed by the simulator for logging only.
