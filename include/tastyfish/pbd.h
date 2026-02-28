#pragma once
/// @file pbd.h  –  Position Based Dynamics solver for truss-bar robots.
///
/// Implements the PBD simulation loop as free functions operating on SimState.
/// This is a "system" in the ECS sense: stateless functions that iterate
/// over the SoA arrays.
///
/// PBD algorithm per timestep (Müller et al. 2007):
///   1. Apply external forces (gravity) → update velocities
///   2. Velocity damping
///   3. Predict positions: pred = pos + vel * dt
///   4. Solve distance constraints (iterative projection)
///   5. Update velocities: vel = (pred - pos) / dt
///   6. Update positions: pos = pred
///   7. Collision response (ground plane, friction)
///
/// References:
///   - Müller, Heidelberger, Hennix, Ratcliff. "Position Based Dynamics"
///     (2007), Journal of Visual Communication and Image Representation.
///   - Macklin, Müller, Chentanez. "XPBD: Position-Based Simulation of
///     Compliant Constrained Dynamics" (2016), MIG.

#include <tastyfish/sim_state.h>

namespace tastyfish {

// =========================================================================
// PBD configuration
// =========================================================================

/// Parameters controlling the PBD simulation.
struct PBDConfig {
    float gravity_y         = -9.81f;  ///< Gravitational acceleration (m/s²)
    int   solver_iterations = 10;      ///< Number of constraint projection passes
    float ground_y          = 0.0f;    ///< Ground plane height
    float friction_static   = 0.5f;    ///< Static friction coefficient (Coulomb)
    float friction_dynamic  = 0.3f;    ///< Dynamic friction coefficient
    float velocity_damping  = 0.99f;   ///< Per-step multiplicative velocity damping [0,1]
    float sleep_threshold   = 1e-6f;   ///< Velocity²  below which vertex is "asleep"
    float restitution       = 0.0f;    ///< Coefficient of restitution for ground bounce [0,1]
};

// =========================================================================
// PBD sub-steps — exposed for testing / fine-grained control
// =========================================================================

/// 1. Apply gravity to all vertices: vel_y += gravity * dt.
///    Vertices with inv_mass == 0 (pinned) are skipped.
void pbd_apply_gravity(SimState& state, float gravity_y);

/// 2. Damp all velocities: vel *= damping.
void pbd_damp_velocities(SimState& state, float damping);

/// 3. Predict positions: pred = pos + vel * dt.
void pbd_predict_positions(SimState& state, float dt);

/// 4a. Apply actuator modulation: update constraint rest_length from neuron output.
///     effective_rest = base_rest * (1 + amplitude * neuron_output)
void pbd_apply_actuators(SimState& state);

/// 4b. Solve all distance constraints once (single Gauss-Seidel pass).
///     Projects predicted positions to satisfy rest-length constraints.
void pbd_solve_constraints_once(SimState& state);

/// 5. Update velocities from position change: vel = (pred - pos) / dt.
void pbd_update_velocities(SimState& state, float dt);

/// 6. Finalize positions: pos = pred.
void pbd_finalize_positions(SimState& state);

/// 7. Ground collision: clamp vertices above ground plane, apply friction.
void pbd_ground_collision(SimState& state, const PBDConfig& cfg);

// =========================================================================
// CTRNN neural sub-step (minimal CPU version)
// =========================================================================

/// Gather sensory input for sensor neurons from physics state.
/// Currently provides: bar strain for proprioceptive sensors.
void pbd_gather_sensor_input(SimState& state);

/// Step the CTRNN: Euler integration of neuron dynamics.
///   τ_i * dy_i/dt = -y_i + Σ_j(w_ij * σ(y_j + b_j)) + I_i
///   y_i += dy_i * (dt / τ_i)
///   output_i = σ(y_i + b_i)
void pbd_step_neurons(SimState& state, float dt);

// =========================================================================
// Full simulation step — combines all sub-steps
// =========================================================================

/// Run one complete PBD + CTRNN timestep.
/// This is the main entry point for the physics engine.
void pbd_step(SimState& state, const PBDConfig& cfg = {});

/// Run N simulation steps.
void pbd_run(SimState& state, int steps, const PBDConfig& cfg = {});

} // namespace tastyfish
