#include <tastyfish/pbd.h>
#include <cmath>
#include <algorithm>

namespace tastyfish {

// =========================================================================
// Utility
// =========================================================================

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// =========================================================================
// 1. Gravity
// =========================================================================

void pbd_apply_gravity(SimState& state, float gravity_y) {
    const float dt = state.dt;
    const size_t n = state.vertices.size();
    auto& vy  = state.vertices.vel_y;
    auto& inv = state.vertices.inv_mass;
    for (size_t i = 0; i < n; ++i) {
        if (inv[i] > 0.0f) {           // skip pinned vertices
            vy[i] += gravity_y * dt;
        }
    }
}

// =========================================================================
// 2. Velocity damping
// =========================================================================

void pbd_damp_velocities(SimState& state, float damping) {
    const size_t n = state.vertices.size();
    auto& vx = state.vertices.vel_x;
    auto& vy = state.vertices.vel_y;
    auto& vz = state.vertices.vel_z;
    for (size_t i = 0; i < n; ++i) {
        vx[i] *= damping;
        vy[i] *= damping;
        vz[i] *= damping;
    }
}

// =========================================================================
// 3. Predict positions
// =========================================================================

void pbd_predict_positions(SimState& state, float dt) {
    const size_t n = state.vertices.size();
    auto& px = state.vertices.pos_x;
    auto& py = state.vertices.pos_y;
    auto& pz = state.vertices.pos_z;
    auto& vx = state.vertices.vel_x;
    auto& vy = state.vertices.vel_y;
    auto& vz = state.vertices.vel_z;
    auto& qx = state.vertices.pred_x;
    auto& qy = state.vertices.pred_y;
    auto& qz = state.vertices.pred_z;
    for (size_t i = 0; i < n; ++i) {
        qx[i] = px[i] + vx[i] * dt;
        qy[i] = py[i] + vy[i] * dt;
        qz[i] = pz[i] + vz[i] * dt;
    }
}

// =========================================================================
// 4a. Actuator modulation
// =========================================================================

void pbd_apply_actuators(SimState& state) {
    const size_t na = state.actuators.size();
    auto& c_idx  = state.actuators.constraint_idx;
    auto& n_idx  = state.actuators.neuron_idx;
    auto& base   = state.actuators.base_rest_length;
    auto& amp    = state.actuators.amplitude;
    auto& rl     = state.constraints.rest_length;
    auto& n_out  = state.neurons.output;
    for (size_t i = 0; i < na; ++i) {
        // neuron_output is already sigmoid-mapped in [0,1];
        // shift to [-1, 1] so actuator can extend and contract
        float signal = 2.0f * n_out[n_idx[i]] - 1.0f;
        rl[c_idx[i]] = base[i] * (1.0f + amp[i] * signal);
    }
}

// =========================================================================
// 4b. Constraint projection (single Gauss-Seidel pass)
// =========================================================================

void pbd_solve_constraints_once(SimState& state) {
    const size_t nc = state.constraints.size();
    auto& cv0 = state.constraints.v0;
    auto& cv1 = state.constraints.v1;
    auto& crl = state.constraints.rest_length;
    auto& cst = state.constraints.stiffness;

    auto& qx = state.vertices.pred_x;
    auto& qy = state.vertices.pred_y;
    auto& qz = state.vertices.pred_z;
    auto& inv = state.vertices.inv_mass;

    for (size_t i = 0; i < nc; ++i) {
        const uint32_t a = cv0[i];
        const uint32_t b = cv1[i];

        float dx = qx[b] - qx[a];
        float dy = qy[b] - qy[a];
        float dz = qz[b] - qz[a];
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

        if (dist < 1e-10f) continue;   // degenerate — skip

        float w_a = inv[a];
        float w_b = inv[b];
        float w_sum = w_a + w_b;
        if (w_sum < 1e-10f) continue;  // both pinned — skip

        // PBD distance constraint correction
        // Δx = stiffness * (dist - rest) / dist * (w / w_sum) * direction
        float diff = (dist - crl[i]) / dist;
        float k = cst[i];   // stiffness in [0, 1]

        float corr = k * diff / w_sum;

        qx[a] += w_a * corr * dx;
        qy[a] += w_a * corr * dy;
        qz[a] += w_a * corr * dz;

        qx[b] -= w_b * corr * dx;
        qy[b] -= w_b * corr * dy;
        qz[b] -= w_b * corr * dz;
    }
}

// =========================================================================
// 5. Update velocities
// =========================================================================

void pbd_update_velocities(SimState& state, float dt) {
    if (dt < 1e-12f) return;
    const float inv_dt = 1.0f / dt;
    const size_t n = state.vertices.size();
    auto& px = state.vertices.pos_x;
    auto& py = state.vertices.pos_y;
    auto& pz = state.vertices.pos_z;
    auto& vx = state.vertices.vel_x;
    auto& vy = state.vertices.vel_y;
    auto& vz = state.vertices.vel_z;
    auto& qx = state.vertices.pred_x;
    auto& qy = state.vertices.pred_y;
    auto& qz = state.vertices.pred_z;
    for (size_t i = 0; i < n; ++i) {
        vx[i] = (qx[i] - px[i]) * inv_dt;
        vy[i] = (qy[i] - py[i]) * inv_dt;
        vz[i] = (qz[i] - pz[i]) * inv_dt;
    }
}

// =========================================================================
// 6. Finalize positions
// =========================================================================

void pbd_finalize_positions(SimState& state) {
    const size_t n = state.vertices.size();
    auto& px = state.vertices.pos_x;
    auto& py = state.vertices.pos_y;
    auto& pz = state.vertices.pos_z;
    auto& qx = state.vertices.pred_x;
    auto& qy = state.vertices.pred_y;
    auto& qz = state.vertices.pred_z;
    for (size_t i = 0; i < n; ++i) {
        px[i] = qx[i];
        py[i] = qy[i];
        pz[i] = qz[i];
    }
}

// =========================================================================
// 7. Ground collision + friction
// =========================================================================

void pbd_ground_collision(SimState& state, const PBDConfig& cfg) {
    const float ground = cfg.ground_y;
    const float mu_s = cfg.friction_static;
    const float mu_d = cfg.friction_dynamic;
    const float restitution = cfg.restitution;

    const size_t n = state.vertices.size();
    auto& px = state.vertices.pos_x;
    auto& py = state.vertices.pos_y;
    auto& pz = state.vertices.pos_z;
    auto& vx = state.vertices.vel_x;
    auto& vy = state.vertices.vel_y;
    auto& vz = state.vertices.vel_z;
    auto& inv = state.vertices.inv_mass;

    for (size_t i = 0; i < n; ++i) {
        if (inv[i] <= 0.0f) continue;  // pinned
        if (py[i] >= ground) continue;  // above ground

        // Penetration depth
        float depth = ground - py[i];

        // Position correction: push out of ground
        py[i] = ground;

        // Normal velocity (into ground is negative)
        float vn = vy[i];

        // Bounce (restitution along normal)
        if (vn < 0.0f) {
            vy[i] = -restitution * vn;
        }

        // Tangential friction (Coulomb model)
        // Normal force magnitude ∝ depth (soft penalty) + impulse
        float tangent_speed_sq = vx[i] * vx[i] + vz[i] * vz[i];
        if (tangent_speed_sq > 1e-12f) {
            float tangent_speed = std::sqrt(tangent_speed_sq);
            // Use dynamic friction if sliding, static if barely moving
            float mu = (tangent_speed > 0.01f) ? mu_d : mu_s;
            // Friction impulse proportional to normal impulse
            float normal_impulse = std::abs(vn) + depth * 10.0f; // heuristic
            float friction_impulse = mu * normal_impulse;
            float scale = std::max(0.0f, 1.0f - friction_impulse / tangent_speed);
            vx[i] *= scale;
            vz[i] *= scale;
        }
    }
}

// =========================================================================
// Sensor input gathering
// =========================================================================

void pbd_gather_sensor_input(SimState& state) {
    // Zero all neuron inputs first
    const size_t nn = state.neurons.size();
    for (size_t i = 0; i < nn; ++i) {
        state.neurons.input[i] = 0.0f;
    }

    // For each organism, gather proprioceptive sensor input.
    // Strategy: sensor neurons receive the average strain (relative
    // deformation) of the bars in their organism's morphology.
    // This is a simple placeholder; richer sensor models come later.
    for (const auto& org : state.organisms) {
        if (org.neuron_count == 0 || org.constraint_count == 0) continue;

        // Compute average bar strain for this organism
        // strain = (current_length - rest_length) / rest_length
        float total_strain = 0.0f;
        for (uint32_t ci = org.constraint_offset;
             ci < org.constraint_offset + org.constraint_count; ++ci) {
            uint32_t a = state.constraints.v0[ci];
            uint32_t b = state.constraints.v1[ci];
            float dx = state.vertices.pos_x[b] - state.vertices.pos_x[a];
            float dy = state.vertices.pos_y[b] - state.vertices.pos_y[a];
            float dz = state.vertices.pos_z[b] - state.vertices.pos_z[a];
            float cur_len = std::sqrt(dx * dx + dy * dy + dz * dz);
            float rest = state.constraints.rest_length[ci];
            if (rest > 1e-6f) {
                total_strain += (cur_len - rest) / rest;
            }
        }
        float avg_strain = total_strain / static_cast<float>(org.constraint_count);

        // Also compute height of center-of-mass (useful for balance)
        float com_y = 0.0f;
        float total_mass = 0.0f;
        for (uint32_t vi = org.vertex_offset;
             vi < org.vertex_offset + org.vertex_count; ++vi) {
            float m = (state.vertices.inv_mass[vi] > 0.0f)
                          ? 1.0f / state.vertices.inv_mass[vi]
                          : 1.0f;
            com_y += state.vertices.pos_y[vi] * m;
            total_mass += m;
        }
        if (total_mass > 0.0f) com_y /= total_mass;

        // Distribute to sensor neurons:
        //   - odd sensor → avg_strain
        //   - even sensor → com_y (normalized by some scale)
        int sensor_idx = 0;
        for (uint32_t ni = org.neuron_offset;
             ni < org.neuron_offset + org.neuron_count; ++ni) {
            if (state.neurons.role[ni] == static_cast<uint8_t>(Neuron::Role::Sensor)) {
                if (sensor_idx % 2 == 0) {
                    state.neurons.input[ni] = avg_strain;
                } else {
                    state.neurons.input[ni] = com_y * 0.1f; // scale down
                }
                ++sensor_idx;
            }
        }
    }
}

// =========================================================================
// CTRNN neural step
// =========================================================================

void pbd_step_neurons(SimState& state, float dt) {
    const size_t nn = state.neurons.size();
    const size_t ns = state.synapses.size();

    auto& n_state  = state.neurons.state;
    auto& n_bias   = state.neurons.bias;
    auto& n_tau    = state.neurons.tau;
    auto& n_input  = state.neurons.input;
    auto& n_output = state.neurons.output;

    auto& s_from   = state.synapses.from;
    auto& s_to     = state.synapses.to;
    auto& s_weight = state.synapses.weight;

    // Compute outputs: σ(y + b) for all neurons
    for (size_t i = 0; i < nn; ++i) {
        n_output[i] = sigmoid(n_state[i] + n_bias[i]);
    }

    // Accumulate synaptic input: weighted sum of presynaptic outputs
    // We use a temporary buffer to avoid read-write aliasing
    std::vector<float> syn_input(nn, 0.0f);
    for (size_t s = 0; s < ns; ++s) {
        syn_input[s_to[s]] += s_weight[s] * n_output[s_from[s]];
    }

    // Euler integration of CTRNN dynamics:
    //   τ_i · dy_i/dt = -y_i + Σ_j(w_ij · σ(y_j + b_j)) + I_i
    //   y_i += (dt / τ_i) · (-y_i + syn_input_i + I_i)
    for (size_t i = 0; i < nn; ++i) {
        float tau_inv = (n_tau[i] > 1e-6f) ? (dt / n_tau[i]) : dt;
        float dy = -n_state[i] + syn_input[i] + n_input[i];
        n_state[i] += tau_inv * dy;
    }

    // Update outputs after state change
    for (size_t i = 0; i < nn; ++i) {
        n_output[i] = sigmoid(n_state[i] + n_bias[i]);
    }
}

// =========================================================================
// Full simulation step
// =========================================================================

void pbd_step(SimState& state, const PBDConfig& cfg) {
    const float dt = state.dt;

    // --- Neural control ---
    pbd_gather_sensor_input(state);
    pbd_step_neurons(state, dt);
    pbd_apply_actuators(state);

    // --- Physics ---
    pbd_apply_gravity(state, cfg.gravity_y);
    pbd_damp_velocities(state, cfg.velocity_damping);
    pbd_predict_positions(state, dt);

    // Iterative constraint solving
    for (int iter = 0; iter < cfg.solver_iterations; ++iter) {
        pbd_solve_constraints_once(state);
    }

    pbd_update_velocities(state, dt);
    pbd_finalize_positions(state);
    pbd_ground_collision(state, cfg);

    state.tick++;
}

void pbd_run(SimState& state, int steps, const PBDConfig& cfg) {
    for (int s = 0; s < steps; ++s) {
        pbd_step(state, cfg);
    }
}

} // namespace tastyfish
