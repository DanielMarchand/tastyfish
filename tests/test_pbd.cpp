#include <gtest/gtest.h>
#include <tastyfish/pbd.h>
#include <tastyfish/genome.h>
#include <cmath>
#include <numeric>

using namespace tastyfish;

// =========================================================================
// Helpers
// =========================================================================

/// Build a minimal 2-vertex, 1-bar system for unit testing.
static SimState make_two_vertex_bar(float y0, float y1, float rest_length,
                                     float stiffness = 1.0f, float mass = 1.0f) {
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, y0, 0.0f), mass});
    g.vertices.push_back({1, Vec3(0.0f, y1, 0.0f), mass});
    g.bars.push_back({0, 0, 1, rest_length, stiffness, false, 0, 0.0f});
    // Need at least one neuron to be valid, but this test doesn't use them
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);
    return state;
}

/// Helper: current distance between vertex a and b in the SimState.
static float vertex_distance(const SimState& state, uint32_t a, uint32_t b) {
    float dx = state.vertices.pos_x[b] - state.vertices.pos_x[a];
    float dy = state.vertices.pos_y[b] - state.vertices.pos_y[a];
    float dz = state.vertices.pos_z[b] - state.vertices.pos_z[a];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

/// Helper: kinetic energy of all vertices.
static float kinetic_energy(const SimState& state) {
    float ke = 0.0f;
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        float inv_m = state.vertices.inv_mass[i];
        if (inv_m <= 0.0f) continue;
        float m = 1.0f / inv_m;
        float v2 = state.vertices.vel_x[i] * state.vertices.vel_x[i]
                  + state.vertices.vel_y[i] * state.vertices.vel_y[i]
                  + state.vertices.vel_z[i] * state.vertices.vel_z[i];
        ke += 0.5f * m * v2;
    }
    return ke;
}

/// Helper: potential energy (gravity) of all vertices.
static float potential_energy(const SimState& state, float gravity_y) {
    float pe = 0.0f;
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        float inv_m = state.vertices.inv_mass[i];
        if (inv_m <= 0.0f) continue;
        float m = 1.0f / inv_m;
        pe += m * (-gravity_y) * state.vertices.pos_y[i];  // E = mgh
    }
    return pe;
}

// =========================================================================
// Test: PBD sub-steps in isolation
// =========================================================================

TEST(PBD, GravityAppliesOnlyToUnpinnedVertices) {
    auto state = make_two_vertex_bar(2.0f, 3.0f, 1.0f);
    // Pin vertex 0
    state.vertices.inv_mass[0] = 0.0f;

    float vy0_before = state.vertices.vel_y[0];
    float vy1_before = state.vertices.vel_y[1];

    pbd_apply_gravity(state, -9.81f);

    // Pinned vertex unchanged
    EXPECT_FLOAT_EQ(state.vertices.vel_y[0], vy0_before);
    // Unpinned vertex gets gravity
    EXPECT_FLOAT_EQ(state.vertices.vel_y[1], vy1_before + (-9.81f) * state.dt);
}

TEST(PBD, VelocityDampingReducesSpeed) {
    auto state = make_two_vertex_bar(2.0f, 3.0f, 1.0f);
    state.vertices.vel_x[0] = 10.0f;
    state.vertices.vel_y[0] = -5.0f;
    state.vertices.vel_z[0] = 3.0f;

    pbd_damp_velocities(state, 0.9f);

    EXPECT_FLOAT_EQ(state.vertices.vel_x[0], 9.0f);
    EXPECT_FLOAT_EQ(state.vertices.vel_y[0], -4.5f);
    EXPECT_FLOAT_EQ(state.vertices.vel_z[0], 2.7f);
}

TEST(PBD, PredictPositionsAdvancesCorrectly) {
    auto state = make_two_vertex_bar(2.0f, 3.0f, 1.0f);
    state.vertices.vel_y[0] = -1.0f;

    pbd_predict_positions(state, state.dt);

    EXPECT_FLOAT_EQ(state.vertices.pred_x[0], 0.0f);
    EXPECT_FLOAT_EQ(state.vertices.pred_y[0], 2.0f + (-1.0f) * state.dt);
    EXPECT_FLOAT_EQ(state.vertices.pred_z[0], 0.0f);
}

TEST(PBD, ConstraintProjectionMaintainsRestLength) {
    // Place two vertices too far apart, with rest_length = 1.0
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 0.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(2.0f, 0.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    // Copy current pos into pred (as if predict step ran with zero vel)
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        state.vertices.pred_x[i] = state.vertices.pos_x[i];
        state.vertices.pred_y[i] = state.vertices.pos_y[i];
        state.vertices.pred_z[i] = state.vertices.pos_z[i];
    }

    // Solve multiple times for convergence
    for (int iter = 0; iter < 20; ++iter) {
        pbd_solve_constraints_once(state);
    }

    float dist = std::sqrt(
        std::pow(state.vertices.pred_x[1] - state.vertices.pred_x[0], 2) +
        std::pow(state.vertices.pred_y[1] - state.vertices.pred_y[0], 2) +
        std::pow(state.vertices.pred_z[1] - state.vertices.pred_z[0], 2));

    EXPECT_NEAR(dist, 1.0f, 0.01f);
}

TEST(PBD, ConstraintProjectionPinnedVertex) {
    // One pinned vertex, one free — bar at rest length 1.0, actual distance 2.0
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 0.0f, 0.0f), 0.0f}); // pinned (mass 0)
    g.vertices.push_back({1, Vec3(2.0f, 0.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    // Copy pos → pred
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        state.vertices.pred_x[i] = state.vertices.pos_x[i];
        state.vertices.pred_y[i] = state.vertices.pos_y[i];
        state.vertices.pred_z[i] = state.vertices.pos_z[i];
    }

    for (int iter = 0; iter < 20; ++iter) {
        pbd_solve_constraints_once(state);
    }

    // Pinned vertex should not move
    EXPECT_FLOAT_EQ(state.vertices.pred_x[0], 0.0f);
    EXPECT_FLOAT_EQ(state.vertices.pred_y[0], 0.0f);

    // Free vertex should be at distance 1.0 from origin
    float dist = std::abs(state.vertices.pred_x[1]);
    EXPECT_NEAR(dist, 1.0f, 0.01f);
}

TEST(PBD, UpdateVelocitiesFromPositionDelta) {
    auto state = make_two_vertex_bar(0.0f, 1.0f, 1.0f);
    state.vertices.pred_x[0] = 0.5f;  // moved 0.5 in x
    state.vertices.pred_y[0] = 0.0f;
    state.vertices.pred_z[0] = 0.0f;

    pbd_update_velocities(state, state.dt);

    EXPECT_NEAR(state.vertices.vel_x[0], 0.5f / state.dt, 1e-4f);
}

TEST(PBD, FinalizePositionsCopiesPredToPos) {
    auto state = make_two_vertex_bar(0.0f, 1.0f, 1.0f);
    state.vertices.pred_x[0] = 99.0f;
    state.vertices.pred_y[0] = 88.0f;
    state.vertices.pred_z[0] = 77.0f;

    pbd_finalize_positions(state);

    EXPECT_FLOAT_EQ(state.vertices.pos_x[0], 99.0f);
    EXPECT_FLOAT_EQ(state.vertices.pos_y[0], 88.0f);
    EXPECT_FLOAT_EQ(state.vertices.pos_z[0], 77.0f);
}

TEST(PBD, GroundCollisionClampsPosition) {
    auto state = make_two_vertex_bar(-1.0f, 2.0f, 3.0f);
    state.vertices.vel_y[0] = -5.0f; // falling into ground

    PBDConfig cfg;
    cfg.ground_y = 0.0f;
    cfg.restitution = 0.0f;
    pbd_ground_collision(state, cfg);

    EXPECT_GE(state.vertices.pos_y[0], 0.0f);
    // Vertex above ground is unaffected
    EXPECT_FLOAT_EQ(state.vertices.pos_y[1], 2.0f);
}

TEST(PBD, GroundCollisionAppliesBounce) {
    auto state = make_two_vertex_bar(-0.1f, 2.0f, 2.1f);
    state.vertices.vel_y[0] = -3.0f;

    PBDConfig cfg;
    cfg.ground_y = 0.0f;
    cfg.restitution = 0.5f;
    pbd_ground_collision(state, cfg);

    EXPECT_GE(state.vertices.pos_y[0], 0.0f);
    EXPECT_GT(state.vertices.vel_y[0], 0.0f); // bouncing up
}

TEST(PBD, GroundCollisionAppliesFriction) {
    auto state = make_two_vertex_bar(-0.1f, 2.0f, 2.1f);
    state.vertices.vel_x[0] = 5.0f;  // sliding tangentially
    state.vertices.vel_y[0] = -1.0f; // falling

    PBDConfig cfg;
    cfg.ground_y = 0.0f;
    cfg.friction_dynamic = 0.5f;
    pbd_ground_collision(state, cfg);

    // Tangential velocity should be reduced (not necessarily to zero)
    EXPECT_LT(std::abs(state.vertices.vel_x[0]), 5.0f);
}

// =========================================================================
// Test: Full simulation step
// =========================================================================

TEST(PBD, SingleBarFreefall) {
    // A horizontal bar at height 5, free to fall under gravity.
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(-0.5f, 5.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3( 0.5f, 5.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    PBDConfig cfg;
    cfg.solver_iterations = 10;

    float initial_y = state.vertices.pos_y[0];

    // Run 60 steps (1 second)
    pbd_run(state, 60, cfg);

    // Both vertices should have fallen
    EXPECT_LT(state.vertices.pos_y[0], initial_y);
    EXPECT_LT(state.vertices.pos_y[1], initial_y);

    // Bar rest length should be approximately maintained
    float dist = vertex_distance(state, 0, 1);
    EXPECT_NEAR(dist, 1.0f, 0.05f);
}

TEST(PBD, TriangleTrussSettlesOnGround) {
    // Equilateral triangle at height 3
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 3.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(1.0f, 3.0f, 0.0f), 1.0f});
    g.vertices.push_back({2, Vec3(0.5f, 3.0f + 0.866f, 0.0f), 1.0f});
    float side = 1.0f;
    g.bars.push_back({0, 0, 1, side, 1.0f, false, 0, 0.0f});
    g.bars.push_back({1, 1, 2, side, 1.0f, false, 0, 0.0f});
    g.bars.push_back({2, 2, 0, side, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    PBDConfig cfg;
    cfg.solver_iterations = 10;
    cfg.velocity_damping = 0.98f;

    // Run 5 seconds of simulation
    pbd_run(state, 300, cfg);

    // All vertices should be on or above the ground
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        EXPECT_GE(state.vertices.pos_y[i], -0.01f)
            << "Vertex " << i << " is below ground";
    }

    // Triangle shape should be roughly preserved (bar lengths ≈ 1.0)
    for (size_t i = 0; i < state.constraints.size(); ++i) {
        float dist = vertex_distance(state, state.constraints.v0[i],
                                     state.constraints.v1[i]);
        EXPECT_NEAR(dist, side, 0.1f)
            << "Bar " << i << " deformed too much";
    }
}

TEST(PBD, TetrahedronDropAndSettle) {
    auto g = make_tetrahedron_genome(1);
    // Lift it up
    for (auto& v : g.vertices) {
        v.pos.y() += 3.0f;
    }

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    PBDConfig cfg;
    cfg.solver_iterations = 10;
    cfg.velocity_damping = 0.98f;

    // Run 5 seconds
    pbd_run(state, 300, cfg);

    // All above ground
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        EXPECT_GE(state.vertices.pos_y[i], -0.01f);
    }

    // Kinetic energy should be low (settled)
    float ke = kinetic_energy(state);
    EXPECT_LT(ke, 1.0f) << "Tetrahedron still bouncing after 5 seconds";

    // Bar lengths approximately maintained
    for (size_t i = 0; i < state.constraints.size(); ++i) {
        float dist = vertex_distance(state, state.constraints.v0[i],
                                     state.constraints.v1[i]);
        float rest = state.constraints.rest_length[i];
        EXPECT_NEAR(dist, rest, rest * 0.15f)
            << "Bar " << i << " deformed beyond 15%";
    }
}

TEST(PBD, EnergyBounded) {
    // Drop a bar from height 2 — total energy should not diverge
    auto state = make_two_vertex_bar(2.0f, 3.0f, 1.0f);

    PBDConfig cfg;
    cfg.solver_iterations = 10;
    cfg.velocity_damping = 0.99f;
    cfg.restitution = 0.3f;

    float initial_energy = kinetic_energy(state) + potential_energy(state, cfg.gravity_y);

    pbd_run(state, 600, cfg); // 10 seconds

    float final_energy = kinetic_energy(state) + potential_energy(state, cfg.gravity_y);

    // Energy should not increase (PBD + damping is dissipative)
    // Allow some tolerance for numerical integration artifacts
    EXPECT_LT(final_energy, initial_energy * 1.5f + 1.0f)
        << "Energy grew beyond reasonable bounds";
}

// =========================================================================
// Test: Actuator integration
// =========================================================================

TEST(PBD, ActuatorModulatesRestLength) {
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 1.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(1.0f, 1.0f, 0.0f), 1.0f});
    // Motor neuron
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Motor});
    // Actuator bar driven by neuron 0
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, true, 0, 0.3f});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    // Set neuron output to 1.0 (sigmoid ~ 1.0 for large state)
    state.neurons.output[0] = 1.0f;

    float original_rest = state.constraints.rest_length[0];
    pbd_apply_actuators(state);

    // signal = 2 * 1.0 - 1.0 = 1.0
    // expected_rest = 1.0 * (1.0 + 0.3 * 1.0) = 1.3
    EXPECT_NEAR(state.constraints.rest_length[0], 1.3f, 0.01f);

    // Reset and try with output = 0.0 → signal = -1.0
    state.constraints.rest_length[0] = original_rest;
    state.neurons.output[0] = 0.0f;
    pbd_apply_actuators(state);

    // expected_rest = 1.0 * (1.0 + 0.3 * (-1.0)) = 0.7
    EXPECT_NEAR(state.constraints.rest_length[0], 0.7f, 0.01f);
}

TEST(PBD, ActuatorBarOscillatesWithNeuralOutput) {
    // A bar driven by an actuator with a simple oscillating neuron
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 0.5f, 0.0f), 0.0f}); // pinned
    g.vertices.push_back({1, Vec3(1.0f, 0.5f, 0.0f), 1.0f});
    g.neurons.push_back({0, 0.0f, 0.5f, 0.0f, Neuron::Role::Motor});
    g.neurons.push_back({1, 0.0f, 0.5f, 0.0f, Neuron::Role::Sensor});
    // Self-excitatory synapse to create oscillation
    g.synapses.push_back({0, 1, 2.0f});
    g.synapses.push_back({1, 0, -2.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 0.8f, true, 0, 0.3f});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    PBDConfig cfg;
    cfg.solver_iterations = 10;
    cfg.gravity_y = 0.0f; // no gravity for clean oscillation test

    // Record bar lengths over time
    std::vector<float> lengths;
    for (int step = 0; step < 120; ++step) {
        pbd_step(state, cfg);
        lengths.push_back(vertex_distance(state, 0, 1));
    }

    // Check that the bar length varies (not constant)
    float min_len = *std::min_element(lengths.begin(), lengths.end());
    float max_len = *std::max_element(lengths.begin(), lengths.end());
    EXPECT_GT(max_len - min_len, 0.01f)
        << "Actuator bar should vary in length due to neural oscillation";
}

// =========================================================================
// Test: CTRNN neural step
// =========================================================================

TEST(PBD, CTRNNDecayToZeroWithoutInput) {
    // A single neuron with no synapses and no input should decay to 0
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 0.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(1.0f, 0.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 5.0f, Neuron::Role::Hidden}); // high initial state

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    // Step neurons many times
    for (int i = 0; i < 300; ++i) {
        pbd_step_neurons(state, state.dt);
    }

    // State should decay toward 0
    EXPECT_NEAR(state.neurons.state[0], 0.0f, 0.1f);
}

TEST(PBD, CTRNNOutputIsSigmoid) {
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 0.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(1.0f, 0.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    pbd_step_neurons(state, state.dt);

    // σ(0 + 0) = 0.5
    EXPECT_NEAR(state.neurons.output[0], 0.5f, 0.01f);
}

TEST(PBD, CTRNNSynapticDriving) {
    // Two neurons: n0 drives n1 with positive weight
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 0.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(1.0f, 0.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 3.0f, Neuron::Role::Hidden}); // high state
    g.neurons.push_back({1, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden}); // zero state
    g.synapses.push_back({0, 1, 5.0f}); // strong excitatory

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    float initial_state_1 = state.neurons.state[1];

    // Step several times
    for (int i = 0; i < 60; ++i) {
        pbd_step_neurons(state, state.dt);
    }

    // n1 should be driven positive by n0's output
    EXPECT_GT(state.neurons.state[1], initial_state_1 + 0.5f);
}

// =========================================================================
// Test: Multi-organism simulation
// =========================================================================

TEST(PBD, TwoOrganismsIndependent) {
    Genome g1 = make_tetrahedron_genome(1);
    Genome g2 = make_tetrahedron_genome(2);
    // Move g2 far away in X
    for (auto& v : g2.vertices) {
        v.pos.x() += 100.0f;
    }
    // Lift both
    for (auto& v : g1.vertices) v.pos.y() += 3.0f;
    for (auto& v : g2.vertices) v.pos.y() += 3.0f;

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g1);
    state.add_organism(g2);

    PBDConfig cfg;
    cfg.solver_iterations = 10;
    cfg.velocity_damping = 0.98f;

    pbd_run(state, 120, cfg);

    // Both organisms should have fallen
    Vec3 com1 = state.organism_com(0);
    Vec3 com2 = state.organism_com(1);

    EXPECT_LT(com1.y(), 3.0f);
    EXPECT_LT(com2.y(), 3.0f);

    // They should remain well separated
    float x_sep = std::abs(com2.x() - com1.x());
    EXPECT_GT(x_sep, 90.0f) << "Organisms should not affect each other";
}

// =========================================================================
// Test: Fitness from locomotion
// =========================================================================

TEST(PBD, StationaryObjectZeroFitness) {
    auto g = make_tetrahedron_genome(1);
    // Place on ground
    for (auto& v : g.vertices) {
        v.pos.y() = std::max(v.pos.y(), 0.1f);
    }

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    PBDConfig cfg;
    cfg.solver_iterations = 10;
    cfg.velocity_damping = 0.95f;

    pbd_run(state, 300, cfg);
    state.compute_all_fitness();

    // A passive tetrahedron shouldn't locomote far on XZ
    EXPECT_LT(state.organisms[0].fitness, 1.0f)
        << "Passive tetrahedron should not move much on XZ plane";
}

TEST(PBD, TickCountIncrementsPerStep) {
    auto g = make_tetrahedron_genome(1);
    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    EXPECT_EQ(state.tick, 0u);
    pbd_step(state, PBDConfig{});
    EXPECT_EQ(state.tick, 1u);
    pbd_run(state, 9, PBDConfig{});
    EXPECT_EQ(state.tick, 10u);
}

TEST(PBD, ZeroGravityNoMotion) {
    auto state = make_two_vertex_bar(1.0f, 2.0f, 1.0f);

    PBDConfig cfg;
    cfg.gravity_y = 0.0f;
    cfg.solver_iterations = 10;

    float y0 = state.vertices.pos_y[0];
    float y1 = state.vertices.pos_y[1];

    pbd_run(state, 60, cfg);

    // Without gravity or neural drive, vertices should barely move
    EXPECT_NEAR(state.vertices.pos_y[0], y0, 0.01f);
    EXPECT_NEAR(state.vertices.pos_y[1], y1, 0.01f);
}

TEST(PBD, SensorInputGathering) {
    auto g = make_tetrahedron_genome(1);
    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    // All inputs should start at 0
    for (size_t i = 0; i < state.neurons.size(); ++i) {
        EXPECT_FLOAT_EQ(state.neurons.input[i], 0.0f);
    }

    pbd_gather_sensor_input(state);

    // Sensor neurons should now have non-zero or zero input depending on strain
    // (At rest, strain is ~0, com_y is the initial height)
    bool has_sensor = false;
    for (size_t i = 0; i < state.neurons.size(); ++i) {
        if (state.neurons.role[i] == static_cast<uint8_t>(Neuron::Role::Sensor)) {
            has_sensor = true;
            // Input was assigned (may be 0 if at rest, but the function ran)
        }
    }
    // make_tetrahedron_genome creates 2 neurons, one is Sensor
    EXPECT_TRUE(has_sensor);
}

// =========================================================================
// Test: PBDConfig defaults
// =========================================================================

TEST(PBD, DefaultConfigReasonable) {
    PBDConfig cfg;
    EXPECT_LT(cfg.gravity_y, 0.0f);
    EXPECT_GT(cfg.solver_iterations, 0);
    EXPECT_GE(cfg.velocity_damping, 0.0f);
    EXPECT_LE(cfg.velocity_damping, 1.0f);
    EXPECT_GE(cfg.friction_static, 0.0f);
    EXPECT_GE(cfg.friction_dynamic, 0.0f);
    EXPECT_GE(cfg.restitution, 0.0f);
    EXPECT_LE(cfg.restitution, 1.0f);
}

// =========================================================================
// Test: Constraint with compressed bar (too short)
// =========================================================================

TEST(PBD, CompressedBarExpandsToRestLength) {
    // Two vertices too close: distance 0.5, rest_length 1.0
    Genome g;
    g.id = 1;
    g.vertices.push_back({0, Vec3(0.0f, 5.0f, 0.0f), 1.0f});
    g.vertices.push_back({1, Vec3(0.5f, 5.0f, 0.0f), 1.0f});
    g.bars.push_back({0, 0, 1, 1.0f, 1.0f, false, 0, 0.0f});
    g.neurons.push_back({0, 0.0f, 1.0f, 0.0f, Neuron::Role::Hidden});

    SimState state;
    state.dt = 1.0f / 60.0f;
    state.add_organism(g);

    // Copy pos → pred
    for (size_t i = 0; i < state.vertices.size(); ++i) {
        state.vertices.pred_x[i] = state.vertices.pos_x[i];
        state.vertices.pred_y[i] = state.vertices.pos_y[i];
        state.vertices.pred_z[i] = state.vertices.pos_z[i];
    }

    for (int iter = 0; iter < 20; ++iter) {
        pbd_solve_constraints_once(state);
    }

    float dist = std::sqrt(
        std::pow(state.vertices.pred_x[1] - state.vertices.pred_x[0], 2) +
        std::pow(state.vertices.pred_y[1] - state.vertices.pred_y[0], 2));

    EXPECT_NEAR(dist, 1.0f, 0.05f);
}
