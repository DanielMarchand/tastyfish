#include <gtest/gtest.h>
#include <tastyfish/sim_state.h>
#include <cmath>

using namespace tastyfish;

// =========================================================================
// Decode a single tetrahedron genome into SimState
// =========================================================================

TEST(SimStateTest, DecodeSingleTetrahedron) {
    auto genome = make_tetrahedron_genome(1);
    SimState sim;
    size_t idx = sim.add_organism(genome);

    EXPECT_EQ(idx, 0u);
    EXPECT_EQ(sim.organism_count(), 1u);
    EXPECT_EQ(sim.total_vertices(), 4u);
    EXPECT_EQ(sim.total_constraints(), 6u);
}

TEST(SimStateTest, VertexDataDecodedCorrectly) {
    auto genome = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(genome);

    // Positions should match genome vertices
    for (size_t i = 0; i < genome.vertices.size(); ++i) {
        EXPECT_FLOAT_EQ(sim.vertices.pos_x[i], genome.vertices[i].pos.x());
        EXPECT_FLOAT_EQ(sim.vertices.pos_y[i], genome.vertices[i].pos.y());
        EXPECT_FLOAT_EQ(sim.vertices.pos_z[i], genome.vertices[i].pos.z());
    }

    // Velocities should be zero
    for (size_t i = 0; i < genome.vertices.size(); ++i) {
        EXPECT_FLOAT_EQ(sim.vertices.vel_x[i], 0.0f);
        EXPECT_FLOAT_EQ(sim.vertices.vel_y[i], 0.0f);
        EXPECT_FLOAT_EQ(sim.vertices.vel_z[i], 0.0f);
    }

    // Inverse mass = 1/mass for mass > 0
    for (size_t i = 0; i < genome.vertices.size(); ++i) {
        float expected_inv = 1.0f / genome.vertices[i].mass;
        EXPECT_FLOAT_EQ(sim.vertices.inv_mass[i], expected_inv);
    }
}

TEST(SimStateTest, ConstraintDataDecodedCorrectly) {
    auto genome = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(genome);

    EXPECT_EQ(sim.constraints.size(), 6u);

    // First organism has vertex offset 0, so global indices == local
    for (size_t i = 0; i < genome.bars.size(); ++i) {
        EXPECT_EQ(sim.constraints.v0[i], genome.bars[i].v0);
        EXPECT_EQ(sim.constraints.v1[i], genome.bars[i].v1);
        EXPECT_FLOAT_EQ(sim.constraints.rest_length[i], genome.bars[i].rest_length);
        EXPECT_FLOAT_EQ(sim.constraints.stiffness[i], genome.bars[i].stiffness);
    }
}

TEST(SimStateTest, NeuronDataDecoded) {
    auto genome = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(genome);

    EXPECT_EQ(sim.neurons.size(), genome.neurons.size());
    for (size_t i = 0; i < genome.neurons.size(); ++i) {
        EXPECT_FLOAT_EQ(sim.neurons.bias[i], genome.neurons[i].bias);
        EXPECT_FLOAT_EQ(sim.neurons.tau[i], genome.neurons[i].tau);
        EXPECT_EQ(sim.neurons.role[i], static_cast<uint8_t>(genome.neurons[i].role));
    }
}

TEST(SimStateTest, SynapseDataDecoded) {
    auto genome = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(genome);

    EXPECT_EQ(sim.synapses.size(), genome.synapses.size());
    // Single organism at offset 0, so global == local
    for (size_t i = 0; i < genome.synapses.size(); ++i) {
        EXPECT_EQ(sim.synapses.from[i], genome.synapses[i].from);
        EXPECT_EQ(sim.synapses.to[i], genome.synapses[i].to);
        EXPECT_FLOAT_EQ(sim.synapses.weight[i], genome.synapses[i].weight);
    }
}

TEST(SimStateTest, ActuatorDataDecoded) {
    auto genome = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(genome);

    // Tetrahedron genome has 1 actuator bar (bar 0)
    EXPECT_EQ(sim.actuators.size(), 1u);
    EXPECT_EQ(sim.actuators.constraint_idx[0], 0u);  // bar 0
    EXPECT_EQ(sim.actuators.neuron_idx[0], 1u);       // motor neuron at index 1
    EXPECT_FLOAT_EQ(sim.actuators.base_rest_length[0], genome.bars[0].rest_length);
    EXPECT_FLOAT_EQ(sim.actuators.amplitude[0], 0.3f);
}

// =========================================================================
// Multi-organism: verify index remapping
// =========================================================================

TEST(SimStateTest, TwoOrganismsVertexOffset) {
    auto g1 = make_tetrahedron_genome(1);
    auto g2 = make_tetrahedron_genome(2);

    SimState sim;
    sim.add_organism(g1);
    sim.add_organism(g2);

    EXPECT_EQ(sim.organism_count(), 2u);
    EXPECT_EQ(sim.total_vertices(), 8u);  // 4 + 4
    EXPECT_EQ(sim.total_constraints(), 12u);  // 6 + 6

    // First organism: offset 0
    EXPECT_EQ(sim.organisms[0].vertex_offset, 0u);
    EXPECT_EQ(sim.organisms[0].vertex_count, 4u);

    // Second organism: offset 4
    EXPECT_EQ(sim.organisms[1].vertex_offset, 4u);
    EXPECT_EQ(sim.organisms[1].vertex_count, 4u);
}

TEST(SimStateTest, TwoOrganismsConstraintRemapping) {
    auto g1 = make_tetrahedron_genome(1);
    auto g2 = make_tetrahedron_genome(2);

    SimState sim;
    sim.add_organism(g1);
    sim.add_organism(g2);

    // Second organism's constraints should reference global vertex indices [4..7]
    const auto& s2 = sim.organisms[1];
    for (uint32_t i = s2.constraint_offset; i < s2.constraint_offset + s2.constraint_count; ++i) {
        EXPECT_GE(sim.constraints.v0[i], 4u)
            << "Constraint " << i << " v0 should be remapped to global indices";
        EXPECT_GE(sim.constraints.v1[i], 4u);
        EXPECT_LT(sim.constraints.v0[i], 8u);
        EXPECT_LT(sim.constraints.v1[i], 8u);
    }
}

TEST(SimStateTest, TwoOrganismsSynapseRemapping) {
    auto g1 = make_tetrahedron_genome(1);
    auto g2 = make_tetrahedron_genome(2);

    SimState sim;
    sim.add_organism(g1);
    sim.add_organism(g2);

    // Second organism's synapses should reference global neuron indices [2..3]
    const auto& s2 = sim.organisms[1];
    for (uint32_t i = s2.synapse_offset; i < s2.synapse_offset + s2.synapse_count; ++i) {
        EXPECT_GE(sim.synapses.from[i], s2.neuron_offset);
        EXPECT_LT(sim.synapses.from[i], s2.neuron_offset + s2.neuron_count);
        EXPECT_GE(sim.synapses.to[i], s2.neuron_offset);
        EXPECT_LT(sim.synapses.to[i], s2.neuron_offset + s2.neuron_count);
    }
}

TEST(SimStateTest, TwoOrganismsActuatorRemapping) {
    auto g1 = make_tetrahedron_genome(1);
    auto g2 = make_tetrahedron_genome(2);

    SimState sim;
    sim.add_organism(g1);
    sim.add_organism(g2);

    // Each tetrahedron has 1 actuator
    EXPECT_EQ(sim.actuators.size(), 2u);

    // Second organism's actuator should point to global constraint index 6 (offset 6 + local 0)
    const auto& s2 = sim.organisms[1];
    uint32_t act_idx = s2.actuator_offset;
    EXPECT_GE(sim.actuators.constraint_idx[act_idx], s2.constraint_offset);
    EXPECT_LT(sim.actuators.constraint_idx[act_idx],
              s2.constraint_offset + s2.constraint_count);
    EXPECT_GE(sim.actuators.neuron_idx[act_idx], s2.neuron_offset);
    EXPECT_LT(sim.actuators.neuron_idx[act_idx],
              s2.neuron_offset + s2.neuron_count);
}

// =========================================================================
// Random genome decoding
// =========================================================================

TEST(SimStateTest, RandomGenomeDecode) {
    SimState sim;
    for (int i = 0; i < 10; ++i) {
        auto g = make_random_genome(i);
        sim.add_organism(g);
    }

    EXPECT_EQ(sim.organism_count(), 10u);
    EXPECT_GT(sim.total_vertices(), 0u);
    EXPECT_GT(sim.total_constraints(), 0u);

    // Verify all arrays are consistently sized
    EXPECT_EQ(sim.vertices.pos_x.size(), sim.vertices.pos_y.size());
    EXPECT_EQ(sim.vertices.pos_x.size(), sim.vertices.pos_z.size());
    EXPECT_EQ(sim.vertices.pos_x.size(), sim.vertices.vel_x.size());
    EXPECT_EQ(sim.vertices.pos_x.size(), sim.vertices.inv_mass.size());
    EXPECT_EQ(sim.constraints.v0.size(), sim.constraints.v1.size());
    EXPECT_EQ(sim.constraints.v0.size(), sim.constraints.rest_length.size());
    EXPECT_EQ(sim.neurons.state.size(), sim.neurons.bias.size());
    EXPECT_EQ(sim.neurons.state.size(), sim.neurons.tau.size());
    EXPECT_EQ(sim.synapses.from.size(), sim.synapses.to.size());
    EXPECT_EQ(sim.actuators.constraint_idx.size(), sim.actuators.neuron_idx.size());
}

TEST(SimStateTest, RandomGenomeSlicesContiguous) {
    SimState sim;
    for (int i = 0; i < 5; ++i) {
        sim.add_organism(make_random_genome(i));
    }

    // Verify slices are contiguous and non-overlapping
    uint32_t expected_v = 0, expected_c = 0, expected_n = 0;
    for (size_t i = 0; i < sim.organisms.size(); ++i) {
        const auto& s = sim.organisms[i];
        EXPECT_EQ(s.vertex_offset, expected_v) << "Organism " << i;
        EXPECT_EQ(s.constraint_offset, expected_c) << "Organism " << i;
        EXPECT_EQ(s.neuron_offset, expected_n) << "Organism " << i;
        expected_v += s.vertex_count;
        expected_c += s.constraint_count;
        expected_n += s.neuron_count;
    }
    EXPECT_EQ(expected_v, static_cast<uint32_t>(sim.total_vertices()));
    EXPECT_EQ(expected_c, static_cast<uint32_t>(sim.total_constraints()));
    EXPECT_EQ(expected_n, static_cast<uint32_t>(sim.neurons.size()));
}

// =========================================================================
// Center-of-mass and fitness
// =========================================================================

TEST(SimStateTest, OrganismComMatchesGenome) {
    auto g = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(g);

    Vec3 sim_com = sim.organism_com(0);
    Vec3 genome_com = g.center_of_mass();

    EXPECT_NEAR(sim_com.x(), genome_com.x(), 1e-5f);
    EXPECT_NEAR(sim_com.y(), genome_com.y(), 1e-5f);
    EXPECT_NEAR(sim_com.z(), genome_com.z(), 1e-5f);
}

TEST(SimStateTest, ZeroDisplacementAtStart) {
    auto g = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(g);

    // No movement yet → displacement should be 0
    EXPECT_NEAR(sim.organism_displacement(0), 0.0f, 1e-5f);
}

TEST(SimStateTest, DisplacementAfterManualMove) {
    auto g = make_tetrahedron_genome(1);
    SimState sim;
    sim.add_organism(g);

    // Manually shift all vertices +10 in X
    const auto& s = sim.organisms[0];
    for (uint32_t i = s.vertex_offset; i < s.vertex_offset + s.vertex_count; ++i) {
        sim.vertices.pos_x[i] += 10.0f;
    }

    float disp = sim.organism_displacement(0);
    EXPECT_NEAR(disp, 10.0f, 1e-4f);
}

TEST(SimStateTest, ComputeAllFitness) {
    SimState sim;
    sim.add_organism(make_tetrahedron_genome(1));
    sim.add_organism(make_tetrahedron_genome(2));

    // Move first organism +5 in X
    const auto& s0 = sim.organisms[0];
    for (uint32_t i = s0.vertex_offset; i < s0.vertex_offset + s0.vertex_count; ++i) {
        sim.vertices.pos_x[i] += 5.0f;
    }

    // Move second organism +3 in Z
    const auto& s1 = sim.organisms[1];
    for (uint32_t i = s1.vertex_offset; i < s1.vertex_offset + s1.vertex_count; ++i) {
        sim.vertices.pos_z[i] += 3.0f;
    }

    sim.compute_all_fitness();

    EXPECT_NEAR(sim.organisms[0].fitness, 5.0f, 1e-4f);
    EXPECT_NEAR(sim.organisms[1].fitness, 3.0f, 1e-4f);
}

// =========================================================================
// Clear / reset
// =========================================================================

TEST(SimStateTest, ClearResetsEverything) {
    SimState sim;
    sim.add_organism(make_tetrahedron_genome(1));
    sim.add_organism(make_random_genome(2));
    sim.tick = 100;

    sim.clear();

    EXPECT_EQ(sim.organism_count(), 0u);
    EXPECT_EQ(sim.total_vertices(), 0u);
    EXPECT_EQ(sim.total_constraints(), 0u);
    EXPECT_EQ(sim.neurons.size(), 0u);
    EXPECT_EQ(sim.synapses.size(), 0u);
    EXPECT_EQ(sim.actuators.size(), 0u);
    EXPECT_EQ(sim.tick, 0u);
}

// =========================================================================
// SoA layout verification — arrays are flat and cache-friendly
// =========================================================================

TEST(SimStateTest, SoAMemoryContiguity) {
    SimState sim;
    for (int i = 0; i < 20; ++i) {
        sim.add_organism(make_random_genome(i));
    }

    // Verify pos_x data is contiguous (std::vector guarantees this,
    // but let's be explicit about the property we depend on)
    if (sim.total_vertices() > 1) {
        const float* px = sim.vertices.pos_x.data();
        const float* px_last = &sim.vertices.pos_x.back();
        ptrdiff_t expected_span = static_cast<ptrdiff_t>(sim.total_vertices() - 1);
        EXPECT_EQ(px_last - px, expected_span)
            << "pos_x array should be contiguous";
    }

    // Same for constraint arrays
    if (sim.total_constraints() > 1) {
        const uint32_t* cv0 = sim.constraints.v0.data();
        const uint32_t* cv0_last = &sim.constraints.v0.back();
        ptrdiff_t expected_span = static_cast<ptrdiff_t>(sim.total_constraints() - 1);
        EXPECT_EQ(cv0_last - cv0, expected_span)
            << "Constraint v0 array should be contiguous";
    }
}

// =========================================================================
// Pinned vertex (zero mass → inv_mass = 0)
// =========================================================================

TEST(SimStateTest, PinnedVertexInvMassZero) {
    Genome g = make_tetrahedron_genome(1);
    // Pin vertex 0
    g.vertices[0].mass = 0.0f;

    SimState sim;
    sim.add_organism(g);

    EXPECT_FLOAT_EQ(sim.vertices.inv_mass[0], 0.0f)
        << "Zero-mass vertex should have inv_mass = 0 (pinned)";
    EXPECT_GT(sim.vertices.inv_mass[1], 0.0f)
        << "Normal vertex should have positive inv_mass";
}
