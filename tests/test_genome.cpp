#include <gtest/gtest.h>
#include <tastyfish/genome.h>
#include <cmath>

using namespace tastyfish;

// =========================================================================
// Vec3 basics
// =========================================================================

TEST(Vec3Test, Arithmetic) {
    Vec3 a(1, 2, 3);
    Vec3 b(4, 5, 6);
    auto c = a + b;
    EXPECT_FLOAT_EQ(c.x(), 5.0f);
    EXPECT_FLOAT_EQ(c.y(), 7.0f);
    EXPECT_FLOAT_EQ(c.z(), 9.0f);

    auto d = b - a;
    EXPECT_FLOAT_EQ(d.x(), 3.0f);

    auto e = a * 2.0f;
    EXPECT_FLOAT_EQ(e.x(), 2.0f);
    EXPECT_FLOAT_EQ(e.z(), 6.0f);
}

TEST(Vec3Test, LengthAndNormalize) {
    Vec3 v(3, 4, 0);
    EXPECT_FLOAT_EQ(v.norm(), 5.0f);
    EXPECT_FLOAT_EQ(v.squaredNorm(), 25.0f);

    auto n = v.normalized();
    EXPECT_NEAR(n.norm(), 1.0f, 1e-6f);
    EXPECT_FLOAT_EQ(n.x(), 0.6f);
    EXPECT_FLOAT_EQ(n.y(), 0.8f);
}

TEST(Vec3Test, ZeroNormalize) {
    Vec3 zero = Vec3::Zero();
    auto n = safe_normalized(zero);
    EXPECT_FLOAT_EQ(n.norm(), 0.0f);
}

TEST(Vec3Test, Distance) {
    Vec3 a = Vec3::Zero();
    Vec3 b(3, 4, 0);
    EXPECT_FLOAT_EQ(distance(a, b), 5.0f);
}

// =========================================================================
// Tetrahedron genome (deterministic fixture)
// =========================================================================

TEST(GenomeTest, TetrahedronConstruction) {
    auto g = make_tetrahedron_genome(42);
    EXPECT_EQ(g.id, 42u);
    EXPECT_EQ(g.vertices.size(), 4u);
    EXPECT_EQ(g.bars.size(), 6u);
    EXPECT_EQ(g.neurons.size(), 2u);
    EXPECT_EQ(g.synapses.size(), 1u);
}

TEST(GenomeTest, TetrahedronIsValid) {
    auto g = make_tetrahedron_genome(1);
    EXPECT_TRUE(g.is_valid());
}

TEST(GenomeTest, TetrahedronCounts) {
    auto g = make_tetrahedron_genome(1);
    EXPECT_EQ(g.actuator_count(), 1);
    EXPECT_EQ(g.sensor_count(), 1);
    EXPECT_EQ(g.motor_count(), 1);
}

TEST(GenomeTest, TetrahedronCenterOfMass) {
    auto g = make_tetrahedron_genome(1);
    auto com = g.center_of_mass();
    // All masses equal → CoM is average of positions
    float avg_x = 0, avg_y = 0, avg_z = 0;
    for (const auto& v : g.vertices) {
        avg_x += v.pos.x(); avg_y += v.pos.y(); avg_z += v.pos.z();
    }
    avg_x /= 4; avg_y /= 4; avg_z /= 4;
    EXPECT_NEAR(com.x(), avg_x, 1e-5f);
    EXPECT_NEAR(com.y(), avg_y, 1e-5f);
    EXPECT_NEAR(com.z(), avg_z, 1e-5f);
}

// =========================================================================
// Random genome
// =========================================================================

TEST(GenomeTest, RandomGenomeDefaults) {
    auto g = make_random_genome(0);
    EXPECT_TRUE(g.is_valid()) << "Random genome should pass validation";
    EXPECT_GE(g.vertices.size(), 4u);
    EXPECT_LE(g.vertices.size(), 12u);
    EXPECT_GE(g.bars.size(), g.vertices.size() - 1);  // at least spanning tree
    EXPECT_GE(g.neurons.size(), 2u);
}

TEST(GenomeTest, RandomGenomeDeterministic) {
    // Same id + same seed config → identical genome
    auto g1 = make_random_genome(7);
    auto g2 = make_random_genome(7);
    EXPECT_EQ(g1.vertices.size(), g2.vertices.size());
    EXPECT_EQ(g1.bars.size(), g2.bars.size());
    EXPECT_EQ(g1.neurons.size(), g2.neurons.size());
    EXPECT_EQ(g1.synapses.size(), g2.synapses.size());
    for (size_t i = 0; i < g1.vertices.size(); ++i) {
        EXPECT_FLOAT_EQ(g1.vertices[i].pos.x(), g2.vertices[i].pos.x());
    }
}

TEST(GenomeTest, DifferentIdsProduceDifferentGenomes) {
    auto g1 = make_random_genome(0);
    auto g2 = make_random_genome(1);
    // Very unlikely to be identical — just check vertex count or positions differ
    bool any_diff = (g1.vertices.size() != g2.vertices.size());
    if (!any_diff && !g1.vertices.empty()) {
        any_diff = (g1.vertices[0].pos.x() != g2.vertices[0].pos.x());
    }
    EXPECT_TRUE(any_diff);
}

TEST(GenomeTest, RandomGenomeHasActuators) {
    // With default 30% actuator fraction, at least some genomes should have actuators
    int total_actuators = 0;
    for (int i = 0; i < 10; ++i) {
        auto g = make_random_genome(i);
        total_actuators += g.actuator_count();
    }
    EXPECT_GT(total_actuators, 0) << "At least some random genomes should have actuators";
}

// =========================================================================
// Validation edge cases
// =========================================================================

TEST(GenomeTest, EmptyGenomeInvalid) {
    Genome g;
    EXPECT_FALSE(g.is_valid());
}

TEST(GenomeTest, SingleVertexInvalid) {
    Genome g;
    g.vertices.push_back({0, Vec3(0, 0, 0), 1.0f});
    EXPECT_FALSE(g.is_valid());  // need at least 2 vertices + 1 bar
}

TEST(GenomeTest, BarReferencingInvalidVertex) {
    Genome g;
    g.vertices = {{0, Vec3(0,0,0), 1}, {1, Vec3(1,0,0), 1}};
    g.bars = {{0, 0, 99, 1.0f, 1.0f, false, 0, 0.3f}};  // v1=99 invalid
    EXPECT_FALSE(g.is_valid());
}

TEST(GenomeTest, SelfLoopBarInvalid) {
    Genome g;
    g.vertices = {{0, Vec3(0,0,0), 1}, {1, Vec3(1,0,0), 1}};
    g.bars = {{0, 0, 0, 1.0f, 1.0f, false, 0, 0.3f}};  // v0==v1
    EXPECT_FALSE(g.is_valid());
}

TEST(GenomeTest, ZeroRestLengthInvalid) {
    Genome g;
    g.vertices = {{0, Vec3(0,0,0), 1}, {1, Vec3(1,0,0), 1}};
    g.bars = {{0, 0, 1, 0.0f, 1.0f, false, 0, 0.3f}};  // rest_length=0
    EXPECT_FALSE(g.is_valid());
}

TEST(GenomeTest, ActuatorBadNeuronIdx) {
    Genome g;
    g.vertices = {{0, Vec3(0,0,0), 1}, {1, Vec3(1,0,0), 1}};
    g.bars = {{0, 0, 1, 1.0f, 1.0f, true, 5, 0.3f}};  // neuron 5 doesn't exist
    g.neurons = {{0, 0, 1, 0, Neuron::Role::Motor}};
    EXPECT_FALSE(g.is_valid());
}

TEST(GenomeTest, SynapseReferencingInvalidNeuron) {
    Genome g;
    g.vertices = {{0, Vec3(0,0,0), 1}, {1, Vec3(1,0,0), 1}};
    g.bars = {{0, 0, 1, 1.0f, 1.0f, false, 0, 0.3f}};
    g.neurons = {{0, 0, 1, 0, Neuron::Role::Hidden}};
    g.synapses = {{0, 99, 1.0f}};  // neuron 99 doesn't exist
    EXPECT_FALSE(g.is_valid());
}

TEST(GenomeTest, NegativeTauInvalid) {
    Genome g;
    g.vertices = {{0, Vec3(0,0,0), 1}, {1, Vec3(1,0,0), 1}};
    g.bars = {{0, 0, 1, 1.0f, 1.0f, false, 0, 0.3f}};
    g.neurons = {{0, 0, -1.0f, 0, Neuron::Role::Hidden}};  // tau < 0
    EXPECT_FALSE(g.is_valid());
}

// =========================================================================
// Serialization round-trip
// =========================================================================

TEST(GenomeSerializationTest, TetrahedronRoundTrip) {
    auto original = make_tetrahedron_genome(42);
    auto bytes = serialize(original);
    EXPECT_GT(bytes.size(), 0u);

    Genome decoded;
    EXPECT_TRUE(deserialize(bytes, decoded));

    EXPECT_EQ(decoded.id, original.id);
    EXPECT_EQ(decoded.vertices.size(), original.vertices.size());
    EXPECT_EQ(decoded.bars.size(), original.bars.size());
    EXPECT_EQ(decoded.neurons.size(), original.neurons.size());
    EXPECT_EQ(decoded.synapses.size(), original.synapses.size());

    // Spot-check values
    for (size_t i = 0; i < original.vertices.size(); ++i) {
        EXPECT_FLOAT_EQ(decoded.vertices[i].pos.x(), original.vertices[i].pos.x());
        EXPECT_FLOAT_EQ(decoded.vertices[i].pos.y(), original.vertices[i].pos.y());
        EXPECT_FLOAT_EQ(decoded.vertices[i].pos.z(), original.vertices[i].pos.z());
        EXPECT_FLOAT_EQ(decoded.vertices[i].mass, original.vertices[i].mass);
    }

    for (size_t i = 0; i < original.bars.size(); ++i) {
        EXPECT_EQ(decoded.bars[i].v0, original.bars[i].v0);
        EXPECT_EQ(decoded.bars[i].v1, original.bars[i].v1);
        EXPECT_FLOAT_EQ(decoded.bars[i].rest_length, original.bars[i].rest_length);
        EXPECT_EQ(decoded.bars[i].is_actuator, original.bars[i].is_actuator);
        EXPECT_EQ(decoded.bars[i].neuron_idx, original.bars[i].neuron_idx);
    }

    for (size_t i = 0; i < original.neurons.size(); ++i) {
        EXPECT_FLOAT_EQ(decoded.neurons[i].bias, original.neurons[i].bias);
        EXPECT_FLOAT_EQ(decoded.neurons[i].tau, original.neurons[i].tau);
        EXPECT_EQ(static_cast<int>(decoded.neurons[i].role),
                  static_cast<int>(original.neurons[i].role));
    }

    for (size_t i = 0; i < original.synapses.size(); ++i) {
        EXPECT_EQ(decoded.synapses[i].from, original.synapses[i].from);
        EXPECT_EQ(decoded.synapses[i].to, original.synapses[i].to);
        EXPECT_FLOAT_EQ(decoded.synapses[i].weight, original.synapses[i].weight);
    }
}

TEST(GenomeSerializationTest, RandomGenomeRoundTrip) {
    for (int i = 0; i < 5; ++i) {
        auto original = make_random_genome(i);
        auto bytes = serialize(original);
        Genome decoded;
        EXPECT_TRUE(deserialize(bytes, decoded))
            << "Round-trip failed for random genome " << i;
        EXPECT_EQ(decoded.vertices.size(), original.vertices.size());
        EXPECT_EQ(decoded.bars.size(), original.bars.size());
        EXPECT_EQ(decoded.neurons.size(), original.neurons.size());
        EXPECT_EQ(decoded.synapses.size(), original.synapses.size());
        EXPECT_TRUE(decoded.is_valid());
    }
}

TEST(GenomeSerializationTest, TruncatedDataFails) {
    auto g = make_tetrahedron_genome(1);
    auto bytes = serialize(g);
    // Chop off the last 20 bytes
    bytes.resize(bytes.size() - 20);
    Genome decoded;
    EXPECT_FALSE(deserialize(bytes, decoded));
}

TEST(GenomeSerializationTest, BadMagicFails) {
    auto bytes = serialize(make_tetrahedron_genome(1));
    bytes[0] = 0xFF;  // corrupt magic
    Genome decoded;
    EXPECT_FALSE(deserialize(bytes, decoded));
}

TEST(GenomeSerializationTest, EmptyBufferFails) {
    Genome decoded;
    EXPECT_FALSE(deserialize(nullptr, 0, decoded));
}
