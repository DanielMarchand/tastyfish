#pragma once
/// @file genome.h  –  Variable-length genome representing a complete robot.
///
/// A Genome holds the blueprint for a Golem-style robot: 3D vertices
/// connected by bars (some of which are actuators), and a CTRNN neural
/// network defined by neurons and synapses.
///
/// Genomes are the unit of evolution.  They are copied, mutated, crossed
/// over, serialized across MPI ranks, and decoded into PBD physics state.

#include <tastyfish/morphology.h>
#include <cstdint>
#include <string>
#include <vector>

namespace tastyfish {

/// A complete robotic organism blueprint.
struct Genome {
    uint64_t id = 0;

    // --- Morphology ---
    std::vector<Vertex>  vertices;
    std::vector<Bar>     bars;

    // --- Neural control ---
    std::vector<Neuron>  neurons;
    std::vector<Synapse> synapses;

    // --- Runtime metadata (not serialized as genome) ---
    float fitness = 0.0f;

    // -----------------------------------------------------------------
    // Queries
    // -----------------------------------------------------------------

    /// Number of actuator bars.
    int actuator_count() const;

    /// Number of sensor neurons.
    int sensor_count() const;

    /// Number of motor neurons.
    int motor_count() const;

    /// True if the genome passes basic structural integrity checks:
    ///   - bar endpoints reference valid vertex indices
    ///   - synapse endpoints reference valid neuron indices
    ///   - actuator bars reference valid motor neuron indices
    ///   - at least 2 vertices and 1 bar
    ///   - all taus > 0
    bool is_valid() const;

    /// Compute the center of mass of the vertices.
    Vec3 center_of_mass() const;
};

// -------------------------------------------------------------------------
// Genome factory – create seed genomes for evolution
// -------------------------------------------------------------------------

/// Configuration for random genome generation.
struct GenomeSeedConfig {
    int   min_vertices = 4;
    int   max_vertices = 12;
    float spawn_radius = 2.0f;    ///< Random vertex positions within this radius
    float min_bar_length = 0.3f;
    float max_bar_length = 3.0f;
    float bar_stiffness  = 0.8f;
    int   min_neurons = 2;
    int   max_neurons = 8;
    float synapse_density = 0.3f; ///< Probability of a synapse between any two neurons
    float actuator_fraction = 0.3f; ///< Fraction of bars that become actuators
    int   seed = 42;
};

/// Generate a random seed genome.
Genome make_random_genome(uint64_t id, const GenomeSeedConfig& cfg = {});

/// Generate a minimal "tetrahedron" genome: 4 vertices, 6 bars, 2 neurons.
/// Useful as a deterministic test fixture.
Genome make_tetrahedron_genome(uint64_t id);

// -------------------------------------------------------------------------
// Serialization  –  flat byte buffer for MPI transmission / checkpointing
// -------------------------------------------------------------------------

/// Serialize a genome to a byte buffer.
std::vector<uint8_t> serialize(const Genome& g);

/// Deserialize a genome from a byte buffer.  Returns false on error.
bool deserialize(const uint8_t* data, size_t len, Genome& out);
bool deserialize(const std::vector<uint8_t>& buf, Genome& out);

} // namespace tastyfish
