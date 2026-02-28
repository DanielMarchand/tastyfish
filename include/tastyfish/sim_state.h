#pragma once
/// @file sim_state.h  –  Structure-of-Arrays runtime state for physics + neural simulation.
///
/// This is the ECS / Data-Oriented Design layer.  Genomes (AoS blueprints)
/// are "decoded" into SimState (SoA runtime arrays) before simulation.
/// Systems (PBD physics, CTRNN neural, actuator mapping) iterate linearly
/// over these contiguous arrays for maximum cache efficiency and future
/// SIMD / GPU portability.
///
/// Design rationale:
///   - Entity = integer index into parallel arrays (not an object).
///   - Components = plain float/uint32_t arrays (no virtuals, no pointers).
///   - Systems = free functions operating on SimState (defined elsewhere).
///   - Genome is never touched during simulation; only SimState is read/written.

#include <tastyfish/morphology.h>
#include <tastyfish/genome.h>
#include <cstdint>
#include <vector>
#include <Eigen/Core>

namespace tastyfish {

// =========================================================================
// Organism instance — one robot being simulated
// =========================================================================

/// Tracks where a single organism's data lives within the global SoA arrays.
/// All indices are offsets into the corresponding SimState arrays.
struct OrganismSlice {
    uint64_t genome_id  = 0;

    // Vertex range: [vertex_offset, vertex_offset + vertex_count)
    uint32_t vertex_offset = 0;
    uint32_t vertex_count  = 0;

    // Constraint (bar) range
    uint32_t constraint_offset = 0;
    uint32_t constraint_count  = 0;

    // Neuron range
    uint32_t neuron_offset = 0;
    uint32_t neuron_count  = 0;

    // Synapse range
    uint32_t synapse_offset = 0;
    uint32_t synapse_count  = 0;

    // Actuator range
    uint32_t actuator_offset = 0;
    uint32_t actuator_count  = 0;

    // Fitness tracking
    Vec3  initial_com = Vec3::Zero();   ///< Center-of-mass at start of evaluation
    float fitness     = 0.0f;
};

// =========================================================================
// SoA component arrays — the core ECS data
// =========================================================================

/// Position Based Dynamics vertex state (SoA).
/// Each element corresponds to one vertex across all organisms.
struct VertexArrays {
    // Current positions
    std::vector<float> pos_x;
    std::vector<float> pos_y;
    std::vector<float> pos_z;

    // Velocities
    std::vector<float> vel_x;
    std::vector<float> vel_y;
    std::vector<float> vel_z;

    // Predicted positions (PBD solver workspace)
    std::vector<float> pred_x;
    std::vector<float> pred_y;
    std::vector<float> pred_z;

    // Inverse mass (0 = pinned/infinite mass)
    std::vector<float> inv_mass;

    size_t size() const { return pos_x.size(); }

    // Eigen::Map accessors for zero-copy bulk operations
    Eigen::Map<Eigen::VectorXf> pos_x_map() { return {pos_x.data(), static_cast<Eigen::Index>(pos_x.size())}; }
    Eigen::Map<Eigen::VectorXf> pos_y_map() { return {pos_y.data(), static_cast<Eigen::Index>(pos_y.size())}; }
    Eigen::Map<Eigen::VectorXf> pos_z_map() { return {pos_z.data(), static_cast<Eigen::Index>(pos_z.size())}; }
    Eigen::Map<Eigen::VectorXf> vel_x_map() { return {vel_x.data(), static_cast<Eigen::Index>(vel_x.size())}; }
    Eigen::Map<Eigen::VectorXf> vel_y_map() { return {vel_y.data(), static_cast<Eigen::Index>(vel_y.size())}; }
    Eigen::Map<Eigen::VectorXf> vel_z_map() { return {vel_z.data(), static_cast<Eigen::Index>(vel_z.size())}; }
    Eigen::Map<Eigen::VectorXf> pred_x_map() { return {pred_x.data(), static_cast<Eigen::Index>(pred_x.size())}; }
    Eigen::Map<Eigen::VectorXf> pred_y_map() { return {pred_y.data(), static_cast<Eigen::Index>(pred_y.size())}; }
    Eigen::Map<Eigen::VectorXf> pred_z_map() { return {pred_z.data(), static_cast<Eigen::Index>(pred_z.size())}; }
    Eigen::Map<Eigen::VectorXf> inv_mass_map() { return {inv_mass.data(), static_cast<Eigen::Index>(inv_mass.size())}; }
    Eigen::Map<const Eigen::VectorXf> pos_x_map() const { return {pos_x.data(), static_cast<Eigen::Index>(pos_x.size())}; }
    Eigen::Map<const Eigen::VectorXf> pos_y_map() const { return {pos_y.data(), static_cast<Eigen::Index>(pos_y.size())}; }
    Eigen::Map<const Eigen::VectorXf> pos_z_map() const { return {pos_z.data(), static_cast<Eigen::Index>(pos_z.size())}; }
    Eigen::Map<const Eigen::VectorXf> inv_mass_map() const { return {inv_mass.data(), static_cast<Eigen::Index>(inv_mass.size())}; }

    void reserve(size_t n) {
        pos_x.reserve(n); pos_y.reserve(n); pos_z.reserve(n);
        vel_x.reserve(n); vel_y.reserve(n); vel_z.reserve(n);
        pred_x.reserve(n); pred_y.reserve(n); pred_z.reserve(n);
        inv_mass.reserve(n);
    }

    void resize(size_t n) {
        pos_x.resize(n, 0.f); pos_y.resize(n, 0.f); pos_z.resize(n, 0.f);
        vel_x.resize(n, 0.f); vel_y.resize(n, 0.f); vel_z.resize(n, 0.f);
        pred_x.resize(n, 0.f); pred_y.resize(n, 0.f); pred_z.resize(n, 0.f);
        inv_mass.resize(n, 1.f);
    }

    void clear() {
        pos_x.clear(); pos_y.clear(); pos_z.clear();
        vel_x.clear(); vel_y.clear(); vel_z.clear();
        pred_x.clear(); pred_y.clear(); pred_z.clear();
        inv_mass.clear();
    }
};

/// Distance constraint arrays (SoA) — one per bar.
struct ConstraintArrays {
    std::vector<uint32_t> v0;           ///< Global vertex index of endpoint 0
    std::vector<uint32_t> v1;           ///< Global vertex index of endpoint 1
    std::vector<float>    rest_length;  ///< Target distance
    std::vector<float>    stiffness;    ///< PBD stiffness / compliance

    size_t size() const { return v0.size(); }

    void reserve(size_t n) {
        v0.reserve(n); v1.reserve(n);
        rest_length.reserve(n); stiffness.reserve(n);
    }

    void clear() {
        v0.clear(); v1.clear();
        rest_length.clear(); stiffness.clear();
    }
};

/// Neuron state arrays (SoA) — CTRNN runtime.
struct NeuronArrays {
    std::vector<float>   state;     ///< Activation y
    std::vector<float>   bias;
    std::vector<float>   tau;       ///< Time constant
    std::vector<uint8_t> role;      ///< Neuron::Role cast to uint8_t
    std::vector<float>   input;     ///< External sensory input (zeroed each step)
    std::vector<float>   output;    ///< σ(state + bias), computed each step

    size_t size() const { return state.size(); }

    // Eigen::Map accessors for zero-copy bulk operations
    Eigen::Map<Eigen::VectorXf> state_map() { return {state.data(), static_cast<Eigen::Index>(state.size())}; }
    Eigen::Map<Eigen::VectorXf> bias_map()  { return {bias.data(), static_cast<Eigen::Index>(bias.size())}; }
    Eigen::Map<Eigen::VectorXf> tau_map()   { return {tau.data(), static_cast<Eigen::Index>(tau.size())}; }
    Eigen::Map<Eigen::VectorXf> input_map() { return {input.data(), static_cast<Eigen::Index>(input.size())}; }
    Eigen::Map<Eigen::VectorXf> output_map(){ return {output.data(), static_cast<Eigen::Index>(output.size())}; }
    Eigen::Map<const Eigen::VectorXf> state_map() const { return {state.data(), static_cast<Eigen::Index>(state.size())}; }
    Eigen::Map<const Eigen::VectorXf> bias_map()  const { return {bias.data(), static_cast<Eigen::Index>(bias.size())}; }
    Eigen::Map<const Eigen::VectorXf> output_map() const { return {output.data(), static_cast<Eigen::Index>(output.size())}; }

    void reserve(size_t n) {
        state.reserve(n); bias.reserve(n); tau.reserve(n);
        role.reserve(n); input.reserve(n); output.reserve(n);
    }

    void clear() {
        state.clear(); bias.clear(); tau.clear();
        role.clear(); input.clear(); output.clear();
    }
};

/// Synapse arrays (SoA) — directed connections.
/// Indices are GLOBAL neuron indices (offset already applied).
struct SynapseArrays {
    std::vector<uint32_t> from;     ///< Global neuron index
    std::vector<uint32_t> to;       ///< Global neuron index
    std::vector<float>    weight;

    size_t size() const { return from.size(); }

    void reserve(size_t n) {
        from.reserve(n); to.reserve(n); weight.reserve(n);
    }

    void clear() {
        from.clear(); to.clear(); weight.clear();
    }
};

/// Actuator mapping arrays (SoA) — links motor neuron output to bar rest length.
struct ActuatorArrays {
    std::vector<uint32_t> constraint_idx;  ///< Global constraint (bar) index
    std::vector<uint32_t> neuron_idx;      ///< Global neuron index (motor neuron)
    std::vector<float>    base_rest_length; ///< Original rest length from genome
    std::vector<float>    amplitude;        ///< Modulation amplitude

    size_t size() const { return constraint_idx.size(); }

    void reserve(size_t n) {
        constraint_idx.reserve(n); neuron_idx.reserve(n);
        base_rest_length.reserve(n); amplitude.reserve(n);
    }

    void clear() {
        constraint_idx.clear(); neuron_idx.clear();
        base_rest_length.clear(); amplitude.clear();
    }
};

// =========================================================================
// SimState — the complete runtime state for one batch of organisms
// =========================================================================

/// Holds all SoA arrays for simulating a batch of organisms simultaneously.
///
/// Usage pattern:
///   1. Create SimState
///   2. Call add_organism() for each genome in the population
///   3. Run simulation systems (PBD, CTRNN, actuator) in a loop
///   4. Read back fitness from organism_slices
///
/// All systems operate on the flat arrays; they never touch Genome.
struct SimState {

    // --- Organism bookkeeping ---
    std::vector<OrganismSlice> organisms;

    // --- SoA component arrays ---
    VertexArrays     vertices;
    ConstraintArrays constraints;
    NeuronArrays     neurons;
    SynapseArrays    synapses;
    ActuatorArrays   actuators;

    // --- Simulation time ---
    uint64_t tick = 0;
    float    dt   = 1.0f / 60.0f;  ///< Time step (seconds)

    // -----------------------------------------------------------------
    // Population building
    // -----------------------------------------------------------------

    /// Decode a genome and append its data to the SoA arrays.
    /// Returns the index into `organisms` for this organism.
    size_t add_organism(const Genome& genome);

    /// Clear all arrays and organism slices.  Resets tick to 0.
    void clear();

    /// Total number of organisms loaded.
    size_t organism_count() const { return organisms.size(); }

    /// Total number of vertices across all organisms.
    size_t total_vertices() const { return vertices.size(); }

    /// Total number of constraints across all organisms.
    size_t total_constraints() const { return constraints.size(); }

    // -----------------------------------------------------------------
    // Per-organism accessors (convenience; systems use raw arrays)
    // -----------------------------------------------------------------

    /// Compute center-of-mass for a specific organism.
    Vec3 organism_com(size_t org_idx) const;

    /// Compute fitness as Euclidean XZ displacement of CoM from initial.
    float organism_displacement(size_t org_idx) const;

    /// Write displacement-based fitness into each OrganismSlice.
    void compute_all_fitness();

private:
    /// Compute center-of-mass over a range of vertices in the SoA arrays.
    Vec3 compute_com_range(uint32_t offset, uint32_t count) const;
};

} // namespace tastyfish
