#include <tastyfish/sim_state.h>
#include <cmath>

namespace tastyfish {

// =========================================================================
// SimState — genome decode (Genome AoS → SimState SoA)
// =========================================================================

size_t SimState::add_organism(const Genome& genome) {
    OrganismSlice slice;
    slice.genome_id = genome.id;

    // --- Vertices ---
    const uint32_t v_off = static_cast<uint32_t>(vertices.size());
    slice.vertex_offset = v_off;
    slice.vertex_count  = static_cast<uint32_t>(genome.vertices.size());

    for (const auto& v : genome.vertices) {
        vertices.pos_x.push_back(v.pos.x());
        vertices.pos_y.push_back(v.pos.y());
        vertices.pos_z.push_back(v.pos.z());
        vertices.vel_x.push_back(0.0f);
        vertices.vel_y.push_back(0.0f);
        vertices.vel_z.push_back(0.0f);
        vertices.pred_x.push_back(v.pos.x());
        vertices.pred_y.push_back(v.pos.y());
        vertices.pred_z.push_back(v.pos.z());
        vertices.inv_mass.push_back(v.mass > 0.0f ? 1.0f / v.mass : 0.0f);
    }

    // --- Constraints (bars) ---
    const uint32_t c_off = static_cast<uint32_t>(constraints.size());
    slice.constraint_offset = c_off;
    slice.constraint_count  = static_cast<uint32_t>(genome.bars.size());

    for (const auto& bar : genome.bars) {
        // Remap local vertex indices to global
        constraints.v0.push_back(v_off + bar.v0);
        constraints.v1.push_back(v_off + bar.v1);
        constraints.rest_length.push_back(bar.rest_length);
        constraints.stiffness.push_back(bar.stiffness);
    }

    // --- Neurons ---
    const uint32_t n_off = static_cast<uint32_t>(neurons.size());
    slice.neuron_offset = n_off;
    slice.neuron_count  = static_cast<uint32_t>(genome.neurons.size());

    for (const auto& neuron : genome.neurons) {
        neurons.state.push_back(neuron.state);
        neurons.bias.push_back(neuron.bias);
        neurons.tau.push_back(neuron.tau);
        neurons.role.push_back(static_cast<uint8_t>(neuron.role));
        neurons.input.push_back(0.0f);
        neurons.output.push_back(0.0f);
    }

    // --- Synapses ---
    const uint32_t s_off = static_cast<uint32_t>(synapses.size());
    slice.synapse_offset = s_off;
    slice.synapse_count  = static_cast<uint32_t>(genome.synapses.size());

    for (const auto& syn : genome.synapses) {
        // Remap local neuron indices to global
        synapses.from.push_back(n_off + syn.from);
        synapses.to.push_back(n_off + syn.to);
        synapses.weight.push_back(syn.weight);
    }

    // --- Actuators ---
    const uint32_t a_off = static_cast<uint32_t>(actuators.size());
    slice.actuator_offset = a_off;
    uint32_t act_count = 0;

    for (uint32_t i = 0; i < genome.bars.size(); ++i) {
        const auto& bar = genome.bars[i];
        if (bar.is_actuator) {
            actuators.constraint_idx.push_back(c_off + i);
            actuators.neuron_idx.push_back(n_off + bar.neuron_idx);
            actuators.base_rest_length.push_back(bar.rest_length);
            actuators.amplitude.push_back(bar.amplitude);
            ++act_count;
        }
    }
    slice.actuator_count = act_count;

    // --- Initial center-of-mass ---
    slice.initial_com = compute_com_range(v_off, slice.vertex_count);
    slice.fitness = 0.0f;

    const size_t org_idx = organisms.size();
    organisms.push_back(slice);
    return org_idx;
}

void SimState::clear() {
    organisms.clear();
    vertices.clear();
    constraints.clear();
    neurons.clear();
    synapses.clear();
    actuators.clear();
    tick = 0;
}

// =========================================================================
// Per-organism queries
// =========================================================================

Vec3 SimState::organism_com(size_t org_idx) const {
    const auto& s = organisms[org_idx];
    return compute_com_range(s.vertex_offset, s.vertex_count);
}

float SimState::organism_displacement(size_t org_idx) const {
    const auto& s = organisms[org_idx];
    Vec3 current = compute_com_range(s.vertex_offset, s.vertex_count);
    // XZ plane displacement (ground plane; Y is up)
    float dx = current.x() - s.initial_com.x();
    float dz = current.z() - s.initial_com.z();
    return std::sqrt(dx * dx + dz * dz);
}

void SimState::compute_all_fitness() {
    for (size_t i = 0; i < organisms.size(); ++i) {
        organisms[i].fitness = organism_displacement(i);
    }
}

// =========================================================================
// Internal helper
// =========================================================================

Vec3 SimState::compute_com_range(uint32_t offset, uint32_t count) const {
    if (count == 0) return Vec3::Zero();
    float total_mass = 0.0f;
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    for (uint32_t i = offset; i < offset + count; ++i) {
        float m = (vertices.inv_mass[i] > 0.0f) ? (1.0f / vertices.inv_mass[i]) : 1.0f;
        cx += vertices.pos_x[i] * m;
        cy += vertices.pos_y[i] * m;
        cz += vertices.pos_z[i] * m;
        total_mass += m;
    }
    if (total_mass > 0.0f) {
        cx /= total_mass;
        cy /= total_mass;
        cz /= total_mass;
    }
    return Vec3(cx, cy, cz);
}

} // namespace tastyfish
