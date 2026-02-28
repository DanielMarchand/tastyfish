#include <tastyfish/genome.h>
#include <algorithm>
#include <cstring>
#include <random>
#include <unordered_set>

namespace tastyfish {

// =========================================================================
// Genome queries
// =========================================================================

int Genome::actuator_count() const {
    return static_cast<int>(std::count_if(
        bars.begin(), bars.end(), [](const Bar& b) { return b.is_actuator; }));
}

int Genome::sensor_count() const {
    return static_cast<int>(std::count_if(
        neurons.begin(), neurons.end(),
        [](const Neuron& n) { return n.role == Neuron::Role::Sensor; }));
}

int Genome::motor_count() const {
    return static_cast<int>(std::count_if(
        neurons.begin(), neurons.end(),
        [](const Neuron& n) { return n.role == Neuron::Role::Motor; }));
}

bool Genome::is_valid() const {
    // Need at least 2 vertices and 1 bar to form any structure
    if (vertices.size() < 2 || bars.empty()) return false;

    const auto nv = static_cast<uint32_t>(vertices.size());
    const auto nn = static_cast<uint32_t>(neurons.size());

    for (const auto& bar : bars) {
        if (bar.v0 >= nv || bar.v1 >= nv) return false;
        if (bar.v0 == bar.v1) return false;
        if (bar.rest_length <= 0.0f) return false;
        if (bar.is_actuator) {
            if (nn == 0 || bar.neuron_idx >= nn) return false;
        }
    }

    for (const auto& syn : synapses) {
        if (syn.from >= nn || syn.to >= nn) return false;
    }

    for (const auto& neuron : neurons) {
        if (neuron.tau <= 0.0f) return false;
    }

    return true;
}

Vec3 Genome::center_of_mass() const {
    if (vertices.empty()) return {};
    float total_mass = 0.0f;
    Vec3 com{};
    for (const auto& v : vertices) {
        float m = (v.mass > 0.0f) ? v.mass : 1.0f;
        com.x += v.pos.x * m;
        com.y += v.pos.y * m;
        com.z += v.pos.z * m;
        total_mass += m;
    }
    if (total_mass > 0.0f) {
        com.x /= total_mass;
        com.y /= total_mass;
        com.z /= total_mass;
    }
    return com;
}

// =========================================================================
// Genome factory
// =========================================================================

Genome make_random_genome(uint64_t id, const GenomeSeedConfig& cfg) {
    std::mt19937 rng(cfg.seed + static_cast<unsigned>(id));
    Genome g;
    g.id = id;

    // --- Vertices ---
    std::uniform_int_distribution<int> n_verts_dist(cfg.min_vertices, cfg.max_vertices);
    int nv = n_verts_dist(rng);
    std::uniform_real_distribution<float> pos_dist(-cfg.spawn_radius, cfg.spawn_radius);
    std::uniform_real_distribution<float> height_dist(0.5f, cfg.spawn_radius);

    for (int i = 0; i < nv; ++i) {
        Vertex v;
        v.id   = static_cast<uint32_t>(i);
        v.pos  = {pos_dist(rng), height_dist(rng), pos_dist(rng)};  // y-up
        v.mass = 1.0f;
        g.vertices.push_back(v);
    }

    // --- Bars ---
    // Connect each vertex to at least one other, then add random extras.
    // This ensures the structure is connected.
    // Strategy: build a random spanning tree, then add random edges.
    std::vector<uint32_t> order(nv);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    std::unordered_set<uint64_t> edges;
    auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | b;
    };

    uint32_t bar_id = 0;
    auto add_bar = [&](uint32_t a, uint32_t b) {
        uint64_t key = edge_key(a, b);
        if (edges.count(key)) return;
        edges.insert(key);

        Bar bar;
        bar.id = bar_id++;
        bar.v0 = a;
        bar.v1 = b;
        bar.rest_length = distance(g.vertices[a].pos, g.vertices[b].pos);
        // Clamp rest length to sane range
        bar.rest_length = std::clamp(bar.rest_length, cfg.min_bar_length, cfg.max_bar_length);
        bar.stiffness = cfg.bar_stiffness;
        g.bars.push_back(bar);
    };

    // Spanning tree
    for (int i = 1; i < nv; ++i) {
        add_bar(order[i - 1], order[i]);
    }

    // Extra random bars to make it rigid (triangulate)
    std::uniform_int_distribution<int> v_dist(0, nv - 1);
    int extra_bars = nv;  // roughly double the spanning tree
    for (int i = 0; i < extra_bars; ++i) {
        uint32_t a = v_dist(rng);
        uint32_t b = v_dist(rng);
        if (a != b) add_bar(a, b);
    }

    // --- Neurons ---
    std::uniform_int_distribution<int> n_neurons_dist(cfg.min_neurons, cfg.max_neurons);
    int nn = n_neurons_dist(rng);
    std::uniform_real_distribution<float> bias_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> tau_dist(0.1f, 2.0f);

    for (int i = 0; i < nn; ++i) {
        Neuron n;
        n.id    = static_cast<uint32_t>(i);
        n.bias  = bias_dist(rng);
        n.tau   = tau_dist(rng);
        n.state = 0.0f;
        // First few are sensors, last few are motors, rest hidden
        if (i == 0) {
            n.role = Neuron::Role::Sensor;
        } else if (i == nn - 1) {
            n.role = Neuron::Role::Motor;
        } else {
            // Random assignment with bias toward hidden
            std::uniform_real_distribution<float> role_dist(0.0f, 1.0f);
            float r = role_dist(rng);
            if (r < 0.2f) n.role = Neuron::Role::Sensor;
            else if (r < 0.4f) n.role = Neuron::Role::Motor;
            else n.role = Neuron::Role::Hidden;
        }
        g.neurons.push_back(n);
    }

    // --- Synapses ---
    std::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> weight_dist(-2.0f, 2.0f);
    uint32_t syn_id = 0;
    for (int i = 0; i < nn; ++i) {
        for (int j = 0; j < nn; ++j) {
            if (prob_dist(rng) < cfg.synapse_density) {
                Synapse s;
                s.from   = static_cast<uint32_t>(i);
                s.to     = static_cast<uint32_t>(j);
                s.weight = weight_dist(rng);
                g.synapses.push_back(s);
            }
        }
    }

    // --- Actuators: assign motor neurons to some bars ---
    // Collect motor neuron indices
    std::vector<uint32_t> motor_indices;
    for (uint32_t i = 0; i < g.neurons.size(); ++i) {
        if (g.neurons[i].role == Neuron::Role::Motor) {
            motor_indices.push_back(i);
        }
    }

    if (!motor_indices.empty()) {
        std::uniform_real_distribution<float> act_dist(0.0f, 1.0f);
        std::uniform_int_distribution<size_t> motor_pick(0, motor_indices.size() - 1);
        for (auto& bar : g.bars) {
            if (act_dist(rng) < cfg.actuator_fraction) {
                bar.is_actuator = true;
                bar.neuron_idx = motor_indices[motor_pick(rng)];
                bar.amplitude = std::uniform_real_distribution<float>(0.1f, 0.5f)(rng);
            }
        }
    }

    return g;
}

Genome make_tetrahedron_genome(uint64_t id) {
    Genome g;
    g.id = id;

    // Regular tetrahedron centered roughly at origin, resting above y=0
    //   v0 = ( 1,  0, -1/√2)
    //   v1 = (-1,  0, -1/√2)
    //   v2 = ( 0,  0,  √2 - 1/√2)  ≈ (0, 0, 1.06)
    //   v3 = ( 0,  √(8/3),  0)      ≈ (0, 1.63, 0)  (apex)
    const float s = 1.0f; // edge length scale
    const float h = s * std::sqrt(8.0f / 3.0f);
    const float t = s / std::sqrt(2.0f);

    g.vertices = {
        {0, { s, 0.0f, -t}, 1.0f},
        {1, {-s, 0.0f, -t}, 1.0f},
        {2, {0.0f, 0.0f, 2.0f * t - t}, 1.0f},  // simplified
        {3, {0.0f,    h, 0.0f}, 1.0f},            // apex
    };

    // 6 edges of a tetrahedron
    auto make_bar = [&](uint32_t bid, uint32_t a, uint32_t b) -> Bar {
        Bar bar;
        bar.id = bid;
        bar.v0 = a;
        bar.v1 = b;
        bar.rest_length = distance(g.vertices[a].pos, g.vertices[b].pos);
        bar.stiffness = 0.9f;
        return bar;
    };

    g.bars = {
        make_bar(0, 0, 1),
        make_bar(1, 0, 2),
        make_bar(2, 0, 3),
        make_bar(3, 1, 2),
        make_bar(4, 1, 3),
        make_bar(5, 2, 3),
    };

    // 2 neurons: 1 sensor, 1 motor
    g.neurons = {
        {0, 0.0f, 1.0f, 0.0f, Neuron::Role::Sensor},
        {1, 0.0f, 1.0f, 0.0f, Neuron::Role::Motor},
    };

    // 1 synapse: sensor -> motor
    g.synapses = {
        {0, 1, 1.0f},
    };

    // Make one bar an actuator driven by motor neuron 1
    g.bars[0].is_actuator = true;
    g.bars[0].neuron_idx = 1;
    g.bars[0].amplitude = 0.3f;

    return g;
}

// =========================================================================
// Serialization
// =========================================================================
//
// Wire format (little-endian, tightly packed):
//   [4 bytes] magic = "TFGN"
//   [4 bytes] version = 1
//   [8 bytes] genome id
//   [4 bytes] num_vertices
//   [4 bytes] num_bars
//   [4 bytes] num_neurons
//   [4 bytes] num_synapses
//   [... vertex data ...]   each: id(4) + x,y,z(12) + mass(4) = 20 bytes
//   [... bar data ...]      each: id(4) + v0,v1(8) + rest(4) + stiff(4)
//                                + is_act(1) + pad(3) + neuron_idx(4) + amp(4) = 32 bytes
//   [... neuron data ...]   each: id(4) + bias(4) + tau(4) + role(1) + pad(3) = 16 bytes
//   [... synapse data ...]  each: from(4) + to(4) + weight(4) = 12 bytes

static constexpr uint32_t MAGIC   = 0x4E474654; // "TFGN" little-endian
static constexpr uint32_t VERSION = 1;

template <typename T>
static void push_val(std::vector<uint8_t>& buf, T val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
static bool read_val(const uint8_t*& ptr, size_t& remaining, T& val) {
    if (remaining < sizeof(T)) return false;
    std::memcpy(&val, ptr, sizeof(T));
    ptr += sizeof(T);
    remaining -= sizeof(T);
    return true;
}

std::vector<uint8_t> serialize(const Genome& g) {
    std::vector<uint8_t> buf;
    // Estimate size
    buf.reserve(32 + g.vertices.size() * 20 + g.bars.size() * 32
                + g.neurons.size() * 16 + g.synapses.size() * 12);

    // Header
    push_val(buf, MAGIC);
    push_val(buf, VERSION);
    push_val(buf, g.id);
    push_val(buf, static_cast<uint32_t>(g.vertices.size()));
    push_val(buf, static_cast<uint32_t>(g.bars.size()));
    push_val(buf, static_cast<uint32_t>(g.neurons.size()));
    push_val(buf, static_cast<uint32_t>(g.synapses.size()));

    // Vertices
    for (const auto& v : g.vertices) {
        push_val(buf, v.id);
        push_val(buf, v.pos.x);
        push_val(buf, v.pos.y);
        push_val(buf, v.pos.z);
        push_val(buf, v.mass);
    }

    // Bars
    for (const auto& b : g.bars) {
        push_val(buf, b.id);
        push_val(buf, b.v0);
        push_val(buf, b.v1);
        push_val(buf, b.rest_length);
        push_val(buf, b.stiffness);
        uint8_t is_act = b.is_actuator ? 1 : 0;
        push_val(buf, is_act);
        push_val(buf, uint8_t(0)); // pad
        push_val(buf, uint8_t(0));
        push_val(buf, uint8_t(0));
        push_val(buf, b.neuron_idx);
        push_val(buf, b.amplitude);
    }

    // Neurons (state is runtime, not serialized)
    for (const auto& n : g.neurons) {
        push_val(buf, n.id);
        push_val(buf, n.bias);
        push_val(buf, n.tau);
        push_val(buf, static_cast<uint8_t>(n.role));
        push_val(buf, uint8_t(0)); // pad
        push_val(buf, uint8_t(0));
        push_val(buf, uint8_t(0));
    }

    // Synapses
    for (const auto& s : g.synapses) {
        push_val(buf, s.from);
        push_val(buf, s.to);
        push_val(buf, s.weight);
    }

    return buf;
}

bool deserialize(const uint8_t* data, size_t len, Genome& out) {
    const uint8_t* ptr = data;
    size_t remaining = len;

    uint32_t magic, version;
    if (!read_val(ptr, remaining, magic) || magic != MAGIC) return false;
    if (!read_val(ptr, remaining, version) || version != VERSION) return false;

    if (!read_val(ptr, remaining, out.id)) return false;

    uint32_t nv, nb, nn, ns;
    if (!read_val(ptr, remaining, nv)) return false;
    if (!read_val(ptr, remaining, nb)) return false;
    if (!read_val(ptr, remaining, nn)) return false;
    if (!read_val(ptr, remaining, ns)) return false;

    // Vertices
    out.vertices.resize(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        auto& v = out.vertices[i];
        if (!read_val(ptr, remaining, v.id)) return false;
        if (!read_val(ptr, remaining, v.pos.x)) return false;
        if (!read_val(ptr, remaining, v.pos.y)) return false;
        if (!read_val(ptr, remaining, v.pos.z)) return false;
        if (!read_val(ptr, remaining, v.mass)) return false;
    }

    // Bars
    out.bars.resize(nb);
    for (uint32_t i = 0; i < nb; ++i) {
        auto& b = out.bars[i];
        if (!read_val(ptr, remaining, b.id)) return false;
        if (!read_val(ptr, remaining, b.v0)) return false;
        if (!read_val(ptr, remaining, b.v1)) return false;
        if (!read_val(ptr, remaining, b.rest_length)) return false;
        if (!read_val(ptr, remaining, b.stiffness)) return false;
        uint8_t is_act, pad1, pad2, pad3;
        if (!read_val(ptr, remaining, is_act)) return false;
        if (!read_val(ptr, remaining, pad1)) return false;
        if (!read_val(ptr, remaining, pad2)) return false;
        if (!read_val(ptr, remaining, pad3)) return false;
        b.is_actuator = (is_act != 0);
        if (!read_val(ptr, remaining, b.neuron_idx)) return false;
        if (!read_val(ptr, remaining, b.amplitude)) return false;
    }

    // Neurons
    out.neurons.resize(nn);
    for (uint32_t i = 0; i < nn; ++i) {
        auto& n = out.neurons[i];
        if (!read_val(ptr, remaining, n.id)) return false;
        if (!read_val(ptr, remaining, n.bias)) return false;
        if (!read_val(ptr, remaining, n.tau)) return false;
        uint8_t role, p1, p2, p3;
        if (!read_val(ptr, remaining, role)) return false;
        if (!read_val(ptr, remaining, p1)) return false;
        if (!read_val(ptr, remaining, p2)) return false;
        if (!read_val(ptr, remaining, p3)) return false;
        n.role = static_cast<Neuron::Role>(role);
        n.state = 0.0f;  // reset runtime state
    }

    // Synapses
    out.synapses.resize(ns);
    for (uint32_t i = 0; i < ns; ++i) {
        auto& s = out.synapses[i];
        if (!read_val(ptr, remaining, s.from)) return false;
        if (!read_val(ptr, remaining, s.to)) return false;
        if (!read_val(ptr, remaining, s.weight)) return false;
    }

    out.fitness = 0.0f;
    return true;
}

bool deserialize(const std::vector<uint8_t>& buf, Genome& out) {
    return deserialize(buf.data(), buf.size(), out);
}

} // namespace tastyfish
