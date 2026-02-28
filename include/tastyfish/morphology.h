#pragma once
/// @file morphology.h  –  POD structs for 3D robotic morphology (Golem-style).
///
/// All structs are Plain Old Data: no virtual methods, no heap allocations,
/// no logic.  They are designed to be stored in contiguous vectors and
/// processed by external systems (physics, neural control, evolution).

#include <cstdint>
#include <cmath>

namespace tastyfish {

// ---------------------------------------------------------------------------
// Spatial helpers
// ---------------------------------------------------------------------------

/// A point / vector in 3D space.
struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    float length() const { return std::sqrt(dot(*this)); }
    float length_sq() const { return dot(*this); }
    Vec3 normalized() const {
        float l = length();
        return (l > 1e-8f) ? Vec3{x / l, y / l, z / l} : Vec3{0, 0, 0};
    }
};

inline float distance(const Vec3& a, const Vec3& b) {
    return (a - b).length();
}

// ---------------------------------------------------------------------------
// Morphology components
// ---------------------------------------------------------------------------

/// A vertex (node) in the truss structure.  Vertices are the fundamental
/// particles of the Position Based Dynamics simulation and the attachment
/// points for bars.
struct Vertex {
    uint32_t id   = 0;
    Vec3     pos  = {};        ///< Current 3D position
    float    mass = 1.0f;      ///< Mass (kg).  0 → pinned / infinite mass.
};

/// A bar connecting two vertices.  Bars are the structural elements of the
/// robot and double as PBD distance constraints.
///
/// If `is_actuator` is true, the bar's rest length is dynamically modulated
/// by the output of the neuron at index `neuron_idx`.
struct Bar {
    uint32_t id         = 0;
    uint32_t v0         = 0;   ///< Index into Genome::vertices
    uint32_t v1         = 0;   ///< Index into Genome::vertices
    float    rest_length = 1.0f;
    float    stiffness   = 1.0f;  ///< PBD stiffness in [0, 1]
    bool     is_actuator = false;
    uint32_t neuron_idx  = 0;     ///< Only meaningful when is_actuator == true
    float    amplitude   = 0.3f;  ///< Actuator amplitude multiplier
};

/// A neuron in the continuous-time recurrent neural network (CTRNN).
///
/// CTRNN dynamics (Euler step):
///   τ · dy/dt = -y + Σ_j(w_ij · σ(y_j + b_j)) + I
///
/// `state` is y, `tau` is τ, `bias` is b.
/// Synaptic weights live in the Synapse struct.
/// Sensory inputs are injected externally into designated input neurons.
struct Neuron {
    uint32_t id    = 0;
    float    bias  = 0.0f;
    float    tau   = 1.0f;   ///< Time constant (> 0).  Larger = slower dynamics.
    float    state = 0.0f;   ///< Activation state y (runtime, not genome).

    /// Role tag: determines how external systems interact with this neuron.
    enum class Role : uint8_t {
        Hidden = 0,   ///< Internal processing
        Sensor = 1,   ///< Receives sensory input from physics
        Motor  = 2,   ///< Output drives an actuator bar
    };
    Role role = Role::Hidden;
};

/// A directed synaptic connection between two neurons.
struct Synapse {
    uint32_t from = 0;   ///< Index into Genome::neurons
    uint32_t to   = 0;   ///< Index into Genome::neurons
    float    weight = 0.0f;
};

} // namespace tastyfish
