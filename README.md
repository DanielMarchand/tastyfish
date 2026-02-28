# tastyfish

**tastyfish** is a C++ evolutionary robotics project that automatically designs
virtual creatures from scratch — no human engineering required.

Inspired by the landmark
[Golem Project](https://doi.org/10.1038/35023115) (Lipson & Pollack, *Nature*
2000), tastyfish co-evolves both the **body** (3-D bar-and-node truss
structures) and the **brain** (continuous-time recurrent neural networks) of
virtual organisms. A population of creatures is dropped into a physics
simulation, and natural selection rewards those that travel the farthest. Over
many generations the algorithm discovers novel morphologies and gaits entirely
on its own.

## How it works

1. **Genomes** encode a variable-length blueprint: vertices, structural bars,
   neurons, synapses, and actuators.
2. Each genome is decoded into a physics-ready runtime state and simulated with
   a **Position Based Dynamics (PBD)** solver — gravity, ground contact, and
   friction included.
3. Neurons form a **CTRNN** (Continuous-Time Recurrent Neural Network) that
   reads proprioceptive sensors and drives actuator bars, producing locomotion.
4. Creatures are ranked by how far they walk; the best are selected, mutated,
   and bred into the next generation.
5. Optional **MPI island-model** evolution distributes the population across
   multiple processes for faster exploration.
6. A built-in **Polyscope** 3-D viewer lets you watch creatures move in
   real time.

## Requirements

| Requirement | Notes |
|-------------|-------|
| **Linux** (Ubuntu 22.04+ recommended) | Other distros should work with equivalent packages |
| **GCC 11+** (or any C++17 compiler) | |
| **CMake 3.18+** | |
| **Git** | For cloning vcpkg |

### System packages (Ubuntu / Debian)

```bash
sudo apt-get install -y \
  build-essential cmake pkg-config curl zip unzip tar \
  libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libxext-dev libgl-dev
```

**Optional:**

- **OpenMPI** or **MPICH** — for distributed multi-process evolution
  (`sudo apt-get install libopenmpi-dev`)
- **CUDA toolkit** — for future GPU acceleration (not yet active)

## Setup & build

```bash
# Clone the repo
git clone https://github.com/DanielMarchand/tastyfish.git
cd tastyfish

# Set up vcpkg (one-time — handles all C++ library dependencies)
git clone https://github.com/microsoft/vcpkg.git
./vcpkg/bootstrap-vcpkg.sh

# Configure & build (first run fetches deps — takes ~2 min)
cmake -B build -S . \
  -DCMAKE_TOOLCHAIN_FILE=vcpkg/scripts/buildsystems/vcpkg.cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Run the test suite
cd build && ctest --output-on-failure
```

### Build options

| Option | Default | What it does |
|--------|---------|--------------|
| `TF_USE_MPI` | ON | Multi-process island-model evolution |
| `TF_USE_POLYSCOPE` | ON | 3-D viewer with Dear ImGui debug panels |
| `TF_USE_CUDA` | OFF | GPU acceleration (planned) |
| `TF_BUILD_TESTS` | ON | Builds the test suite |

Pass options at configure time, e.g.
`cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=... -DTF_USE_MPI=OFF`

## Acknowledgements

This project draws heavily on the ideas from:

- **Lipson, H. & Pollack, J. B.** "Automatic design and manufacture of robotic
  lifeforms." *Nature* 406, 974–978 (2000).
- The broader evolutionary robotics community, including work on NEAT, CTRNN
  dynamics, and Position Based Dynamics.
