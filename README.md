# tastyfish

C++ evolutionary robotics library inspired by the Golem Project
(Lipson & Pollack, Nature 2000). Co-evolves 3D bar-and-node morphology and
CTRNN neural controllers, evaluated via Position Based Dynamics (PBD) physics
simulation. Optional MPI island-model evolution and Polyscope 3-D visualization.

## Dependencies

Most dependencies are managed automatically via **vcpkg** (manifest mode).
Polyscope is fetched at configure time via CMake FetchContent.

### vcpkg-managed (installed automatically on first build)

| Dependency | Version | Purpose |
|------------|---------|---------|
| **Eigen 3** | 5.0 | Linear algebra — vectors, matrices, sparse CTRNN |
| **cereal** | 1.3 | Binary serialization / MPI genome transport |
| **spdlog** | 1.17 | Structured async logging |
| **SQLite 3** | 3.51 | Relational telemetry DB (fitness, lineage) |
| **HDF5** | 2.0 | Bulk kinematics / neural state dumps |
| **Google Test** | 1.17 | Unit tests |

### FetchContent (downloaded at configure time)

| Dependency | Version | Purpose |
|------------|---------|---------|
| **Polyscope** | 2.3.0 | 3-D visualization + Dear ImGui debug panels |

### System

| Dependency | Purpose | Required? |
|------------|---------|-----------||
| **OpenMPI / MPICH** | Distributed island-model evolution | Optional (`-DTF_USE_MPI=ON`) |
| **CUDA toolkit** | GPU acceleration | Optional (`-DTF_USE_CUDA=ON`) |

### System packages needed for build

```bash
sudo apt-get install -y build-essential cmake pkg-config curl zip unzip tar \
    libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libxext-dev libgl-dev
```

## Quick start

```bash
# 1. Clone vcpkg (one-time)
git clone https://github.com/microsoft/vcpkg.git
./vcpkg/bootstrap-vcpkg.sh

# 2. Configure (vcpkg will build all deps on first run — ~2 min)
cmake -B build -S . \
  -DCMAKE_TOOLCHAIN_FILE=vcpkg/scripts/buildsystems/vcpkg.cmake \
  -DCMAKE_BUILD_TYPE=Release

# 3. Build
cmake --build build -j$(nproc)

# 4. Run tests
cd build && ctest --output-on-failure

# Run MPI test with 2 ranks
mpirun -np 2 --oversubscribe ./tests/test_mpi
```

### CMake options

| Option | Default | Effect |
|--------|---------|--------|
| `TF_USE_MPI` | ON | Enables MPI island-model evolution |
| `TF_USE_POLYSCOPE` | ON | Enables Polyscope 3-D viewer |
| `TF_USE_CUDA` | OFF | Enables CUDA GPU support |
| `TF_BUILD_TESTS` | ON | Builds the Google Test suite |

## Project layout

```
include/tastyfish/   # public headers
  morphology.h       # Vec3, Vertex, Bar, Neuron, Synapse PODs
  genome.h           # variable-length genome blueprint
  sim_state.h        # SoA ECS-lite runtime state
  pbd.h              # PBD solver + CTRNN step
  tastyfish.h        # convenience umbrella include
src/tastyfish/       # implementation (1:1 with headers)
tests/               # Google Test suite (5 test executables)
vcpkg.json           # vcpkg manifest (dependency list)
vcpkg/               # vcpkg checkout (not checked in)
agent_notes/         # design docs & research (not compiled)
```

## GPU support (planned)

CUDA support is planned for Phase 7. The `TF_USE_CUDA` flag exists but is
currently unused. Future CUDA kernels will accelerate PBD constraint solving
and batched CTRNN inference via Eigen-backed or raw CUDA implementations.
