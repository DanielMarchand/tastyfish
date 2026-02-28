# AGENT_PLAN.md — Golem 2026 Implementation Roadmap

---

## TODO List

| # | Phase | Task | Status | Blocked By |
|---|-------|------|--------|------------|
| 1 | **1b** | **Eigen Migration** — replace `Vec3` with `Eigen::Vector3f`, vectorize PBD loops with `Eigen::Map` | ✅ Done | — |
| 2 | **2a** | **DART Setup** — install DART via vcpkg, link in CMake, add dependency smoke test | 🟡 Next | — |
| 3 | **2b** | **DART Physics Integration** — replace PBD with DART rigid-body dynamics, Genome→Skeleton mapping | 🔴 Not started | Phase 2a |
| 4 | **3** | **Genome Operators** — deterministic structural & neural editing primitives (add/remove bar, neuron, synapse) | 🔴 Not started | Phase 2a |
| 5 | **4** | **Polyscope Visualization** — live 3D renderer + ImGui debug panels | 🔴 Not started | Phase 2b |
| 6 | **5** | **CTRNN via DART** — wire CTRNN to DART sensor/actuator API, Eigen sparse path for large nets | 🔴 Not started | Phase 2b |
| 7 | **6** | **Mutation Pipeline** — parameter perturbation, stochastic operator application, rate scheduling, bloat control | 🔴 Not started | Phases 3, 4 |
| 8 | **7** | **Evolution Loop** — tournament selection, elitism, fitness evaluation via DART | 🔴 Not started | Phases 5, 6 |
| 9 | **7** | **Speciation** — genome/phenotype distance metric + fitness sharing | 🔴 Not started | Research (speciation mechanism) |
| 10 | **8** | **Island Model MPI** — topology, async migration, per-island evolution | 🔴 Not started | Phase 7 |
| 11 | **9** | **Stretch Goals** — differentiable physics, Baldwin effect, crossover, GPU acceleration, STL export | 🔴 Deferred | Phases 7–8 |

### Execution Order

```
[✅ Phase 1b] → Phase 2a → Phase 2b → Phase 4 (Polyscope)
   (Eigen)    (DART Inst) (DART Sim)      ↓
                  ↓                   Phase 6 (Mutation Pipeline)
               Phase 3                    ↓           Phase 5 (CTRNN)
          (Genome Operators) ────────────→↓←──────────────↓
                                      Phase 7 (Evo Loop)
                                          ↓
                                      Phase 8 (MPI Islands)
                                          ↓
                                      Phase 9 (Stretch)
```

- **Phase 2a is the immediate next step.** Install DART via vcpkg, wire into CMake, confirm with a smoke test.
- After Phase 2a, **Phase 2b (DART Sim) and Phase 3 (Genome Operators) can proceed in parallel** — both only need DART linked.
- **Phase 3 (Genome Operators)** = deterministic editing primitives (add/remove bar, neuron, synapse). Needed before you can mutate or visualize meaningfully.
- **Phase 4 (Polyscope)** starts right after Phase 2b — visualize DART creatures early for fast feedback.
- **Phase 5 (CTRNN)** requires Phase 2b. Can proceed in parallel with Phases 4 and 6.
- **Phase 6 (Mutation Pipeline)** = stochastic application of operators, parameter noise, rate scheduling. Comes after Phase 4 so mutations can be visually debugged.
- **Phase 7 (Evolution Loop)** requires both Phase 5 (CTRNN) and Phase 6 (mutations).
- Phase 8 (MPI) depends on Phase 7.
- The existing PBD code remains as a reference and test harness. DART becomes the production physics backend.

---

## Phase 2a: DART Setup — Install, Link, Smoke Test

**Goal:** Get DART installed via vcpkg, linked into the tastyfish CMake build, and confirmed working with a dependency smoke test — mirroring the Phase 1b Eigen pattern.

**Status:** 🟡 NEXT

### 2a.1 vcpkg Installation
- Add `"dartsim"` to `vcpkg.json` dependencies.
- DART's vcpkg port pulls in its transitive deps: Eigen (already have), FCL, libccd, ASSIMP (optional), etc.
- Run `cmake --build build` to trigger vcpkg install.

### 2a.2 CMake Integration
- Add `find_package(DART REQUIRED)` to root `CMakeLists.txt`.
- Link `dart` (or `dart::dart`) target to the `tastyfish` library: `target_link_libraries(tastyfish PUBLIC dart)`.
- Add `TF_HAS_DART` compile definition (gated by option `TF_USE_DART`, default ON).

### 2a.3 Dependency Smoke Test
- Add a DART smoke test to `tests/test_dependencies.cpp` (same pattern as Eigen, Polyscope, etc.):
  ```cpp
  TEST(DependencySmokeTest, DartWorld) {
      auto world = dart::simulation::World::create();
      ASSERT_NE(world, nullptr);
      EXPECT_EQ(world->getNumSkeletons(), 0u);
      world->setGravity(Eigen::Vector3d(0.0, -9.81, 0.0));
      EXPECT_DOUBLE_EQ(world->getGravity().y(), -9.81);
  }
  ```
- Confirms: headers found, library links, DART objects constructible, Eigen interop works.

### 2a.4 Definition of Done
1. `vcpkg install` succeeds with DART.
2. `cmake --build build` compiles cleanly.
3. `ctest` passes — all existing 78 tests + new DART smoke test.
4. No changes to any existing source files (only `vcpkg.json`, `CMakeLists.txt`, `test_dependencies.cpp`).

---

## Phase 3: Genome Operators

**Goal:** Deterministic primitives for editing genome structure and neural topology. These are the building blocks that the mutation pipeline (Phase 6) and crossover will call. Having them early lets us construct and modify creatures for visualization.

### 3.1 Morphological operators
- **Add dangling bar:** pick a vertex, create new vertex nearby, connect with bar.
- **Remove bar:** remove a bar (and orphaned vertices).
- **Split vertex:** replace V with V₁, V₂ connected by new bar; redistribute connected bars.
- **Bisect bar:** insert new vertex at midpoint, creating two bars.

### 3.2 Neural operators
- **Add neuron:** new neuron with specified bias/tau.
- **Remove neuron:** delete neuron and all connected synapses.
- **Add synapse:** connect two neurons with a given weight.
- **Remove synapse:** delete a synapse.
- **Attach actuator:** wire neuron output to bar.
- **Detach actuator:** convert actuator bar back to passive.

### 3.3 Tests
- Each operator preserves genome invariants (connectivity, index bounds, no orphans).
- Round-trip: apply operator then undo (where reversible) returns equivalent genome.

**New files:**
- `include/tastyfish/genome_ops.h`
- `src/tastyfish/genome_ops.cpp`
- `tests/test_genome_ops.cpp`

---

## Phase 2b: DART Physics Integration

**Goal:** Replace the custom PBD solver with DART (Dynamic Animation and Robotics Toolkit) as the primary physics engine. DART provides rigid-body dynamics with Featherstone’s algorithm, robust collision detection, and joint constraints — all built natively on Eigen for zero-copy integration with our existing stack.

**Rationale:** The current PBD solver (original Phase 3, complete) is a soft-body particle solver that approximates bar-and-node dynamics via distance constraints. It has known limitations: iteration-dependent stiffness, no angular/bending constraints, heuristic friction, and no proper joint model. DART solves all of these with a production-grade rigid-body engine while maintaining Eigen as the mathematical currency — eliminating data conversion overhead.

### 2b.1 Dependency Setup
- Add DART to vcpkg or build via FetchContent / system package.
- `find_package(DART REQUIRED)` in CMakeLists.txt; link `dart` target.
- DART depends on: Eigen (already have), FCL (collision), ASSIMP (mesh import, optional), libccd.

### 2b.2 Genome → DART Skeleton Mapping

The core challenge: Golem genomes describe an arbitrary **graph** topology (vertices + bars), but DART models articulated trees (with optional closed-loop constraints).

**Strategy:**
1. **Spanning tree extraction:** Reuse the existing connectivity guarantee from `make_random_genome()`. Pick a root vertex, BFS/DFS to produce a spanning tree of bars.
2. **Tree bars → DART Joints:** Each spanning-tree bar becomes a DART `FreeJoint` or `BallJoint` connecting two `BodyNode`s (one per vertex). The bar’s rest length sets the joint offset transform.
3. **Non-tree bars → Closed-loop constraints:** Remaining bars (graph cycles) become DART `BallJointConstraint` or custom `DistanceConstraint` loop-closure constraints.
4. **Vertex mass → BodyNode inertia:** Each vertex’s mass is assigned to its `BodyNode`. Mass = 0 → weld to world (pinned).
5. **Ground plane:** DART World with a static ground `Skeleton`.

### 2b.3 Actuator Model
- Actuator bars → DART `JointForce` or `ServoJoint` commands.
- CTRNN motor output → target joint position/force via the same signal mapping: `signal = 2 * sigmoid(state + bias) - 1`, `target = rest_length * (1 + amplitude * signal)`.
- DART handles the actual constraint enforcement; no manual PBD-style projection.

### 2b.4 Sensor Model
- Query DART directly for proprioceptive data:
  - Per-joint generalized positions and velocities (`Skeleton::getPositions()` → `Eigen::VectorXd`).
  - Per-body contact forces (`BodyNode::getConstraintForce()`).
  - Center-of-mass position/velocity (`Skeleton::getCOM()`, `getCOMLinearVelocity()`).
- This is far richer than the PBD sensor model (only bar strain + CoM height) and comes free from DART.

### 2b.5 Simulation Interface
- New files: `include/tastyfish/dart_sim.h`, `src/tastyfish/dart_sim.cpp`
- Key types:
  ```cpp
  struct DartOrganism {
      dart::dynamics::SkeletonPtr skeleton;
      uint64_t genome_id;
      Vec3 initial_com;
  };

  struct DartWorld {
      dart::simulation::WorldPtr world;
      std::vector<DartOrganism> organisms;
      float dt = 1.0f / 60.0f;
  };
  ```
- Key functions:
  - `DartOrganism decode_genome_to_dart(const Genome& g, dart::simulation::WorldPtr world)` — the critical mapping function.
  - `void dart_step(DartWorld& w)` — one simulation step (gather sensors → step CTRNN → apply actuators → `world->step()`).
  - `float dart_organism_displacement(const DartOrganism& o)` — XZ CoM displacement fitness.

### 2b.6 Eigen Zero-Copy Pipeline
DART’s API returns Eigen types natively:
- `skeleton->getPositions()` → `Eigen::VectorXd`
- `skeleton->getMassMatrix()` → `Eigen::MatrixXd`
- `bodyNode->getCOM()` → `Eigen::Vector3d`

No data conversion needed. The CTRNN operates on Eigen vectors/maps, DART operates on Eigen vectors, and Polyscope accepts Eigen matrices. This is the zero-overhead pipeline described in the dependency research.

### 2b.7 PBD Code Disposition
- **Keep** `pbd.h`, `pbd.cpp`, `sim_state.h`, `sim_state.cpp` and all PBD tests as-is.
- PBD remains a lightweight reference physics backend useful for unit testing mutation operators, verifying genome decode, and fast prototyping without DART overhead.
- The evolution loop (Phase 7) will use DART as the primary evaluator, with a config flag to select PBD for debugging.

### 2b.8 Tests
- `test_dart_sim.cpp`:
  - Tetrahedron genome decodes to valid DART skeleton (4 bodies, 6 joints/constraints).
  - Multi-organism world: two organisms don’t interfere.
  - Gravity freefall matches analytical solution.
  - Ground collision prevents penetration.
  - Actuator modulation changes bar length.
  - CoM displacement fitness matches manual calculation.
  - DART Eigen types are directly usable without conversion.

**New files:**
- `include/tastyfish/dart_sim.h`
- `src/tastyfish/dart_sim.cpp`
- `tests/test_dart_sim.cpp`

---

## Phase 4: Visualization (Polyscope + ImGui)

**Goal:** Real-time 3D rendering with debug overlays. Getting visual feedback early (right after DART integration) accelerates debugging of morphology, physics, and neural control.

### 4.1 Polyscope renderer
- Organisms as curve networks (bar-and-node truss). Ground plane as surface mesh.
- Color-code bars by stress (tension=blue, compression=red).
- Live `updateNodePositions()` each DART frame.

### 4.2 Data pipeline
- Query DART `BodyNode::getCOM()` → Eigen::Vector3d → Polyscope (zero-copy Eigen→Polyscope).
- Alternatively: batch all node positions into `Eigen::Map<Eigen::MatrixX3f>` for Polyscope.

### 4.3 ImGui panels
- Fitness dashboard (ImPlot line chart).
- Entity inspector (vertex positions, bar stresses, neuron activations).
- Playback controls (pause, step, speed).

### 4.4 Offline export (SimpleVTK)
- VTK XML for ParaView/Blender.

**New files:**
- `include/tastyfish/renderer.h`, `src/tastyfish/renderer.cpp`
- `include/tastyfish/gui.h`, `src/tastyfish/gui.cpp`

---

## Phase 5: CTRNN Neural Controller via DART + Eigen

**Goal:** Extend existing CTRNN with DART’s richer sensor/actuator interface and Eigen sparse matrix path for larger evolved networks.

### 5.1 Implementation
- Existing scalar CTRNN loops remain for small nets (<50 neurons).
- Add `Eigen::SparseMatrix<float>` for synaptic weight matrix when topology exceeds heuristic threshold.
- CTRNN input comes from DART sensor queries (joint positions, velocities, contact forces) instead of PBD bar strain.
- CTRNN output drives DART joint actuators instead of PBD rest-length modulation.
- `Eigen::Map<>` wraps neuron SoA memory — zero-copy.

### 5.2 Sensory inputs (leveraging DART)
- DART provides per-joint generalized coordinates, velocities, and contact forces out of the box.
- Map sensor neurons to specific DART queries (richer than the PBD 2-channel model).
- See RQ-12 for design decisions.

### 5.3 Tests
- Eigen sparse SpMV produces same results as scalar loop.
- CTRNN drives DART actuators and produces locomotion in tetrahedron genome.

**Files:** Extend `dart_sim.h` / `dart_sim.cpp` + `pbd.h` / `pbd.cpp` (keep PBD CTRNN path) + new tests.

---

## Phase 6: Mutation Pipeline

**Goal:** Stochastic application of genome operators (Phase 3) with parameter perturbation, rate scheduling, and bloat control. Comes after Polyscope so mutations can be visually inspected.

### 6.1 Parameter mutations
- Gaussian noise on vertex positions, bar rest lengths, bar stiffness.
- Gaussian noise on synapse weights, neuron biases, neuron time constants (tau).

### 6.2 Stochastic operator application
- Per-generation: sample which structural/neural operators to apply from Phase 3.
- Configurable per-operator probabilities (e.g., P(add_bar)=0.1, P(remove_bar)=0.05).
- Compound mutations: multiple operators per offspring.

### 6.3 Bloat control & rate scheduling
- Genome size bounds: reject or penalize genomes exceeding max vertices/bars/neurons.
- Adaptive mutation rates (optional): increase exploration when fitness plateaus.
- See RQ-5 for design decisions.

### 6.4 Crossover (deferred)
- Graph-based crossover is hard for variable-topology. Original Golem relied on mutation. Stretch goal.

### 6.5 Tests
- Statistical: genome size stays within bounds after N mutations.
- Mutation rate config produces expected operator frequency distribution.
- Round-trip: mutate → validate invariants (uses Phase 3 operator tests as building blocks).

**New files:**
- `include/tastyfish/mutation.h`
- `src/tastyfish/mutation.cpp`
- `tests/test_mutation.cpp`

---

## Phase 7: Evolution Loop

**Goal:** Full-featured evolutionary engine.

### 7.1 Selection
- Tournament selection (configurable k, default 3).
- Rank selection (alternative).
- Elitism (top N copied unchanged).
- Pluggable via `std::function` or enum.

### 7.2 Loop
```
for each generation:
    1. Decode genomes → DART Skeletons (DartWorld)
    2. Simulate N steps (DART physics + CTRNN)
    3. Evaluate fitness (CoM displacement via DART)
    4. Select parents (tournament)
    5. Apply mutations
    6. (Optional) crossover
    7. Enforce elitism
    8. Log statistics
```

### 7.3 Speciation (decision pending)
- Options: NEAT innovation IDs, phenotypic distance, graph edit distance, behavioral distance, or none.
- **Fallback:** start with plain tournament selection, add speciation if premature convergence observed.
- See research questions below.

### 7.4 Tests
- Tournament selection distribution.
- Fitness monotonically non-decreasing with elitism.

**New files:**
- `include/tastyfish/evolution.h`, `src/tastyfish/evolution.cpp`
- `include/tastyfish/selection.h`, `src/tastyfish/selection.cpp`
- `tests/test_selection.cpp`, `tests/test_evolution.cpp`

---

## Phase 8: Island Model MPI

**Goal:** Distributed island-model evolution.

### 8.1 Topology
- Each MPI rank = one island. Configurable: ring, fully-connected, random graph.

### 8.2 Migration
- Every M generations, send top-K genomes to neighbors (`MPI_Isend`/`MPI_Irecv`).
- Receiving island replaces worst-K with immigrants.

### 8.3 Serialization
- Serialize `Genome` to byte buffer for MPI transport (cereal or custom binary).

### 8.4 Statistics
- Periodic `MPI_Allreduce` for best/mean fitness. Rank 0 logs.

### 8.5 Tests
- 2-rank migration round-trip.
- Ring topology neighbor verification.

**New files:**
- `include/tastyfish/island.h`, `src/tastyfish/island.cpp`
- Update `tests/test_mpi.cpp`

---

## Phase 9: Stretch Goals

| Feature | Priority |
|---------|----------|
| C++26 `std::execution` parallel policies | Low |
| CUDA GPU acceleration for DART or custom solver | Low |
| Differentiable physics (Enzyme / custom adjoint) | Low |
| Baldwin Effect / lifetime learning | Medium |
| Crossover for variable-topology genomes | Medium |
| Fabrication pipeline (STL export) | Low |

---

## Open Research Questions

| # | Topic | Blocking Phase |
|---|-------|---------------|
| RQ-1 | Golem initial genome seeding strategy | 3 |
| RQ-2 | Neuron role assignment — fixed vs. evolved | 3 |
| RQ-3 | Actuator model — amplitude, frequency, phase | 3 |
| RQ-4 | Bar stiffness / material properties (DART joint stiffness ↔ Young's modulus) | 2b |
| RQ-5 | Genome size bounds and bloat control | 3, 6 |
| RQ-12 | Sensor model design (DART proprioception + exteroception) | 5 |
| RQ-14 | Genome→DART Skeleton mapping: spanning tree vs. full graph, joint types | 2b |
| RQ-15 | DART closed-loop constraint handling for non-tree bars | 2b |
| RQ-16 | DART collision geometry: sphere per vertex? capsule per bar? | 2b |
| RQ-17 | DART simulation timestep and stability for evolved morphologies | 2b |
| R3 | Mutation rate distributions from original Golem | 6 |
| R4 | Genome validity enforcement after structural mutations | 3 |
| R8 | CTRNN numerical stability (Euler step size, parameter ranges) | 5 |
| R11 | Genome distance metric for speciation | 7 |
| R12 | Optimal population size per island | 7, 8 |
| R13 | PaGMO2 migration interval/rate defaults | 8 |
| R20 | Batching strategy: one large DartWorld vs. per-island DartWorld | 8 |
| R22 | Organism removal mid-simulation (swap-and-pop?) | 7 |

---

## Confirmed Dependency Decisions (reference)

| Dependency | Decision | Notes |
|-----------|----------|-------|
| **Eigen** | ✅ Integrated | Project-wide math backbone. `Vec3 = Eigen::Vector3f`, `Eigen::Map` for SoA bulk ops. Also DART’s native math type. |
| **DART** | ✅ Adopt | Rigid-body physics engine. Eigen-native, Featherstone’s algorithm, collision detection, joint constraints. Replaces PBD as primary physics backend. |
| **Polyscope** | ✅ Adopt | 3D viewer + ImGui. Fetched via FetchContent. |
| **Cereal** | ✅ Adopt | Serialization. Replaces custom binary (Phase 7). |
| **spdlog** | ✅ Adopt | Async logging. |
| **SQLite** | ✅ Adopt | Relational lineage tracking. |
| **HDF5** | ✅ Adopt | Bulk kinematics dumps. |
| **vcpkg** | ✅ Done | Manifest mode. All deps installed. |
| **Speciation mechanism** | 🟡 Pending | NEAT IDs vs. phenotypic vs. behavioral vs. none. |
| **ArrayFire** | ❌ Dropped | DART handles physics; no need for GPU array library. |

---

## Definition of Done (per phase)

1. All new headers/sources compile cleanly.
2. All new tests pass (`ctest --output-on-failure`).
3. Existing tests still pass (no regressions).
4. Code documented (Doxygen `///` on public API).
5. Brief demo or benchmark runnable from CLI.

**v1.0** = evolved truss robots with increasing fitness over generations, DART rigid-body physics, MPI island model, 3D visualization.
