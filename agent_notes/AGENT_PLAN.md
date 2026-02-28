# AGENT_PLAN.md — Golem 2026 Implementation Roadmap

---

## TODO List

| # | Phase | Task | Status | Blocked By |
|---|-------|------|--------|------------|
| 1 | **1b** | **Eigen Migration** — replace `Vec3` with `Eigen::Vector3f`, vectorize PBD loops with `Eigen::Map` | ✅ Done | — |
| 2 | **2** | **Structural Mutations** — parameter, morphological, and neural mutation operators | 🟡 Next | — |
| 3 | **4** | **CTRNN via Eigen** — Eigen sparse matrix path for larger evolved networks | 🔴 Not started | Phase 2 |
| 4 | **5** | **Evolution Loop** — tournament selection, elitism, fitness evaluation pipeline | 🔴 Not started | Phase 2 |
| 5 | **5** | **Speciation** — genome/phenotype distance metric + fitness sharing | 🔴 Not started | Research (speciation mechanism) |
| 6 | **6** | **Island Model MPI** — topology, async migration, per-island evolution | 🔴 Not started | Phase 5 |
| 7 | **7** | **CUDA GPU PBD** — port solver to GPU, graph coloring, CTRNN on device | 🔴 Not started | — |
| 8 | **8** | **Polyscope Visualization** — live 3D renderer + ImGui debug panels | 🔴 Not started | — |
| 9 | **9** | **Stretch Goals** — differentiable physics, Baldwin effect, crossover, STL export | 🔴 Deferred | Phases 5–8 |

### Execution Order

```
[✅ Phase 1b] → Phase 2  → Phase 4  → Phase 5
   (Eigen)     (Mutations) (CTRNN)   (Evo Loop)
                                         ↓
                                      Phase 7     Phase 6
                                     (GPU PBD)   (MPI Islands)
                                         ↓
                                      Phase 8
                                    (Visualizer)
                                         ↓
                                      Phase 9
                                    (Stretch)
```

- **Phase 2 is the immediate next step.** Mutation operators for morphology and neural topology.
- Phases 2 → 4 → 5 are **sequential** (critical path).
- Phase 6 (MPI) and Phase 7 (GPU) are **independent** of each other.
- Phase 8 can start as soon as PBD works on CPU.

---

## Phase 2: Structural Mutation Operators

**Goal:** Full suite of genetic operators for morphology and neural topology.

### 2.1 Parameter mutations
- Gaussian noise on vertex positions, bar rest lengths, bar stiffness, synapse weights, neuron biases/taus.

### 2.2 Morphological mutations
- **Add dangling bar:** pick random vertex, create new vertex nearby, connect with bar.
- **Remove bar:** pick random bar, remove it (and orphaned vertices).
- **Split vertex:** replace V with V₁, V₂ connected by new bar; redistribute connected bars.
- **Bisect bar:** insert new vertex at midpoint, creating two bars.

### 2.3 Neural mutations
- **Add neuron:** new neuron with random bias/tau.
- **Remove neuron:** delete neuron and all connected synapses.
- **Add synapse:** connect two random neurons.
- **Remove synapse:** delete random synapse.
- **Attach actuator:** wire neuron output to bar.
- **Detach actuator:** convert actuator bar back to passive.

### 2.4 Crossover (deferred)
- Graph-based crossover is hard for variable-topology. Original Golem relied on mutation. Stretch goal.

### 2.5 Tests
- Each mutation preserves genome invariants.
- Statistical: genome size stays within bounds after N mutations.

**New files:**
- `include/tastyfish/mutation.h`
- `src/tastyfish/mutation.cpp`
- `tests/test_mutation.cpp`

---

## Phase 4: CTRNN Neural Controller via Eigen

**Goal:** Extend existing CTRNN with Eigen sparse matrix path for larger evolved networks.

### 4.1 Implementation
- Existing scalar loops in `pbd_step_neurons()` are the production path for small nets (<50 neurons).
- Add `Eigen::SparseMatrix<float>` for synaptic weight matrix when topology exceeds heuristic threshold.
- `Eigen::Map<>` wraps existing SoA memory — zero-copy.
- Batch: all organisms already coexist in single SimState. For GPU: block-diagonal sparse matrix.

### 4.2 Sensory inputs (needs research, see RQ-12)
- Richer proprioception: per-bar strain, bar velocities, ground contact booleans.
- See research questions below.

### 4.3 Tests
- Eigen sparse SpMV produces same results as scalar loop.

**Files:** Extend `pbd.h` / `pbd.cpp` + new Eigen sparse tests.

---

## Phase 5: Evolution Loop

**Goal:** Full-featured evolutionary engine.

### 5.1 Selection
- Tournament selection (configurable k, default 3).
- Rank selection (alternative).
- Elitism (top N copied unchanged).
- Pluggable via `std::function` or enum.

### 5.2 Loop
```
for each generation:
    1. Decode genomes → SimState
    2. Simulate N steps (PBD + CTRNN)
    3. Evaluate fitness (CoM displacement)
    4. Select parents (tournament)
    5. Apply mutations
    6. (Optional) crossover
    7. Enforce elitism
    8. Log statistics
```

### 5.3 Speciation (decision pending)
- Options: NEAT innovation IDs, phenotypic distance, graph edit distance, behavioral distance, or none.
- **Fallback:** start with plain tournament selection, add speciation if premature convergence observed.
- See research questions below.

### 5.4 Tests
- Tournament selection distribution.
- Fitness monotonically non-decreasing with elitism.

**New files:**
- `include/tastyfish/evolution.h`, `src/tastyfish/evolution.cpp`
- `include/tastyfish/selection.h`, `src/tastyfish/selection.cpp`
- `tests/test_selection.cpp`, `tests/test_evolution.cpp`

---

## Phase 6: Island Model MPI

**Goal:** Distributed island-model evolution.

### 6.1 Topology
- Each MPI rank = one island. Configurable: ring, fully-connected, random graph.

### 6.2 Migration
- Every M generations, send top-K genomes to neighbors (`MPI_Isend`/`MPI_Irecv`).
- Receiving island replaces worst-K with immigrants.

### 6.3 Serialization
- Serialize `Genome` to byte buffer for MPI transport (cereal or custom binary).

### 6.4 Statistics
- Periodic `MPI_Allreduce` for best/mean fitness. Rank 0 logs.

### 6.5 Tests
- 2-rank migration round-trip.
- Ring topology neighbor verification.

**New files:**
- `include/tastyfish/island.h`, `src/tastyfish/island.cpp`
- Update `tests/test_mpi.cpp`

---

## Phase 7: CUDA GPU PBD Engine

**Goal:** Port PBD solver to CUDA for massively parallel evaluation.

### 7.1 GPU data layout
- All PBD arrays in device memory. One CUDA block per organism.

### 7.2 Graph coloring
- Color constraint graph so same-color constraints are independent → no race conditions.

### 7.3 CUDA kernels
- `apply_gravity_kernel`, `predict_positions_kernel` — trivially parallel over vertices.
- `solve_constraints_kernel` — parallel within one color group.
- `update_velocity_kernel`, `ground_collision_kernel` — trivially parallel.

### 7.4 CTRNN on GPU
- cuSPARSE or custom kernel for synaptic weight matrix.

### 7.5 Tests
- GPU PBD matches CPU PBD (within FP tolerance).
- Benchmark: >10x speedup for pop > 100.

**New files:**
- `src/tastyfish/pbd_cuda.cu`, `include/tastyfish/pbd_cuda.h`
- `tests/test_pbd_cuda.cpp`
- Update `CMakeLists.txt` for CUDA language.

---

## Phase 8: Visualization (Polyscope + ImGui)

**Goal:** Real-time 3D rendering with debug overlays.

### 8.1 Polyscope renderer
- Organisms as curve networks. Ground plane as surface mesh.
- Color-code bars by stress (tension=blue, compression=red).
- Live `updateNodePositions()` each PBD frame.

### 8.2 Data pipeline
- Wrap SoA arrays into `Eigen::Map<Eigen::MatrixX3f>` → pass to Polyscope (zero-copy).

### 8.3 ImGui panels
- Fitness dashboard (ImPlot line chart).
- Entity inspector (vertex positions, bar stresses, neuron activations).
- Playback controls (pause, step, speed).

### 8.4 Offline export (SimpleVTK)
- VTK XML for ParaView/Blender.

**New files:**
- `include/tastyfish/renderer.h`, `src/tastyfish/renderer.cpp`
- `include/tastyfish/gui.h`, `src/tastyfish/gui.cpp`

---

## Phase 9: Stretch Goals

| Feature | Priority |
|---------|----------|
| C++26 `std::execution` parallel policies | Low |
| Differentiable physics (Enzyme / custom adjoint) | Low |
| Baldwin Effect / lifetime learning | Medium |
| Crossover for variable-topology genomes | Medium |
| Fabrication pipeline (STL export) | Low |

---

## Open Research Questions

| # | Topic | Blocking Phase |
|---|-------|---------------|
| RQ-1 | Golem initial genome seeding strategy | 2 |
| RQ-2 | Neuron role assignment — fixed vs. evolved | 2 |
| RQ-3 | Actuator model — amplitude, frequency, phase | 2 |
| RQ-4 | Bar stiffness / material properties (PBD compliance ↔ Young's modulus) | 2 |
| RQ-5 | Genome size bounds and bloat control | 2, 5 |
| RQ-6 | Optimal PBD solver iteration count for truss robots | 7 |
| RQ-7 | Ground contact model refinement | 7 |
| RQ-8 | Velocity damping strategy (rigid-body-aware vs. uniform) | 7 |
| RQ-9 | Angular / bending constraints for 3D trusses | 7 |
| RQ-10 | Constraint graph coloring for parallel PBD | 7 |
| RQ-11 | PBD time step / sub-stepping strategy | 7 |
| RQ-12 | Sensor model design (proprioception + exteroception) | 4 |
| R3 | Mutation rate distributions from original Golem | 2 |
| R4 | Genome validity enforcement after structural mutations | 2 |
| R8 | CTRNN numerical stability (Euler step size, parameter ranges) | 4 |
| R11 | Genome distance metric for speciation | 5 |
| R12 | Optimal population size per island | 5, 6 |
| R13 | PaGMO2 migration interval/rate defaults | 6 |
| R19 | SoA padding / alignment for SIMD (AVX-256/512) | 7 |
| R20 | Batching strategy: one large SimState vs. per-island SimState | 6 |
| R21 | Hot/cold split for constraint arrays | 7 |
| R22 | Organism removal mid-simulation (swap-and-pop?) | 5 |
| R23 | Scaling limits: max vertices/constraints per SimState at 60Hz | 7 |

---

## Confirmed Dependency Decisions (reference)

| Dependency | Decision | Notes |
|-----------|----------|-------|
| **Eigen** | ✅ Integrated | Project-wide math backbone. `Vec3 = Eigen::Vector3f`, `Eigen::Map` for SoA bulk ops. |
| **Polyscope** | ✅ Adopt | 3D viewer + ImGui. Fetched via FetchContent. |
| **Cereal** | ✅ Adopt | Serialization. Replaces custom binary (Phase 6). |
| **spdlog** | ✅ Adopt | Async logging. |
| **SQLite** | ✅ Adopt | Relational lineage tracking. |
| **HDF5** | ✅ Adopt | Bulk kinematics dumps. |
| **vcpkg** | ✅ Done | Manifest mode. All deps installed. |
| **Speciation mechanism** | 🟡 Pending | NEAT IDs vs. phenotypic vs. behavioral vs. none. |
| **ArrayFire** | ⏸ Deferred | Revisit at Phase 7 (GPU CTRNN). |

---

## Definition of Done (per phase)

1. All new headers/sources compile cleanly.
2. All new tests pass (`ctest --output-on-failure`).
3. Existing tests still pass (no regressions).
4. Code documented (Doxygen `///` on public API).
5. Brief demo or benchmark runnable from CLI.

**v1.0** = evolved truss robots with increasing fitness over generations, MPI island model, 3D visualization.
