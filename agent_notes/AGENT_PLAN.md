# AGENT_PLAN.md — Golem 2026 Implementation Roadmap

> Auto-generated implementation plan derived from `DEEPRESEARCH_PLANv1.txt`.
> Designed to be executed incrementally by a human developer or autonomous coding agent.

---

## 0. Current Codebase Audit

### What already exists

| Component | File(s) | Status |
|---|---|---|
| CMake build system | `CMakeLists.txt`, `tests/CMakeLists.txt` | **Working.** Builds `libtastyfish` with vcpkg + FetchContent. C++17. |
| Morphology PODs | `morphology.h` | **Complete.** Vec3, Vertex, Bar, Neuron (with Role enum), Synapse. |
| Genome | `genome.h / genome.cpp` | **Complete.** Variable-length genome, factory functions, validation, binary serialization. 25 tests. |
| SimState (ECS-lite) | `sim_state.h / sim_state.cpp` | **Complete.** SoA arrays, Genome→SimState decode with index remapping. 19 tests. |
| PBD physics + CTRNN | `pbd.h / pbd.cpp` | **Complete.** Full PBD solver, CTRNN Euler integration, actuator modulation, ground collision. 26 tests. |
| Tests | `tests/test_*.cpp` | **Good coverage** — test_genome (25), test_sim_state (19), test_pbd (26), test_dependencies (6), test_mpi (2). |

### Gap analysis vs. the design document

| Design Requirement | Current State | Gap Severity |
|---|---|---|
| **C++26 + `std::execution` policies** | C++17 | 🟡 Medium — compiler support still maturing; can start with C++20/23 and upgrade |
| **Entity Component System (ECS) / DOD** | ✅ **DONE** — `sim_state.h/.cpp` | SoA runtime state with `VertexArrays`, `ConstraintArrays`, `NeuronArrays`, `SynapseArrays`, `ActuatorArrays`. Genome→SimState decode with index remapping. 19 tests passing. |
| **3D morphology (vertices, bars, joints, actuators)** | ✅ **DONE** — `morphology.h` + `genome.h/.cpp` | Phase 1 complete. Vec3, Vertex, Bar, Neuron, Synapse POD structs. Genome container with factory, validation, serialization. 25 tests passing. |
| **Position Based Dynamics (PBD) physics** | ✅ **DONE** — `pbd.h/.cpp` | Full PBD solver with CTRNN, ground collision, actuators. 26 tests passing. |
| **CUDA GPU kernels for PBD** | None (`TF_USE_CUDA` flag exists but unused) | 🔴 Major — CUDA 11.5 installed, RTX 3080 available. Deferred to Phase 7. |
| **Variable-length genotype** | ✅ **DONE** — `Genome` is variable-length vectors | Phase 1 complete. Random seeding + tetrahedron fixture. |
| **Continuous-Time Recurrent NN (CTRNN)** | ✅ **DONE** — scalar loops in `pbd.cpp` | Euler-integrated CTRNN with synaptic weights, sensor gathering, actuator mapping. |
| **Structural mutation operators** | None | 🟠 Significant — need morphological + topological mutations |
| **Island Model MPI evolution** | Flat split + allreduce | 🟠 Significant — need topology, async migration, per-island state |
| **Tournament / Rank selection** | None | 🟡 Medium — straightforward to add |
| **3D Visualization** | ✅ Polyscope installed via FetchContent | Gated behind `-DTF_USE_POLYSCOPE=ON`. |
| **Dear ImGui debugger** | None | 🟡 Medium — bundled with Polyscope |
| **Differentiable physics** | None | 🟡 Medium — advanced feature, not blocking |
| **Baldwin Effect / lifetime learning** | None | 🟡 Medium — can layer on after core works |
| **Batch neural inference** | All organisms in single SimState pass | 🟡 Medium — SoA layout handles batch naturally; GPU port in Phase 7 |
| **Graph coloring for PBD parallelism** | None | 🟠 Significant — needed for correct GPU PBD |
| **Serialization / genome transmission** | ✅ **DONE** — binary serialize/deserialize with magic + version | Phase 1 complete. Round-trip tested. |

### What the current sketch does well

- **Test infrastructure is good.** Google Test + CTest + MPI test harness. This pattern should be preserved and extended.
- **Project layout is clean.** `include/tastyfish/`, `src/tastyfish/`, `tests/` separation is conventional and should be kept.
- **PBD pipeline is solid.** `morphology.h`, `genome.h/.cpp`, `sim_state.h/.cpp`, `pbd.h/.cpp` form a complete physics+neural pipeline. No external tensor library needed.

### What doesn't match the plan yet

1. ~~**No physics engine.**~~ ✅ **RESOLVED** — PBD truss simulator in `pbd.h/.cpp` with full constraint solver, ground collision, and CTRNN.
2. ~~**No 3D morphology representation.**~~ ✅ **RESOLVED** — `morphology.h` defines `Vec3`, `Vertex`, `Bar`, `Neuron`, `Synapse`. `genome.h/.cpp` provides the variable-length `Genome` container.
3. ~~**OOP vs DOD.**~~ ✅ **RESOLVED** — `sim_state.h/.cpp` implements SoA arrays with Genome→SimState decode and index remapping.
4. ~~**Brain is wrong architecture.**~~ ✅ **RESOLVED** — CTRNN with evolved topology in `pbd.cpp` (scalar loops over SoA arrays). No fixed-layer MLP.
5. **Genetic operators are trivial.** No structural mutations exist yet. The design requires: add/remove bars, split vertices, add/remove neurons, rewire synapses.
6. **MPI is a thin wrapper.** The design calls for a real island model with configurable topology (ring, fully-connected), periodic async migration of elite genomes, and per-island independent evolution.

---

### Dependency Architecture — Confirmed Decisions

Dependency options were investigated in `DEEPRESEARCH_DEPENDENCIES.md`. The decisions below are **final** unless revisited.

#### Neural / Tensor Operations (Phases 4, 7) — ✅ DECIDED

| Option | Decision | Rationale |
|---|---|---|
| **Bespoke scalar loops + Eigen** | ✅ **ADOPTED** | `pbd_step_neurons()` uses scalar loops over SoA arrays. Will add Eigen vectors/sparse matrices as network sizes grow. Hybrid approach: scalar loops for small nets (early evolution), Eigen sparse matrix-vector multiply when topologies exceed a heuristic threshold. |
| **ArrayFire** | ⏸ **DEFER** to Phase 7 | Only relevant if CUDA CTRNN needs a tensor abstraction beyond raw kernels. Revisit when GPU port begins. |

#### Linear Algebra (All phases) — ✅ DECIDED

| Option | Decision | Rationale |
|---|---|---|
| **Eigen** | ✅ **ADOPT** as project-wide math backbone | Header-only. Expression templates for zero-copy fused operations. Provides `Vector3f`, quaternions, affine transforms, and sparse matrices. Native data currency for Polyscope (zero-copy rendering). Replaces hand-rolled `Vec3` in `morphology.h`. |
| **Armadillo** | ❌ **SKIP** | Eigen covers all needs without requiring external BLAS/LAPACK binary linking. |

#### Graph / Morphology Representation (Phases 1–3) — ✅ DECIDED

| Option | Decision | Rationale |
|---|---|---|
| **Native flat vectors** | ✅ **KEEP** (already in place) | `SimState` SoA arrays (`std::vector<float>` for positions, velocities, etc.) provide maximum cache coherency for PBD hot loops. Domain-specific graph traversals are simple enough to write by hand. |
| **Boost Graph / CXXGraph** | ❌ **SKIP** | BGL: hostile DX, archaic templates. CXXGraph: `unordered_map` + smart ptr indirection causes cache thrashing at PBD-frequency traversal rates. Neither justified for our small, domain-specific graphs. |

#### Speciation / Genome Distance (Phase 5) — 🟡 DECISION PENDING

This decision requires more research before committing. The choice of speciation mechanism significantly affects evolutionary dynamics — it determines whether novel morphologies survive long enough to be optimized.

| Option | Status | How It Works | Pros | Cons | Open Questions |
|---|---|---|---|---|---|
| **NEAT-style innovation IDs** | Under consideration | Each structural mutation (add node, add edge) gets a globally unique integer. Genome distance = count of non-matching innovation IDs + average weight difference of matching genes. O(n) linear scan. | Trivial to implement. O(n) per comparison. Proven in NEAT (Stanley & Miikkulainen 2002). | Assumes mutations are the dominant source of topological variation — may not hold for our morphological mutations (add bar, split vertex, bisect bar) which change the *spatial* structure, not just the neural graph. Innovation IDs track *history*, not *phenotypic similarity*. Two morphologically identical robots created via different mutation paths would be classified as different species. | Does this work well for co-evolving morphology + brain, or only for fixed-body neural topology evolution? How do we assign innovation IDs to morphological mutations (bars, vertices) vs. neural mutations (neurons, synapses)? |
| **Phenotypic distance (custom)** | Under consideration | Compare actual morphological features: vertex count, bar count, bounding box, mass distribution, connectivity degree histogram, neuron count by role. Weighted Euclidean distance in feature space. | Measures what the organism *is*, not how it got there. Two convergent morphologies correctly cluster together. Directly interpretable. | Must hand-design the feature set and tune weights. Not grounded in formal theory. Risk of the distance metric not correlating with actual behavioral differences. | What morphological features best predict behavioral similarity? Should we include neural topology features (synapse density, mean path length) or only structural features? |
| **Graph Edit Distance (GED)** | Likely skip | Minimum-cost sequence of node/edge insertions, deletions, substitutions to transform one graph into another. Mathematically rigorous. | Formal, well-studied metric. Captures structural similarity directly. | NP-hard — exact computation intractable for graphs with >20 nodes. Approximations (bipartite matching) are O(n³) per pair. With population=200, that's ~20,000 pairings per generation. | Are heuristic GED approximations (e.g., GEDLIB's bipartite algorithm) fast enough if we limit genome size to <50 vertices? |
| **Behavioral distance** | Under consideration | Run each organism for a short evaluation, record its trajectory (CoM positions over time). Distance = DTW or Euclidean between trajectory vectors. | Captures what actually matters — organisms that move the same way are the same species regardless of morphology. | Requires simulating every organism before speciation assignment, adding computational cost. Trajectories are noisy and sensitive to initial conditions. | How many simulation steps are needed for a reliable behavioral fingerprint? Is this too expensive to compute every generation? |
| **No speciation** | Fallback | Skip speciation entirely. Use plain (μ+λ) or tournament selection without fitness sharing. | Simplest possible implementation. Zero overhead. | Novel morphologies get immediately outcompeted by optimized incumbents. Premature convergence to local optima. Loss of population diversity. | For a hobby project with modest population sizes (50–200), is speciation essential or can we get away without it initially? |

**Key research questions before deciding:**
1. Did the original Golem (Lipson & Pollack 2000) use any speciation or niching mechanism, or did they rely on other diversity-maintenance strategies (e.g., large populations, explicit diversity objectives)?
2. What speciation mechanism does Framsticks use for its variable-morphology creatures?
3. For NEAT-style innovation IDs applied to *morphological* mutations: when we "bisect bar" (insert vertex at midpoint, creating two bars), does the new vertex get one innovation ID, or do the two new bars each get IDs? What about the removed original bar?
4. Is there a lightweight approximation to GED that's fast enough for online use (e.g., comparing only degree sequences or spectral graph features)?
5. Could we start with no speciation and add it later if we observe premature convergence?

#### 3D Visualization (Phase 8) — ✅ DECIDED

| Option | Decision | Rationale |
|---|---|---|
| **Polyscope** | ✅ **ADOPT** | Lightweight, Eigen-native (zero-copy data), bundles Dear ImGui + ImPlot for debug panels. Non-invasive — doesn't own the main loop. `updateVertexPositions()` for live PBD playback. Dramatically less boilerplate than raw Vulkan. |
| **Raw Vulkan** | ❌ **SKIP** | Months of boilerplate for a hobby project. If Polyscope hits scaling limits, revisit later — but it won't block progress. |
| **SimpleVTK** | ✅ **ADOPT** for offline export | Header-only VTK XML writer for ParaView/Blender publication-quality renders. Zero runtime cost when not exporting. Complements Polyscope. |

#### Serialization / MPI Transport (Phases 1, 6) — ✅ DECIDED

| Option | Decision | Rationale |
|---|---|---|
| **Cereal** | ✅ **ADOPT** | Header-only. Native STL container support. Trivial MPI genome transport — serialize to `std::stringstream`, send as `MPI_CHAR`, deserialize on receiver. Handles schema evolution better than custom binary. Replaces current custom binary format. |
| **FlatBuffers / Cap'n Proto** | ❌ **SKIP** | Zero-copy overkill for KB-scale genomes. Inside-out construction boilerplate not justified. |

#### Telemetry / Logging (Phases 5–8) — ✅ DECIDED

| Option | Decision | Rationale |
|---|---|---|
| **spdlog** | ✅ **ADOPT** | Fast async logging. Replaces raw `std::cout`. Negligible integration cost via vcpkg. |
| **SQLite** | ✅ **ADOPT** | Relational lineage tracking — per-generation fitness, speciation, ancestry. Query with Python/Pandas post-run. |
| **HDF5** | ✅ **ADOPT** | Bulk kinematics dumps — vertex position time-series, dense neural state snapshots. SQLite stores filepath references to HDF5 datasets. |
| **CSV** | ✅ **ADOPT** as supplement | Quick-and-dirty generational summaries for fast inspection. Not a primary format. |

#### Package Management (Build system) — ✅ DECIDED & IMPLEMENTED

| Option | Decision | Rationale |
|---|---|---|
| **vcpkg (manifest mode)** | ✅ **ADOPTED — LIVE** | `vcpkg.json` in repo root. Builds from source (ABI safe), no Python needed. Manages: Eigen 5.0, Cereal 1.3, spdlog 1.17, SQLite 3.51, HDF5 2.0, GTest 1.17. Configure via `-DCMAKE_TOOLCHAIN_FILE=vcpkg/scripts/buildsystems/vcpkg.cmake`. |
| **CMake FetchContent** | ✅ **ADOPTED for Polyscope** | Polyscope v2.3.0 not available in vcpkg registry — fetched from GitHub at configure time. Gated behind `-DTF_USE_POLYSCOPE=ON` (default ON). |
| **Conan / CPM** | ❌ **SKIP** | Conan requires Python venv (overkill). CPM breaks on non-CMake deps like HDF5. |

**Implementation status:** vcpkg cloned, bootstrapped, `vcpkg.json` manifest created, all `find_package()` calls added to `CMakeLists.txt`, libraries linked to `tastyfish` target. Dependency smoke test (`test_dependencies.cpp`) verifies Eigen3, cereal, spdlog, SQLite3, Polyscope, and HDF5 all link and function correctly. All 6 smoke tests passing.

#### Decision Impact Summary

| Decision | Phases Affected | Migration Effort | Status |
|---|---|---|---|
| Adopt Eigen | All | Medium — replace `Vec3`, update SoA types, add Eigen sparse for CTRNN | ✅ Confirmed |
| Adopt Polyscope (skip Vulkan) | 8 | High savings — months of boilerplate avoided | ✅ Confirmed — installed via FetchContent |
| Adopt Cereal (replace custom binary) | 1, 6 | Low — add `serialize()` methods to Genome structs | ✅ Confirmed — installed via vcpkg |
| Adopt vcpkg | Build system | Medium — one-time setup, then easier forever | ✅ **DONE** — vcpkg.json + smoke test passing |
| Adopt spdlog + SQLite + HDF5 + CSV | 5–8 | Low–Medium — incremental, not blocking | ✅ Confirmed — all installed via vcpkg |
| Speciation mechanism | 5 | TBD — depends on research outcome | 🟡 Pending research |

---

## 1. Implementation Phases

### Phase 1: Morphology & Genotype Representation — ✅ COMPLETE

**Implemented files:**
- `include/tastyfish/morphology.h` — `Vec3` (math ops), `Vertex`, `Bar`, `Neuron` (with `Role` enum: Hidden/Sensor/Motor), `Synapse`
- `include/tastyfish/genome.h` — `Genome` struct, `GenomeSeedConfig`, factory functions, serialization API
- `src/tastyfish/genome.cpp` — validation (`is_valid`), CoM, random genome (spanning tree + random edges), tetrahedron fixture, binary serialize/deserialize (magic "TFGN" + version 1)
- `include/tastyfish/sim_state.h` — `OrganismSlice`, SoA arrays (`VertexArrays`, `ConstraintArrays`, `NeuronArrays`, `SynapseArrays`, `ActuatorArrays`), `SimState`
- `src/tastyfish/sim_state.cpp` — Genome→SimState decode with local→global index remapping, CoM, displacement fitness
- `tests/test_genome.cpp` — 25 tests (Vec3 math, construction, validation edge cases, serialization round-trips)
- `tests/test_sim_state.cpp` — 19 tests (decode fidelity, multi-organism remapping, contiguity, fitness)

**Key decisions:**
- Custom "ECS-lite" with SoA arrays in `SimState` rather than EnTT (5 component types too few for full ECS framework).
- Binary serialization with magic bytes + version for forward compatibility.
- Neuron roles (Sensor/Hidden/Motor) as part of genome, subject to future mutation.

> **RESEARCH QUESTIONS FOR RESEARCH AGENT (emerged from Phase 1 implementation):**
>
> **RQ-1: Golem initial genome seeding strategy.**
> I implemented a random spanning-tree + extra-edges approach to guarantee connectivity, then randomly assigned neuron roles (sensor/hidden/motor) and wired actuators to motor neurons. But the original Golem paper may have used a very different seeding strategy. **Research task:** Read the original Lipson & Pollack 2000 Nature paper and the extended Brandeis technical report (`naturegolem.pdf`). Answer:
>   - What was the *minimum* starting genome? (e.g., did they seed with a single bar + single neuron, or something more complex?)
>   - Were initial genomes purely random, or were they seeded from a hand-designed "template" morphology?
>   - Were starting vertices placed in 3D space randomly, or laid out on a grid / lattice?
>   - Was there a minimum connectivity requirement (e.g., must be a single connected component)?
>
> **RQ-2: Neuron role assignment — fixed vs. evolved.**
> I hard-coded `Neuron::Role` as an immutable tag (Sensor/Hidden/Motor) assigned at genome creation. But the design doc suggests roles might be *part of the genome* and subject to mutation (e.g., a hidden neuron could mutate into a motor neuron that then gets wired to a bar). **Research task:** Investigate:
>   - In the original Golem, were neuron roles fixed or mutable?
>   - In NEAT and HyperNEAT, how are input/output nodes handled vs. hidden nodes? Are I/O nodes ever added/removed?
>   - What are the implications for genome validity if a motor neuron loses its role — does the actuator bar just go passive?
>
> **RQ-3: Actuator model — amplitude, frequency, phase.**
> I implemented actuators as `effective_rest_length = base * (1 + amplitude * neuron_output)` where `neuron_output` is the sigmoid of the CTRNN state. But the original Golem may have had a more nuanced actuator model (e.g., sinusoidal oscillation with evolvable frequency/phase, or proportional control). **Research task:**
>   - How exactly did the original Golem map neuron output to actuator displacement?
>   - Was there a maximum contraction/extension ratio? (my `amplitude` param is 0.1–0.5, meaning 10%–50% length change — is this physically reasonable?)
>   - Did the original use continuous-time neurons or discrete synchronized cycles? (The nature paper says "artificial neurons" but isn't specific about dynamics.)
>
> **RQ-4: Bar stiffness and material properties.**
> I set `stiffness` as a single float per bar (used as PBD compliance). The design doc mentions "elasticity" parameters but doesn't specify ranges. **Research task:**
>   - What PBD stiffness values produce realistic behavior for 3D-printed bar structures? (We need to map between PBD compliance parameter and real-world Young's modulus.)
>   - Should stiffness be evolvable, or fixed across all bars?
>   - What is the typical mass-to-length ratio for Golem-scale bars (the originals were ~10–30 cm)?
>
> **RQ-5: Genome size bounds and bloat control.**
> Random genomes currently generate 4–12 vertices. The evolution loop will add/remove structure via mutations. Without controls, genomes can bloat to thousands of components ("genetic drift toward complexity"). **Research task:**
>   - Did the original Golem impose genome size limits?
>   - What anti-bloat mechanisms are used in variable-length evolutionary systems? (parsimony pressure, Minimum Description Length, explicit size penalties?)
>   - What is a reasonable maximum genome size for real-time CPU PBD simulation? (i.e., how many vertices/bars can we PBD-solve at 60 Hz on a single core?)

---

### Phase 2: Structural Mutation Operators

**Goal:** Implement the full suite of genetic operators that modify morphology and neural topology.

#### 2.1 Parameter mutations
- Gaussian noise on vertex positions, bar rest lengths, bar stiffness, synapse weights, neuron biases/taus.

#### 2.2 Morphological mutations
- **Add dangling bar:** pick a random vertex, create new vertex nearby, connect with a bar.
- **Remove bar:** pick a random bar, remove it (and orphaned vertices).
- **Split vertex:** replace vertex V with two vertices V₁, V₂ connected by a new bar; redistribute connected bars.
- **Bisect bar:** insert a new vertex at the midpoint of an existing bar, creating two bars.

#### 2.3 Neural mutations
- **Add neuron:** insert a new neuron with random bias/tau.
- **Remove neuron:** delete a neuron and all connected synapses.
- **Add synapse:** connect two random neurons with a random weight.
- **Remove synapse:** delete a random synapse.
- **Attach actuator:** wire a neuron output to a structural bar, converting it to an actuator.
- **Detach actuator:** convert an actuator bar back to passive structure.

#### 2.4 Crossover (optional / deferred)
- Graph-based crossover is notoriously difficult for variable-topology genomes. The original Golem relied primarily on mutation. Implement a simple "subgraph swap" crossover as a stretch goal.

#### 2.5 Tests
- Each mutation preserves genome invariants.
- Statistical tests: after N mutations, genome size grows/shrinks within expected bounds.

**Files to create/modify:**
- `include/tastyfish/mutation.h` (new)
- `src/tastyfish/mutation.cpp` (new)
- `tests/test_mutation.cpp` (new)

> **RESEARCH NEEDED:**
> - What are good probability distributions for each mutation type? The original Golem used specific rates — dig these out of the paper.
> - How to handle genome validity after mutation (e.g., disconnected components, zero-length bars)?

---

### Phase 3: CPU PBD Physics Engine — ✅ CORE IMPLEMENTED

**Implemented files:**
- `include/tastyfish/pbd.h` — `PBDConfig` struct, all sub-step function declarations, `pbd_step()` / `pbd_run()` entry points
- `src/tastyfish/pbd.cpp` — Full PBD solver: gravity, velocity damping, position prediction, Gauss-Seidel distance constraint projection, velocity update, position finalize, Coulomb ground collision (with static/dynamic friction + restitution). Also: CTRNN Euler integration (`pbd_step_neurons`), actuator modulation (`pbd_apply_actuators`), proprioceptive sensor gathering (`pbd_gather_sensor_input` — bar strain + CoM height).
- `tests/test_pbd.cpp` — 26 tests (sub-step isolation, full-sim drop tests, energy bounds, actuator modulation, CTRNN decay/sigmoid/synaptic driving, multi-organism independence, fitness, sensor input)

**What's working:**
- Complete PBD loop with configurable params (gravity, solver iterations, damping, friction, restitution)
- Distance constraints converge (tested with compressed, stretched, and rest-length bars)
- Tetrahedron and triangle truss drop from height, settle on ground, maintain shape
- Actuators modulate rest length from `[-amplitude, +amplitude]` based on mapped neuron output
- CTRNN step with Euler integration, sigmoid activation, synaptic weight propagation
- Multi-organism simulation (independent organisms in same SimState)
- Energy stays bounded (dissipative system as expected)

**Known limitations / remaining work:**
- Gauss-Seidel constraint ordering is naive (not graph-colored) — order-dependent results
- Friction model is heuristic (impulse-proportional), not physically rigorous
- Sensor model is minimal (avg bar strain + CoM height) — needs richer proprioception
- No angular/bending constraints — structures are free to fold flat

> **RESEARCH QUESTIONS FOR RESEARCH AGENT (emerged from Phase 3 PBD implementation):**
>
> **RQ-6: Optimal PBD solver iteration count for truss robots.**
> The `pbd_solve_constraints_once()` function in `src/tastyfish/pbd.cpp` uses a configurable number of Gauss-Seidel passes (default 10). The Müller et al. 2007 paper "Position Based Dynamics" (Journal of Visual Communication and Image Representation, 18(2):109–118) suggests 1–20 iterations. The XPBD paper by Macklin, Müller, and Chentanez (2016, MIG '16) introduces compliance-based formulation that converges in fewer iterations. **Research task:**
>   - For truss-bar structures with 4–50 vertices and 6–100 bars (typical for evolved Golem robots), how many Gauss-Seidel iterations are needed for <5% constraint drift?
>   - Does the XPBD compliance formulation (Macklin et al. 2016) offer meaningful convergence improvement over standard PBD for our bar densities, and is the implementation complexity justified?
>   - What is the per-iteration CPU cost for N constraints? (We need real-time 60fps for populations of ~100 organisms.)
>   - Should we switch from Gauss-Seidel to Jacobi iteration? Jacobi is embarrassingly parallel (better for future GPU port) but converges slower.
>
> **RQ-7: Ground contact model for bar-and-node robots.**
> The current `pbd_ground_collision()` in `src/tastyfish/pbd.cpp` uses positional projection (clamp y≥0) combined with a heuristic Coulomb friction model where friction impulse is proportional to `|v_normal| + depth * 10.0`. This is not physically rigorous. **Research task:**
>   - The original Golem system (Lipson & Pollack, "Automatic design and manufacture of robotic lifeforms", Nature 406, 2000) used a "dynamical simulation" — what ground contact model did they use specifically? Was it penalty-based (spring-dashpot) or constraint-based?
>   - Compare three approaches for PBD ground contact: (a) positional projection + velocity correction (current), (b) unilateral constraint (treat ground as a distance constraint with inequality), (c) penalty spring. Which is most stable and easiest to tune?
>   - What static/dynamic friction coefficients produce realistic locomotion for bar robots on a flat surface? (Current defaults: μ_s=0.5, μ_d=0.3.)
>   - Is per-vertex ground contact sufficient, or do we need bar-ground (continuous) collision for long bars that bridge over terrain?
>
> **RQ-8: Velocity damping strategy for PBD truss simulation.**
> The current implementation in `src/tastyfish/pbd.cpp` applies uniform multiplicative damping (`vel *= 0.99`) to all vertices every timestep. This is simple but physically unrealistic — it damps translational motion uniformly, including desired locomotion. **Research task:**
>   - Müller et al. 2007 ("Position Based Dynamics", JVCIR 18(2)) describes a rigid-body-aware damping scheme that extracts the linear and angular motion components and damps only the residual deformation. Is this worth implementing for our truss structures? What is the computational overhead?
>   - The XPBD paper (Macklin et al. 2016) suggests constraint-level damping (damping integrated into the constraint solve). Is this more appropriate for bar structures where we want bars to not oscillate but the whole structure to translate freely?
>   - What damping coefficient range produces good evolved locomotion? Too high → creatures can't move; too low → perpetual vibration. Are there published values for evolved soft-robot simulations?
>   - Should damping be per-vertex (allowing evolution to create "stiff" vs. "floppy" regions) or global?
>
> **RQ-9: Angular / bending constraints for 3D trusses.**
> The current PBD solver only has distance constraints (bars maintain rest length between two vertices). There are no angular constraints, meaning a tetrahedron can fold flat into a triangle and a cube can collapse like a hinge. **Research task:**
>   - The original Golem system (Lipson & Pollack 2000, Nature) and the Framsticks system (Komosinski & Ulatowski, "Framsticks: towards a simulation of a nature-like world, creatures and evolution", 1999) — did either of these use angular/dihedral constraints, or were bar-and-node trusses purely distance-constrained?
>   - In PBD, angular constraints can be formulated as: (a) explicit angle constraint between three vertices, (b) dihedral constraint between four vertices, or (c) simply adding redundant bars (cross-bracing) so the structure is rigid. Which approach is simplest and most GPU-friendly?
>   - For evolved morphologies, should angular stiffness be part of the genome (evolvable), or fixed?
>   - What is the minimum number of bars needed to make a 3D structure geometrically rigid? (For N vertices, how many bars are needed for rigidity? The rule for trusses is 3N−6 for 3D rigidity.)
>
> **RQ-10: Constraint ordering and graph coloring for parallel PBD.**
> The current `pbd_solve_constraints_once()` iterates over constraints sequentially (Gauss-Seidel). Two constraints sharing a vertex have a read-write dependency. For the CPU this works but produces order-dependent results; for the future CUDA port (Phase 7), we need parallel-safe batching. **Research task:**
>   - Greedy graph coloring of the constraint-vertex dependency graph: for typical evolved truss topologies (4–50 vertices, degree ~3–6), how many colors are typically needed?
>   - The "Position Based Fluids" paper (Macklin & Müller, 2013, SIGGRAPH) uses a red-black coloring scheme for spatial hashing. Is this applicable to our constraint graph, or do we need general graph coloring?
>   - Can we pre-compute the constraint ordering/coloring once when decoding Genome→SimState and store it in a new `ColorArrays` component in `sim_state.h`?
>   - Welsh-Powell vs. greedy-sequential vs. DSatur: which algorithm is best for our small graphs?
>
> **RQ-11: PBD time step and sub-stepping strategy.**
> The current `pbd_step()` uses a single timestep of `dt = 1/60 s`. For stiff constraints or fast motion, this may be too coarse and cause constraint violations or instability. **Research task:**
>   - Müller et al. 2007 ("Position Based Dynamics") notes that PBD stiffness is time-step dependent — halving dt effectively doubles stiffness. The XPBD formulation (Macklin et al. 2016) decouples stiffness from dt. How much does this matter at our scales?
>   - Should we use sub-stepping (e.g., 4 physics sub-steps per visual frame at dt=1/240) for stability, or is 1/60 sufficient for bar trusses with 10 solver iterations?
>   - What is the maximum bar stiffness we can support at dt=1/60 before the simulation becomes unstable?
>   - For evolved robots, should dt be adaptive (smaller steps for faster-moving creatures)?
>
> **RQ-12: Sensor model design for proprioception and exteroception.**
> The current `pbd_gather_sensor_input()` in `src/tastyfish/pbd.cpp` provides only two signal types: average bar strain (compression/extension ratio) and center-of-mass height. This is likely insufficient for learning complex gaits. **Research task:**
>   - The original Golem system (Lipson & Pollack 2000) — what sensory inputs did the neural controller receive? Were there per-bar or per-vertex sensors, or only global body-frame quantities?
>   - The Framsticks system (Komosinski & Ulatowski 1999) provided per-joint angle sensors and touch sensors. How were touch sensors implemented in bar-and-node structures?
>   - For CTRNN-driven locomotion, what minimal sensor set enables gait discovery? Published evolved soft-body locomotion work (e.g., Cheney et al. "Unshackling Evolution", SoftRobotics 2014; Kriegman et al. "A scalable pipeline for designing reconfigurable organisms", PNAS 2020) — what sensor modalities do they use?
>   - Should each sensor neuron be mapped to a specific body part (e.g., bar i's strain goes to sensor neuron i), or should sensor allocation be part of the genome and subject to evolution?
>   - How should ground contact be sensed? Binary "is this vertex touching ground" vs. continuous normal force?

---

### Phase 4: CTRNN Neural Controller via Eigen

**Goal:** Formalize and extend the existing CTRNN in `pbd.cpp` into an Eigen-backed neural controller for larger networks.

**Dependency:** Eigen (confirmed).

#### 4.1 CTRNN dynamics

The CTRNN update rule for neuron *i*:

```
τ_i * (dy_i/dt) = -y_i + Σ_j(w_ij * σ(y_j + b_j)) + I_i
```

Where `y_i` is the state, `τ_i` is the time constant, `w_ij` is the synaptic weight, `σ` is sigmoid, `b_j` is bias, and `I_i` is sensory input.

#### 4.2 Implementation (Eigen-backed)

- The existing `pbd_step_neurons()` in `pbd.cpp` already implements CTRNN Euler integration using scalar loops over SoA arrays. This is the **production path**.
- **Formalize the Eigen transition:** Replace hand-rolled scalar loops with `Eigen::VectorXf` for neuron state/bias/tau and `Eigen::SparseMatrix<float>` for the synaptic weight matrix once network sizes justify it.
- **Hybrid strategy:** Keep scalar loops for small networks (<50 neurons, typical in early evolution). Switch to Eigen sparse matrix-vector multiply (`W * sigma(state + bias)`) when topological complexity crosses a heuristic threshold.
- Internal state: SoA arrays in `SimState` (`NeuronArrays`, `SynapseArrays`) remain the source of truth. Eigen views (`Eigen::Map<>`) wrap existing contiguous memory — zero-copy.
- Outputs: motor neurons drive actuator bars via `pbd_apply_actuators()` (already working).

#### 4.3 Batch inference

- For population-wide evaluation, all organisms already coexist in a single `SimState` with global neuron/synapse indices. No batching needed — the SoA layout naturally processes all neurons in one pass.
- For future GPU port (Phase 7): pack synaptic weights into a block-diagonal Eigen sparse matrix (one block per organism) for a single large SpMV.

#### 4.4 Sensory inputs

Define what each organism perceives:
- Proprioception: bar lengths, bar velocities, joint angles.
- Exteroception: height of center of mass, ground contact booleans.
- (Future: distance to food, other organisms, etc.)
- See RQ-12 for detailed sensor model research.

#### 4.5 Tests
- CTRNN with identity connectivity produces expected decay dynamics. (Already in `test_pbd.cpp`.)
- CTRNN with oscillatory weights produces oscillating output. (Already in `test_pbd.cpp`.)
- Eigen sparse SpMV produces same results as scalar loop (new test for hybrid threshold).

**Files to create/modify:**
- Extend `pbd.h` / `pbd.cpp` with Eigen sparse path.
- Add new Eigen sparse CTRNN tests.

> **RESEARCH NEEDED:**
> - Best Euler step size for CTRNN stability with evolved parameters (tau/weight ranges).
> - Which neurons are sensory vs. motor vs. hidden — is this part of the genome or a convention?
> - Eigen sparse matrix performance for small networks (<100 neurons): is `SparseMatrix<float> * VectorXf` actually faster than a scalar loop at this scale, or is the sparse format overhead dominant?

---

### Phase 5: Upgraded Evolution Loop

**Goal:** Build a full-featured evolutionary engine using the Genome→SimState→PBD pipeline.

#### 5.1 Selection strategies

- **Tournament selection:** configurable tournament size (default k=3).
- **Rank selection:** as alternative.
- **Elitism:** top N individuals copied unchanged.
- Make selection strategy pluggable via `std::function` or enum.

#### 5.2 New evolution loop

```
for each generation:
    1. Decode genomes -> PBD structures + CTRNNs
    2. Simulate N steps (PBD + CTRNN)
    3. Evaluate fitness (CoM displacement)
    4. Select parents (tournament)
    5. Apply structural + parameter mutations
    6. (Optional) crossover
    7. Enforce elitism
    8. Log statistics
```

#### 5.3 Speciation (decision pending — see Dependency Architecture section)

- Track morphological similarity via a genome/phenotype distance metric.
- Protect novel morphologies from immediate extinction via fitness sharing / niching.
- **Decision pending:** The speciation mechanism (NEAT innovation IDs vs. phenotypic distance vs. behavioral distance vs. none) is not yet decided. See the detailed comparison table in the "Speciation / Genome Distance" section of the Dependency Architecture above. Implementation of this sub-phase is blocked on that research.
- **Fallback:** If speciation is deferred, start with plain tournament selection (5.1) and add speciation later if premature convergence is observed.

#### 5.4 Tests
- Tournament selection statistical distribution.
- Fitness monotonically non-decreasing with elitism.
- Population diversity metrics over generations.

**Files to create/modify:**
- `include/tastyfish/evolution.h` (new)
- `src/tastyfish/evolution.cpp` (new)
- `include/tastyfish/selection.h` (new)
- `src/tastyfish/selection.cpp` (new)
- `tests/test_selection.cpp` (new)
- `tests/test_evolution.cpp` (new)

> **RESEARCH NEEDED:**
> - **Speciation mechanism** — detailed options and open questions documented in Dependency Architecture section above. Key question: does NEAT-style innovation ID tracking work for co-evolved morphology+brain, or do we need phenotypic/behavioral distance?
> - Population sizing: how many individuals per island for robust morphological evolution?
> - Did the original Golem or Framsticks use speciation? What diversity-maintenance strategies did they use?

---

### Phase 6: Island Model MPI

**Goal:** Implement proper distributed island-model evolution.

#### 6.1 Island topology

- Each MPI rank = one island with its own sub-population.
- Configurable topology: ring, fully-connected, random graph.
- Store topology as adjacency list.

#### 6.2 Migration

- Every M generations, each island sends its top-K genomes to neighbors.
- Use `MPI_Isend` / `MPI_Irecv` for non-blocking async migration.
- Receiving island replaces its worst-K individuals with immigrants.

#### 6.3 Genome serialization over MPI

- Serialize `Genome` to flat byte buffer.
- Use `MPI_Pack` / `MPI_Unpack` or custom serialization from Phase 1.3.

#### 6.4 Global statistics

- Periodic `MPI_Allreduce` for best fitness, mean fitness, diversity metrics.
- Rank 0 logs to file / stdout.

#### 6.5 Tests
- 2-rank migration: verify genome arrives intact.
- Ring topology: verify each rank has exactly 2 neighbors.
- Evolution with MPI produces equivalent or better results than single-process.

**Files to create/modify:**
- Major rewrite of `evolve_mpi()` in `evolution.cpp`.
- `include/tastyfish/island.h` (new)
- `src/tastyfish/island.cpp` (new)
- `tests/test_mpi.cpp` (update).

> **RESEARCH NEEDED:**
> - Migration interval and migration rate: what values work well for morphological evolution? PaGMO2 defaults?
> - Async vs. sync migration tradeoffs on real cluster hardware.

---

### Phase 7: CUDA GPU PBD Engine

**Goal:** Port the CPU PBD solver to CUDA for massively parallel evaluation.

#### 7.1 GPU data layout

- All PBD arrays (`pos_x`, `vel_x`, `c_v0`, etc.) allocated in device memory.
- One CUDA block per organism; threads within a block cooperate on that organism's constraints.

#### 7.2 Graph coloring

- Before simulation, color the constraint graph so no two constraints sharing a vertex have the same color.
- Execute solve passes color-by-color (all same-color constraints are independent → no race conditions).

#### 7.3 CUDA kernels

- `apply_gravity_kernel` — trivially parallel over vertices.
- `predict_positions_kernel` — trivially parallel over vertices.
- `solve_constraints_kernel` — parallel over constraints *within one color group*.
- `update_velocity_kernel` — trivially parallel over vertices.
- `ground_collision_kernel` — trivially parallel over vertices.

#### 7.4 Eigen ↔ CUDA interop

- PBD state lives in CUDA memory.
- Sensory inputs extracted via CUDA kernel → written to device-side arrays.
- CTRNN inference on GPU: synaptic weight matrix as CUDA sparse (cuSPARSE) or custom kernel.
- Actuator outputs written back to PBD rest-length arrays on device.

#### 7.5 Tests
- GPU PBD produces same results as CPU PBD (within floating-point tolerance).
- Benchmark: GPU should be >10x faster for populations > 100.

**Files to create/modify:**
- `src/tastyfish/pbd_cuda.cu` (new)
- `include/tastyfish/pbd_cuda.h` (new)
- `tests/test_pbd_cuda.cpp` (new)
- Update `CMakeLists.txt` for CUDA language.

> **RESEARCH NEEDED:**
> - Graph coloring algorithm choice: greedy vs. Welsh-Powell. Truss graphs are typically low-degree so greedy should suffice.
> - CUDA sparse matrix support: cuSPARSE for CTRNN weight matrices vs. custom kernel for small networks.
> - Shared memory usage in constraint solver for vertex positions within a block.
> - CUDA toolkit confirmed available (`nvcc` returns exit code 0). RTX 3080 12 GB, driver 560.94.

---

### Phase 8: Visualization (Polyscope + ImGui)

**Goal:** Real-time 3D rendering of the simulated robots with debug overlays.

**Dependency:** Polyscope (confirmed). No Vulkan.

#### 8.1 Polyscope renderer

- Register each organism as a Polyscope "curve network" (vertices + edges) or "surface mesh" (if we triangulate the truss).
- `polyscope::registerCurveNetwork("organism_" + id, vertices, edges)` for bar-and-node display.
- Ground plane via `polyscope::registerSurfaceMesh()` with a flat quad.
- Camera controls provided by Polyscope out of the box (orbit, pan, zoom).
- Color-code bars by stress via `addEdgeScalarQuantity("stress", strain_values)` with a diverging colormap (tension=blue, compression=red).
- Live position updates via `updateNodePositions()` — push new vertex positions each PBD frame without rebuilding the scene.

#### 8.2 Data pipeline (Eigen → Polyscope, zero-copy)

- Polyscope's data adaptors accept `Eigen::MatrixX3f` and `std::vector<std::array<size_t,2>>` natively.
- Wrap `SimState` SoA arrays (`pos_x/y/z`) into an `Eigen::Map<Eigen::MatrixX3f>` and pass directly — no intermediate copy.
- For GPU PBD (Phase 7): copy device arrays to host once per visual frame, then push to Polyscope. True zero-copy CUDA↔OpenGL interop is a stretch goal.

#### 8.3 ImGui debug panels (bundled with Polyscope)

- Polyscope bundles Dear ImGui and ImPlot. Custom panels via `polyscope::state::userCallback`.
- **Fitness dashboard:** best/mean/worst fitness per generation (ImPlot line chart).
- **Population viewer:** grid of thumbnails showing top-N organisms.
- **Entity inspector:** select an organism → see vertex positions, bar stresses, neuron activations.
- **Playback controls:** pause, step, speed slider, generation scrubber.

#### 8.4 Offline export (SimpleVTK)

- Export vertex positions + bar connectivity as VTK XML (`.vtp` polydata) at configurable frame intervals.
- Load into ParaView for time-series animation or Blender (via SciBlend) for publication-quality renders.
- Triggered by config flag or keyboard shortcut — zero cost when not recording.

#### 8.5 Tests
- Rendering is inherently visual; focus on integration tests that Polyscope initializes and ImGui panels render without crashes.
- Verify VTK export produces valid XML that ParaView can open.

**Files to create/modify:**
- `src/tastyfish/renderer.cpp` (new)
- `include/tastyfish/renderer.h` (new)
- `src/tastyfish/gui.cpp` (new)
- `include/tastyfish/gui.h` (new)
- Add Polyscope + SimpleVTK dependencies to `CMakeLists.txt` (via vcpkg).

> **RESEARCH NEEDED:**
> - Polyscope curve network vs. surface mesh: which is better for bar-and-node truss display? Curve networks show edges directly but lack surface shading.
> - Polyscope performance limits: how many curve networks (organisms) can be displayed simultaneously before frame rate drops?
> - Whether to defer this phase entirely until the core simulation works headless.

---

### Phase 9: Advanced Features (Stretch Goals)

These are listed in the design doc but can be deferred until the core system works end-to-end.

| Feature | Priority | Notes |
|---|---|---|
| C++26 `std::execution` parallel policies | Low | Replace `std::for_each` loops once compiler support is stable. GCC 14+ / Clang 19+ needed. |
| Differentiable physics (backprop through PBD) | Low | Requires Enzyme or custom adjoint code. Major research effort. |
| Baldwin Effect / lifetime learning | Medium | Add per-lifetime Hebbian learning or short RL episodes before fitness eval. |
| Compile-time reflection for serialization | Low | C++26 `std::meta` is bleeding edge. Use manual serialization for now. |
| Crossover for variable-topology genomes | Medium | Graph-based crossover; NEAT-style or subgraph swap. |
| Fabrication pipeline (STL export) | Low | Export best genome as 3D-printable STL mesh. Fun but not core. |

---

## 2. Suggested Execution Order

```
Phase 1 ✅ →  Phase 2  →  Phase 3 ✅ →  Phase 4  →  Phase 5
  (Done)     (Mutations)    (Done)      (CTRNN)   (Evo Loop)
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

- Phases 1-5 are **sequential** and form the critical path.
- Phase 6 (MPI) and Phase 7 (GPU) are **independent** of each other and can be parallelized.
- Phase 8 (Polyscope visualization) can start as soon as PBD works on CPU — no Phase 7 dependency. CUDA→Polyscope copy is straightforward.
- Phase 9 items can be sprinkled in opportunistically.

---

## 3. Migration Strategy for Existing Code

The current codebase is the foundation — here’s how each existing file evolves:

| Existing File | Fate |
|---|---|
| `morphology.h` | **Keep as-is.** Core POD structs. Future: migrate `Vec3` to `Eigen::Vector3f`. |
| `genome.h / genome.cpp` | **Keep as-is.** Extend with cereal serialization in Phase 1/6. |
| `sim_state.h / sim_state.cpp` | **Keep as-is.** Core ECS-lite runtime state. |
| `pbd.h / pbd.cpp` | **Keep and extend.** Add Eigen sparse CTRNN path, graph coloring. |
| `tastyfish.h` | **Update includes** as new headers are created. |
| `CMakeLists.txt` | **Extend.** Add CUDA language for Phase 7. Consider bumping to C++20 minimum. |
| `tests/*` | **Extend.** Add new test files for each phase. Existing PBD/genome/sim_state tests remain. |

---

## 4. Research Items Summary

These are areas where I (or another agent) should do deeper investigation before or during implementation:

| # | Topic | Phase | Status |
|---|---|---|---|
| R1 | Original Golem genotype encoding details | 1 | ✅ Genome implemented. See RQ-1 for remaining comparison questions. |
| R2 | ~~EnTT vs custom ECS tradeoff~~ | 1 | **RESOLVED** — Custom "ECS-lite" with SoA arrays. |
| R3 | Mutation rate distributions from original Golem | 2 | Per-operator probabilities and noise magnitudes |
| R4 | Genome validity enforcement after structural mutations | 2 | Disconnected components, degenerate bars, etc. |
| R5 | ~~PBD solver iteration count~~ | 3 | **SUPERSEDED** by RQ-6 — implemented with configurable iterations, need benchmarking. |
| R6 | ~~Ground contact and friction model~~ | 3 | **SUPERSEDED** by RQ-7 — heuristic Coulomb model implemented, needs refinement. |
| R7 | ~~PBD damping strategies~~ | 3 | **SUPERSEDED** by RQ-8 — multiplicative damping implemented, need better model. |
| R8 | CTRNN numerical stability (Euler step size, parameter ranges) | 4 | Unbounded weights + large tau can cause divergence. Basic Euler CTRNN now in `pbd.cpp`. |
| R9 | Sensory input design (proprioception / exteroception) | 4 | **SUPERSEDED** by RQ-12 — minimal sensors implemented, need richer model. |
| R10 | ~~Tensor library for CTRNN~~ | 4 | **RESOLVED** — Using Eigen `SparseMatrix<float>` for CTRNN weight matrices. |
| R11 | Genome distance metric for speciation | 5 | NEAT compatibility distance vs. graph edit distance |
| R12 | Optimal population size per island | 5-6 | Morphological evolution needs large populations |
| R13 | PaGMO2 migration interval/rate defaults | 6 | Proven defaults for island model GA |
| R14 | ~~Graph coloring for PBD constraints on GPU~~ | 7 | **SUPERSEDED** by RQ-10 — need coloring for CPU parallel too. |
| R15 | ~~CUDA tensor interop~~ | 7 | **RESOLVED** — Use cuSPARSE or custom CUDA kernels for CTRNN on GPU. |
| R16 | ~~CUDA installation on target machine~~ | 7 | **RESOLVED** — CUDA 11.5 installed, RTX 3080 12 GB, driver 560.94 |
| R17 | ~~Vulkan bootstrap libraries~~ | 8 | **SUPERSEDED** — Using Polyscope (OpenGL) instead of Vulkan. |
| R18 | ~~CUDA-Vulkan interop~~ | 8 | **SUPERSEDED** — Polyscope uses OpenGL. CUDA→host→Polyscope copy for GPU PBD. Stretch goal: CUDA-OpenGL interop via `cudaGraphicsGLRegisterBuffer`. |
| R19 | SoA padding / alignment for SIMD (AVX-256/512) | ECS | Should `VertexArrays` be 32-byte aligned for `_mm256` intrinsics? |
| R20 | Batching strategy: one large SimState vs. per-island SimState | ECS/6 | One global SimState is simpler but MPI needs per-rank state. How to partition? |
| R21 | Hot/cold split for constraint arrays | ECS/3 | `stiffness` is read-only during PBD solve; split from `rest_length` (written by actuators) for better cache use? |
| R22 | Organism removal mid-simulation | ECS | Current design appends only. Do we need swap-and-pop removal? Or just mark dead + skip? |
| R23 | Scaling limits: max vertices/constraints in single SimState | ECS/3 | How many vertices can CPU PBD handle at 60Hz before we must batch or GPU? Need benchmarking. |

---

## 5. Definition of Done (per phase)

Each phase is **done** when:

1. All new headers/sources compile cleanly.
2. All new tests pass (`ctest --output-on-failure`).
3. Existing tests still pass (no regressions).
4. Code is documented (Doxygen-style `///` comments on public API).
5. A brief demo or benchmark can be run from the command line.

For the overall project, **v1.0** is reached when:
- A population of truss robots with evolved morphologies and CTRNNs can be simulated in PBD physics.
- Fitness (locomotion distance) increases over generations.
- The system runs on multiple MPI ranks with island migration.
- Results can be visualized (even if just a simple renderer).
