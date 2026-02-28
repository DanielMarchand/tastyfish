8. Physics Engine and Rigid-Body Dynamics
Evolutionary robotics fundamentally relies on evaluating the morphological and physical fitness of simulated agents. Integrating a robust physics solver is a mandatory requirement for simulating interactions, collisions, and joint constraints at speeds necessary to process millions of evaluations.

8.1 The Reality Gap and Solver Stability
Simulators in Evolutionary Robotics (ER) are often viewed as a temporary necessity until experiments can be transitioned to physical hardware. However, transferring evolved behaviors to the real world frequently exposes the "reality gap," where behaviors that succeed in simulation completely fail in reality.

A primary contributor to this gap is the stability of the underlying physics solver. Because evolutionary algorithms function as aggressive optimizers, they frequently push simulators to their absolute mathematical limits. It is common in ER to observe simulated multi-body robots exploit solver "bugs" or instabilities—such as breaking joint constraints to make the robot's main body "explode" and travel at artificially high speeds. Therefore, selecting a physics engine that strictly enforces constraints without sacrificing execution speed is paramount.

8.2 Evaluating Open-Source Physics Engines
The C++ ecosystem provides several mature physics engines, but their architectural goals vary significantly:

Open Dynamics Engine (ODE): ODE features a highly stable, well-documented C API that has remained consistent for many years. However, it lacks modern advancements, such as a GPU-accelerated pipeline or Featherstone's solver for computing multi-body dynamics.

Bullet Physics: While Bullet incorporates modern physics concepts, its API has historically been subject to frequent changes, and it can suffer from a lack of comprehensive documentation.

DART (Dynamic Animation and Robotics Toolkit): DART is a modern physics library explicitly designed with robotics and animation in mind. It provides a modern C++11 API and operates faster than ODE in comparative ER experiments.

8.3 The DART Architecture and Eigen Integration
For the 'Tastyfish' project, DART represents the optimal choice for the physical simulation layer. Its superiority stems not just from its speed, but from its fundamental architectural alignment with the rest of the proposed software stack.

As established in Section 2, the framework prioritizes zero-copy data pipelines by standardizing on the Eigen linear algebra library. DART fulfills this requirement flawlessly because it is built natively on top of Eigen.

When evaluating a robotic morphology in DART, developers interact directly with Eigen objects:

Retrieving the generalized coordinate positions of all joints in a skeleton returns a stacked Eigen::VectorXd object.

Fetching the mass matrix of an articulated body returns a direct reference to an Eigen::MatrixXd.

Because DART computes forces, velocities, and positions using the exact same mathematical currency (Eigen::Vector3d, Eigen::Isometry3d, etc.) required by the neural network backend and the Polyscope visualization layer, it entirely eliminates the need for expensive memory reallocations or deep-copy transformations between subsystems. This tight, zero-overhead integration ensures that the evolutionary loop runs at maximum CPU throughput.