# Symbolic GP for Constrained CartPole Control

This project explores the use of symbolic genetic programming (GP) for synthesizing controllers for a nonlinear CartPole system under actuator and track constraints.

The controller is represented as a symbolic expression

u = f(x, x_dot, theta, theta_dot)

and evaluated in simulation with bounded control input and limited track length.

---

## Overview

The goal of this project is to investigate whether symbolic GP can discover interpretable feedback controllers that stabilize the CartPole system under realistic constraints.

Unlike standard setups, this implementation explicitly enforces:

- actuator limits
- track boundaries
- nonlinear system dynamics

---

## Method

- Tree-based genetic programming (GP)
- Symbolic controller representation
- Simulation-based fitness evaluation
- Parameter optimization for numeric constants
- Evaluation across multiple initial conditions

---

## Example Behavior

### System Trajectory

<p align="">
  <img src="images/trajectory.png" width="1200">
</p>

The plot shows a representative rollout from an initial condition in the small-angle regime.

- The pole is actively stabilized from an initial deviation
- The cart moves to compensate and returns toward the origin
- The system remains bounded throughout the trajectory

The behavior is physically plausible and resembles a feedback stabilization strategy, but exhibits underdamped dynamics.

---

### Simulation Snapshots

<p align="">
  <img src="images/simulation_run.png" width="1200">
</p>

Time snapshots illustrate how the controller stabilizes the system:

- The cart moves away from the origin to counteract the pole angle
- Energy is redistributed through coordinated cart motion
- The system is gradually brought back toward equilibrium

This highlights that the controller is not passive, but actively stabilizes the system using meaningful control actions.

---

## Results

The learned controllers exhibit consistent stabilization behavior in the local regime.

- The system remains bounded under control
- Track constraints are respected in typical scenarios
- Controllers show interpretable structure, often resembling linear feedback

However, the approach does not reliably achieve strict settling under tight tolerance criteria.

- Residual oscillations remain
- Convergence to the exact equilibrium is not consistently observed
- Performance degrades for larger initial angles

---

## Interpretation

The results indicate that symbolic GP is capable of discovering stabilizing control structures, but struggles to produce sufficiently damped behavior under constrained and computationally limited conditions.

The dominant failure mode is insufficient settling rather than immediate instability.

---

## Limitations

This project should be interpreted as a feasibility study rather than a high-performance control solution.

Key challenges include:

- expensive simulation-based optimization
- joint search over structure and parameters
- sensitivity to constraints and evaluation criteria

---

## Future Work

Potential directions for improvement include:

- curriculum-based training
- surrogate models for faster evaluation
- hybrid symbolic + gradient-based optimization
- improved fitness shaping for damping behavior

---

## Summary

This project demonstrates that symbolic GP can synthesize stabilizing controllers for a constrained CartPole system.

While the learned controllers produce physically meaningful and stable behavior, achieving precise and robust settling remains challenging under realistic constraints.