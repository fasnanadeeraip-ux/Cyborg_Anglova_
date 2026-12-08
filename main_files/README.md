# Anglova–CybORG: Adversarial Deep Reinforcement Learning

## Overview

This repository contains the implementation of an integrated cyber-physical simulation framework combining NATO Anglova Vignette 2 mobility traces with the CybORG cyber operations platform.

The framework models a 24-vehicle convoy as a 24-node tactical network distributed across three subnets. Red attackers and Blue defenders are trained simultaneously using Deep Q-Network (DQN) and Dueling Double Deep Q-Network (D3QN) algorithms.

## Algorithms

The experiments evaluate three algorithm configurations:

- D3QN–D3QN
- DQN–D3QN
- D3QN–DQN

## Experimental Setup

- 24 Red–Blue population configurations
- 400 episodes per configuration
- 28,800 training episodes in total
- Maximum episode length: 750 simulation steps

## Repository Structure

- `cyber_layer.py`: CybORG cyber environment integration
- `physical_layer.py`: Physical mobility and network connectivity
- `rl_agent.py`: Reinforcement learning agents
- `rl_trainer.py`: Agent training
- `attack_fsm.py`: Attack behaviour
- `reward_calculator.py`: Reward calculation
- `obs_builder.py`: Observation construction
- `scenario_gen.py`: Scenario generation
- `scenarios/`: CybORG scenario configuration
- `data/`: Anglova mobility and network data

## Installation

Installation instructions and required dependencies are provided in `requirements.txt`.

## Reproducibility

Instructions for running the experiments and generating the figures will be provided here.

## Citation

If you use this repository in academic work, please cite the associated research paper.
