# Anglova–CybORG: Adversarial Deep Reinforcement Learning

## Overview

This repository contains the source code and experimental materials for an integrated cyber-physical simulation framework combining NATO Anglova Vignette 2 mobility traces with the Cyber Operations Research Gym (CybORG) platform.

The framework maps 24 convoy vehicles to a 24-node tactical network distributed across three subnets. Physical proximity governs the execution of cyber actions. Red attackers and Blue defenders are modelled as reinforcement learning agents.

## Algorithms

The study evaluates three adversarial self-play configurations:

- **D3QN–D3QN:** Red D3QN, Blue D3QN.
- **DQN–D3QN:** Red DQN, Blue D3QN.
- **D3QN–DQN:** Red D3QN, Blue DQN.

The configuration names follow the order Red–Blue. DQN uses uniform experience replay, whereas D3QN combines Double DQN, a duelling architecture, and Prioritised Experience Replay (PER).

A separate scripted-Red baseline is also available in the experimental code: the Red team follows a finite-state-machine (FSM) policy while the Blue team learns using DQN or D3QN. This baseline is distinct from the three self-play configurations.

## Experimental Setup

The main self-play evaluation uses:

- 24 valid Red–Blue population configurations.
- 400 training episodes per configuration.
- 750 maximum simulation steps per episode.
- 72 configurations across the three algorithm combinations.
- 28,800 training episodes in total for the seed-42 experiments.

A second seed (123) was evaluated for a matched subset of 63 configurations. These results are provided separately and should be treated as a preliminary sensitivity analysis.

The 16-Red/16-Blue configuration was excluded because the combined population exceeds the 24-node network.

## Repository Structure

- `main.py`: Main simulation and training entry point.
- `cyber_layer.py`: CybORG cyber environment integration.
- `physical_layer.py`: Physical mobility and network connectivity.
- `rl_agent.py`: Reinforcement learning agent implementations.
- `rl_trainer.py`: Training and learning procedures.
- `attack_fsm.py`: Scripted attack behaviour.
- `reward_calculator.py`: Reward calculation.
- `obs_builder.py`: Observation construction.
- `scenario_gen.py`: Scenario generation.
- `rng_compat.py`: Random-number generator compatibility.
- `scenarios/`: Scenario configurations for the evaluated population combinations.
- `data/`: Mobility and network configuration data.
- `analysis/`: Scripts for analysing results and generating figures.
- `results/seed42/`: Training results for the 72 seed-42 configurations.
- `results/seed123/`: Training results for the 63 matched seed-123 configurations.
- `run_all_combos.py`: Launcher for the three self-play experiment configurations.

## Installation

Create and activate a Python environment, then install the dependencies:

```bash
conda create -n anglova_cyborg python=3.10
conda activate anglova_cyborg
pip install -r requirements.txt
```

CybORG must also be installed and accessible to Python. If it is installed in a separate directory, set the `CYBORG_ROOT` environment variable to that directory before running the experiments.

## Running Experiments

The self-play launcher runs the three Red–Blue algorithm configurations across the valid population combinations. For example:

```bash
python run_all_combos.py --episodes 400 --steps 750 --seed 42
```

The launcher supports options for the number of workers, training episodes, simulation steps, and random seed. Run:

```bash
python run_all_combos.py --help
```

to see the available options.

**Note:** The launcher creates new experiment output directories. It is not a resume mechanism for partially completed experiments.

## Results and Figure Generation

The `results/` directory contains the saved `training_data.json` files for the reported experiments.

The scripts in `analysis/` provide analysis and plotting utilities. Run an individual script from the repository root using Python. Check its input and output paths before execution, as some scripts may require adjustment for a different directory layout.

## Citation

If you use this repository in academic work, please cite the associated paper:

*Adversarial Deep Reinforcement Learning for Cyber Operations in Military Tactical Networks: An Anglova–CybORG Simulation Study.*

The publication details and DOI will be added when available.
