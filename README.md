# Neural Network Interatomic Potential for Ethanol

Training a neural network to learn how the atoms of an ethanol molecule interact — and then using it to **simulate how the molecule moves**, thousands of times faster than quantum chemistry.

![Ethanol simulated with my neural network](etanol_simulacion.gif)

## The idea

Simulating molecules accurately requires quantum mechanics (DFT), which is very slow. A machine-learned potential learns the **energy** of a molecule from its atomic positions, using reference quantum calculations. The **forces** are obtained exactly as the negative gradient of the energy with automatic differentiation:

$$\vec{F}_i = -\frac{\partial E}{\partial \vec{r}_i}$$

With those forces, the molecule can be moved in time with Newton's laws (Velocity Verlet).

## Data

[rMD17](https://figshare.com/articles/dataset/Revised_MD17_dataset_rMD17_/12672038) (Christensen & von Lilienfeld, 2020): 100,000 ethanol configurations with DFT energies and forces. Download it and place `rmd17_ethanol.npz` in the project folder.

## What I did

**Notebook 1 — Exploration and baselines** (`01_exploracion.ipynb`)
- Explored the data and verified Newton's third law (forces sum to zero).
- Explained the energy distribution with statistical mechanics (21 vibrational modes, equipartition).
- Estimated relative bond stiffness from vibration amplitudes (k_OH / k_CC ≈ 2.0).
- Compared baselines using inverse interatomic distances as input: linear, polynomial and Kernel Ridge Regression, plus a learning curve showing why kernels don't scale.

**Notebook 2 — Neural network and molecular dynamics** (`02_red_neuronal.ipynb`)
- MLP in PyTorch (36 → 128 → 128 → 1, SiLU) trained on energies **and** forces.
- Translation invariance built in: forces sum to zero by design.
- Molecular dynamics simulation (1 ps) using only the network's forces.

## Results (1,000 training molecules, 2,000 test molecules)

| Model | Energy MAE (kcal/mol) | Force MAE (kcal/mol/Å) |
|---|---|---|
| Linear regression | 2.91 | — |
| Polynomial (degree 2) | 0.99 | — |
| Kernel Ridge Regression | 0.73 | — |
| **Neural network (energy + forces)** | **0.13** | **0.70** |

- R² = 0.998 (energy) and 0.999 (forces).
- Training time: 30 s on a MacBook Air M5.
- **Energy conservation:** during the simulation the potential energy varied 15.78 kcal/mol, but the total energy only 0.093 kcal/mol (0.6%) — the network learned a physically consistent energy surface.

### Comparison with published models (rMD17 ethanol)

| Model | Energy (meV) | Forces (meV/Å) |
|---|---|---|
| **This work (MLP)** | 5.6 | 30.4 |
| GAP | 3.5 | 18.1 |
| ACE | 1.2 | 7.3 |
| NequIP | 0.4 | 2.8 |
| MACE | 0.4 | 2.1 |

My simple MLP is still ~14× behind state-of-the-art equivariant networks, which also use angular information. Understanding and closing that gap is the goal of my next project.

*Note: published results use the official rMD17 splits; this work used a random split.*

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

## Author

**Carlos García Barradas** — Data Science and Mathematics Engineering student, Tecnológico de Monterrey.
[LinkedIn](https://www.linkedin.com/in/carlosgarciabarradas)

