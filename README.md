# CoupledFlow

Official implementation of [**"CoupledFlow: One-Step Neural Operators for Coupled Multi-Physics PDEs"**](https://openreview.net/forum?id=6eIWOGXqT1), accepted at **NeurIPS 2026**.

CoupledFlow is a one-step neural operator framework for coupled partial differential equations (PDEs). It jointly learns the dynamics of interacting physical processes while avoiding iterative rollout. The implementation supports two process variables and general multi-process systems, with a vector-valued Gaussian-process coupling strategy (DICE) and standard linear-flow variants.

<p align="center">
  <img src="CoupledFlow.png" alt="CoupledFlow overall framework" width="900">
</p>

## Key Features

- One-step prediction of coupled PDE solutions
- Separate process-specific neural operators with coupled inputs
- Vector-valued Gaussian-process interpolation and DICE sampling
- Mean-flow training with global and local objectives
- 1-D and 2-D coupled PDE benchmarks
- Reusable scripts for single-GPU and SLURM training
- PyTorch implementations of representative neural operator baselines

## Benchmarks

The repository includes data generators and training/evaluation code for the following systems:

| System | Processes | Domain | Data generator |
|---|---:|---|---|
| Gray-Scott (GS) | 2 | 2-D reaction-diffusion | `gs` |
| Lotka-Volterra (LV) | 2 | 1-D predator-prey | `lv` |
| Belousov-Zhabotinsky (BZ) | 3 | 1-D reaction-diffusion | `bz` |
| Multiphase Flow (MPF) | 2 | 2-D oil-water flow | `mpf` |
| Thermal-Hydro-Mechanical (THM) | 5 | 2-D coupled thermo-hydro-mechanical system | `thm` |
| Navier-Stokes 2-D (NS2D) | 2 | 2-D incompressible flow | `convert_ns2d.py` |

Datasets can be generated with 512 or 1024 training trajectories. The default split uses 512 or 1024 training trajectories, 100 validation trajectories, and 200 test trajectories.

## Setup

Create the environment for the main CoupledFlow implementation:

```bash
conda env create -f environment.yml
conda activate pdemeanflow
```

Create a separate environment for baseline experiments:

```bash
conda env create -f baselines/baseline.yaml
conda activate pde_baselines
```

## Data Generation

Run data generation from the repository root. Datasets are saved as `.pt` tensors under the selected output directory.

```bash
python data_generator/gen_data.py --system gs  --n_samples 512 --output_dir ./datasets
python data_generator/gen_data.py --system lv  --n_samples 512 --output_dir ./datasets
python data_generator/gen_data.py --system bz  --n_samples 512 --output_dir ./datasets
python data_generator/gen_data.py --system mpf --n_samples 512 --output_dir ./datasets
python data_generator/gen_data.py --system thm --n_samples 512 --output_dir ./datasets
```

Example for 1024 training trajectories:

```bash
python data_generator/gen_data.py --system gs --n_samples 1024 --output_dir ./datasets --workers 8
```

Run `python data_generator/gen_data.py --help` for all options.

## CoupledFlow Training

The Gray-Scott example below trains the 2-process GP-coupled model on a 64x64 grid.

```bash
cd meanflow

torchrun --standalone --nproc_per_node=1 --master_port=12345 train_coupled.py \
    --dataset=grayscott \
    --data_path=<path>/gs_512.pt \
    --output_dir=<output_dir> \
    --train_ratio=0.6305 --val_ratio=0.1232 \
    --arch=unet \
    --batch_size=32 --lr=0.0006 --epochs=500 --warmup_epochs=100 \
    --eval_frequency=10 \
    --tr_sampler=v1 \
    --P_mean_t=-0.6 --P_std_t=1.6 --P_mean_r=-4.0 --P_std_r=1.6 \
    --ratio=0.75 --norm_p=0.75 --norm_eps=1e-3 \
    --dropout=0.2 --ema_decay=0.9999 --ema_decays 0.99995 0.9996 \
    --use_gp --dice_prob=0.5 --gp_log_length_scale=0.0 \
    --num_workers=4 --pin_mem --auto_resume
```

For the local quick-test script:

```bash
cd meanflow
bash scripts/grayscott_gp.sh
```

For SLURM:

```bash
cd meanflow
sbatch slurm/gs_gp_512.slurm
```

Additional prepared jobs are available in `meanflow/slurm/` for 512/1024 training trajectories and for GS, LV, BZ, MPF, THM, NS2D, and related ablations.

Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for GPU runs when needed. SLURM scripts explicitly handle distributed environment variables where applicable.

## Baseline Training

Run the baseline experiments from `baselines/`. The repository includes FNO, UFNO, DeepONet, Transolver, CMWNO, Compol, and Diffusion-PDE implementations.

```bash
cd baselines

python train_baseline.py \
    --model fno2d \
    --dataset grayscott \
    --data_path <path>/gs_512.pt \
    --output_dir <output_dir> \
    --n_proc 2 \
    --modes 12 --width 64 --n_layers 4 --padding 9 \
    --train_ratio 0.6305 --val_ratio 0.1232 \
    --batch_size 32 --epochs 500 --warmup_epochs 50 \
    --lr 1e-3 --eval_frequency 20 --auto_resume
```

Prepared Gray-Scott scripts and SLURM jobs are available in `baselines/scripts/` and `baselines/slurm/`.

## Evaluation

Evaluate a CoupledFlow checkpoint from `meanflow/`:

```bash
python eval_coupled.py \
    --dataset=grayscott \
    --data_path=<path>/gs_512.pt \
    --output_dir=<checkpoint_dir> \
    --train_ratio=0.6305 --val_ratio=0.1232
```

Evaluation reports relative L2 error for each physical process and the average across processes.

## Additional Utilities

- `meanflow/compute_lipschitz_bound.py` estimates Lipschitz-related bounds for coupled models.
- `rollout/` contains rollout evaluation, prediction saving, and qualitative plotting utilities.
- `meanflow/slurm/` and `baselines/slurm/` provide reproducible cluster configurations.

## Repository Structure

```text
meanflow/                 # CoupledFlow training and evaluation
  train_coupled.py
  train_bz.py
  train_ns2d.py
  train_thm.py
  eval_coupled.py
  models/                 # CoupledFlow, GP coupling, UNet, EMA
  training/               # Training loops and distributed utilities
  data_loaders/
  scripts/
  slurm/

baselines/                # Neural operator and diffusion baselines
  train_baseline.py
  train_naive_flow.py
  train_diffusion_pde.py
  models/
  scripts/
  slurm/

data_generator/           # Dataset generators and dataset conversion utilities
rollout/                  # Rollout evaluation and visualization
```

## Citation

```bibtex
@inproceedings{
tran2026coupledflow,
title={CoupledFlow: One-Step Neural Operators for Coupled Multi-Physics {PDE}s},
author={T. Khiem Tran and Long Minh Bui and Phi Le Nguyen and Mrinal K Sen and Sanjay Srinivasan and Trong Nghia Hoang and Jana Doppa},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=6eIWOGXqT1}
}
```

## Paper

- [OpenReview discussion and paper page](https://openreview.net/forum?id=6eIWOGXqT1)

## License

This project is released under the [MIT License](LICENSE).
