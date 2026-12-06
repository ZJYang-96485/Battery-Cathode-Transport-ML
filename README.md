# Battery Cathode Transport ML

A small, reproducible data-to-model snapshot of Checkpoint 22N. Predict DFT sampled-profile energy ranges for specified Li migration paths using XGBoost, Gaussian processes, and a physics-informed neural readout over frozen bulk-MPT embeddings.

## Contents and scientific scope

- 1,681 profiles, exact 826 coordinate / 594 host-component grouping and locked outer/inner splits.
- 27 physical descriptors plus optional exact-paired BVSE information; cached 1,024-dimensional endpoint embeddings.
- Inherited nested grouped training, one saved GP/XGBoost model and three saved neural seeds.
- CUDA diagnostics, saved-model inference, reference scores, figures, citations and checksums.

The target is max(sampled energy) − min(sampled energy), in eV. It is not a converged directional NEB barrier or experimental conductivity. This population contains broad Li solids, not 1,681 verified cathodes. Independent-source, structural-family and Li-to-Na generalization remain unproven.

## Install and verify

Use Python 3.12. Install PyTorch for your machine using the [official selector](https://pytorch.org/get-started/locally/), then:

~~~bash
python -m venv .venv
source .venv/bin/activate
# Install a matching PyTorch wheel inside this environment first.
python -m pip install -r requirements.txt
python verify_package.py --device cpu
python predict.py --family AIGINN --device cpu
~~~

On Windows, activate .venv with the appropriate Windows command; the Python entry points are portable. Do not copy the Mac virtual environment. environment-reference.json records actual export/CPU-inference versions; the PyTorch CUDA wheel and NVIDIA driver must be qualified separately.

## Connect the GPU

On the actual GPU machine, in the chosen Python environment:

~~~bash
python check_cuda.py --smoke --output cuda_diagnostics.json
python verify_package.py --device cuda
python predict.py --family AIGINN --device cuda
~~~

Return cuda_diagnostics.json for review. The diagnostic records the actual device, compute capability, driver, PyTorch CUDA runtime, compiled architectures and a small forward/backward tensor test. There is no silent CPU fallback. It does not train a model, install software, configure WSL or run physical simulations.

The reported RTX 5080 has compute capability 12.0 ([NVIDIA](https://developer.nvidia.com/cuda/gpus)). Use a wheel supporting that architecture; the archived Torch 2.2.1/DGL 1.1.3 CPU setup is not a qualified GPU environment. See the [PyTorch Blackwell announcement](https://pytorch.org/blog/pytorch-2-7/) and current installer rather than assuming an older CUDA build works.

This GPU path trains/infers the neural readout over cached representations. Full ALIGNN backbone GPU training and fresh graph-embedding generation remain separate dependency/architecture qualification tasks. The small readout may not benefit much from GPU acceleration; the larger future backbone work is the main acceleration opportunity.

## Reproduce a grouped experiment

Training is explicit; verification never calls fitting:

~~~bash
python run_cv.py --family AIGINN --scheme host_chemistry --fold 0 --block BVSE --device cuda
python run_cv.py --family GP --scheme host_chemistry --fold 0 --block BVSE --device cpu
python run_cv.py --family XGBoost --scheme host_chemistry --fold 0 --block BVSE --device cpu
~~~

Repeat folds 0, 1 and 2 for a complete outer evaluation. Use --block full for the descriptor-only input contract (the neural model still includes cached graph features). Configurations, architecture, group weighting and inner selection are inherited from 22N; device placement is explicitly adapted. All tuning posteriors/weights from new runs remain in ignored runs/ for local review, keeping the repository small. Existing run directories are never overwritten. GPU numerics can affect seed/selection outcomes; bitwise CPU/GPU equivalence is not claimed.

## Reference result and limitations

Held-out-host group MAE with BVSE: median 0.508 eV, XGBoost 0.263, GP 0.249, AIGINN 0.247 and fixed equal average 0.242. AIGINN versus GP and the gain over the prior 0.244 neural result are statistically unresolved. reference/ contains original numerical comparisons; pretrained/ contains all-data deployment states, whose seen-record inference is not a validation score.

Reproduction here begins from the included qualified descriptor/embedding tables. Raw DFT generation, historical source acquisition, full graph encoding, every old trial and physical multiscale simulations are intentionally outside this snapshot. Exact source hashes and the immutable research-archive commit are recorded in source_provenance.json. See DATA_CARD.md and REFERENCES.md.

Optional Materials Project access: install requirements-mp.txt, copy .env.example to .env, and explicitly use materials_project.client(). Never commit API keys. MP electrode voltage/capacity/stability are material-selection context, not transport labels.
