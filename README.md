# Improving Covalent and Non-Covalent Molecule Generation via Reinforcement Learning with Functional Fragments

## Abstract

Small-molecule drugs play a critical role in cancer therapy by selectively targeting key signaling pathways that drive tumor growth. While deep learning models have advanced drug discovery, there remains a lack of generative frameworks for de novo covalent molecule design using a fragment-based approach. To address this, we propose **MOFF (MOlecule generation with Functional Fragments)**, a reinforcement learning framework for molecule generation. MOFF is specifically designed to generate both covalent and non-covalent compounds based on functional fragments. The model leverages docking scores as reward function and is trained using the Soft Actor-Critic algorithm. We evaluate MOFF through case studies targeting Bruton's tyrosine kinase (BTK) and the epidermal growth factor receptor (EGFR), demonstrating that MOFF can generate ligand-like molecules with favorable docking scores and drug-like properties, compared to baseline models and ChEMBL compounds. As a computational validation, molecular dynamics (MD) simulations were conducted on selected top-scoring molecules to assess potential binding stability. These results highlight MOFF as a flexible and extensible framework for fragment-based molecule generation, with the potential to support downstream applications.

---

## Updates / Changelog

### v1.0-jcim2025

The annotated tag `v1.0-jcim2025` identifies the original code for the JCIM 2025 paper at commit `84dd8c2`. Use this snapshot to inspect the implementation behind the published tables.

### Current development version

- Fixed GCN neighborhood aggregation, fragment sampling, action masking by step, SAC entropy and Munchausen targets, Polyak averaging, and checkpoint initialization.
- Aligned replay entries with delayed docking rewards. Episodes now end on the last fragment addition or when no attachment sites remain.
- Fixed placeholder handling, covalent addition sites, single-molecule scoring, GPU selection, and selection of the lowest binding energy across all AutoDock-GPU runs.
- Removed three duplicate fragment entries. For checkpoints from the paper with the bundled libraries, `--load=1` preserves the original critic dimensions and maps each retained motif to its first original column.

**Results from new runs may differ from the published tables**, even with the same seed and command line.

With `--lipinski_rew=1`, the reward is `10 × sigmoid(z(DS)) × QED × sigmoid(-z(SA))`. DS is the negated docking energy. Standardization uses the warm-up scores and a unit scale for constant scores. Failed docking results keep a zero reward. Both example scripts leave this option disabled.

## Environment Setup

Install required dependencies using the provided `environment.yml` file:

```bash
conda env create -f environment.yml
conda activate moff
```
This project also requires AutoDock-GPU for docking. Follow the [AutoDock-GPU installation guide](https://github.com/ccsb-scripps/AutoDock-GPU/wiki/Guideline-for-users) to compile it. Once built, add the binary to the `./bin` directory.

The example scripts expect `./bin/autodock_gpu_64wi` and a Meeko `mk_prepare_ligand.py` executable on `PATH`. The `--gpu_id` option indexes the devices visible to PyTorch. The optional SA score uses `gym_molecule/envs/fpscores.pkl.gz` if present and otherwise reads RDKit's `Contrib/SA_Score/fpscores.pkl.gz`.

## Running Molecular Generation
We provide two example shell scripts for covalent and non-covalent molecule generation using reinforcement learning guided by docking scores.

### Covalent Molecule Generation (Target: BTK):
Save as `run_cov.sh`:
```bash
export PATH="bin:$PATH"  # for docking use

CUDA_LAUNCH_BLOCKING=1 python3 run_rl.py \
    --name='c1_3267' \
    --load=0 --train=1 --has_feature=1 \
    --name_full_load='' \
    --min_action=1 --max_action=4 \
    --gnn_aggregate='sum' --gnn_type='GCN'\
    --seed=3267 --intr_rew=0 --intr_rew_ratio=5e-1  \
    --update_after=3000 --start_steps=4000 --update_every=256 --init_alpha=1. \
    --is_covalent=1 --lipinski_rew=0 \
    --desc='ecfp' \
    --rl_model='sac' \
    --active_learning='moff' \
    --gpu_id=0 --emb_size=96 --tau=.1 --batch_size=256 --target_entropy=0.1 \
    --munchausen=1 --alpha_min=0.1 --init_alpha_lr=5e-4 \
    --step_list 0 3 1 2 \
    --receptor_pdb='gym_molecule/maps_file/5p9j/5p9j.pdb' \
    --covlent_amino_acid='A:CYS:481' \
    --receptor_maps='gym_molecule/maps_file/5p9j/5p9j_rigid.maps.fld'
```

### Non-Covalent Molecule Generation (Target: BTK)
Save as `run_noncov.sh`:
```bash
export PATH="bin:$PATH"  # for docking use

CUDA_LAUNCH_BLOCKING=1 python3 run_rl.py \
    --name='n1_8848' \
    --load=0 --train=1 --has_feature=1 \
    --name_full_load='' \
    --min_action=1 --max_action=4 \
    --gnn_aggregate='sum' --gnn_type='GCN'\
    --seed=8848 --intr_rew=0 --intr_rew_ratio=5e-1  \
    --update_after=3000 --start_steps=4000 --update_every=256 --init_alpha=1. \
    --is_covalent=0 --lipinski_rew=0 \
    --desc='ecfp' \
    --rl_model='sac' \
    --active_learning='moff' \
    --gpu_id=0 --emb_size=96 --tau=.1 --batch_size=256 --target_entropy=0.1 \
    --munchausen=1 --alpha_min=0.1 --init_alpha_lr=5e-4 \
    --step_list 0 2 1 2 \
    --receptor_maps='gym_molecule/maps_file/6e4f/6e4f_protein.maps.fld'
```
### Run with EGFR Target
covalent:
```
--receptor_pdb='gym_molecule/maps_file/2j5f_cov/2j5f_protein.pdb' \
--covlent_amino_acid='A:CYS:797' \
--receptor_maps='gym_molecule/maps_file/2j5f_cov/2j5f_protein_rigid.maps.fld'
```
non-covalent:
```
--receptor_maps='gym_molecule/maps_file/2j5f/2j5f_protein.maps.fld'
```


## Extendibility
Fragments used to build molecules are stored in:
```
./gym_molecule/dataset/*.txt
```
Each text file corresponds to a functional group type (e.g., warhead, linker, etc.).

For covalent docking, MOFF models cysteine addition to C=C bonds. It places sulfur on the β-carbon of alkenes conjugated to a carbonyl or sulfonyl group. For other alkenes, it prefers a terminal carbon and falls back to input order for internal double bonds. This fallback is a modeling heuristic. The product retains the `[CH-2]C` tether used for docking. Warheads without a supported C=C bond, including the alkyne and nitrile entries in `warhead.txt`, are skipped with a warning.

You can change the build logic using:

```
--step_list 0 2 1 2
```

This represents the order in which fragment types are assembled during molecule generation. The numbers correspond to indices of your custom fragment categories.


Extend to **new protein receptors**:

1. Prepare your receptor .pdb and generate docking .maps.fld files.

2. Follow AutoDock-Vina or AutoDock-GPU documentation:

    * [Basic docking](https://autodock-vina.readthedocs.io/en/latest/docking_basic.html)

    * [Covalent docking](https://autodock-vina.readthedocs.io/en/latest/docking_flexible.html)

3. Replace `--receptor_maps`, and optionally `--receptor_pdb`, `--covlent_amino_acid` in the script.

## Acknowledgements

We thank the authors and maintainers of **FREED** and **GCPN** for their open-source work on molecular generation and reinforcement learning. MOFF uses **RDKit** for cheminformatics, **Meeko** for ligand preparation and covalent tethering, and **AutoDock-GPU** for docking.

## License

MOFF's original code is available under the [MIT License](LICENSE). Third-party code and tools retain their respective licenses and copyright notices.
