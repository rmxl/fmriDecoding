# Le Petit Prince fMRI Decoding (Project B3)

This repository contains the codebase, experiments, and evaluations for mapping fMRI brain activity back to natural language using the *Le Petit Prince* dataset (ds003643).

## Table of Contents
1. [Installation & Setup](#installation--setup)
2. [Data Downloading](#data-downloading)
3. [Folder Structure](#folder-structure)
4. [Running the Pipeline](#running-the-pipeline)
   - [1. Preprocessing](#1-preprocessing)
   - [2. Model Execution (SI Baseline, IT, LoRA)](#2-model-execution)
   - [3. Noise Ceiling Calculation](#3-noise-ceiling-calculation)
5. [Configuration](#configuration)
6. [Scalability Plan (Adding More Subjects)](#scalability-plan-adding-more-subjects)
7. [Individual Contributions](#individual-contributions)

---

## Installation & Setup

We have modularized our project so that preprocessing, data loading, metrics, and models share common configurations. Ensure you run the pipeline through this standard environment.

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd Team-7
   ```

2. **Create a virtual environment:**
   ```bash
   conda create -n lpp-fmri python=3.12
   conda activate lpp-fmri
   ```
   *(Note: You can use Python 3.10-3.12. In the setup, `python3 -m venv` is also fully supported).*

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Data Downloading

This project uses the open-access **Le Petit Prince (ds003643)** fMRI and stimuli language dataset from OpenNeuro.
- **Link:** [OpenNeuro ds003643](https://openneuro.org/datasets/ds003643/versions/1.0.2)

After downloading the BIDS-formatted dataset, ensure the derivatives (ME-ICA) and annotation folders are present. We only need the pre-denoised derivatives, as downloading raw data is unnecessary.

---

## Folder Structure

The repository is extensively modularized:
```text
Team-7-main/
├── config/              # Centralized PipelineConfig class (params, models, paths)
├── data/                # Dataset loaders and fMRI ↔ text block segmenter
├── embeddings/          # LLM embedding extraction (from specific layers)
├── evaluation/          # Metrics (top-k acc, MRR, InfoNCE) and Noise Ceiling logic
├── models/              # LLM loaders, LoRA wrappers, and MLP/Ridge decoders
├── papers/              # Relevant literature and references
├── preprocessing/       # Notebook and scripts for fMRI masking, signal cleaning
├── results/             # Output directories grouped by model (llada, llama, qwen)
├── training/            # Core experiment loops (train_baseline.py, train_lora.py)
├── utils/               # Logging, formatting helpers, plotting
├── main.py              # Single robust entry point for all ML experiments
├── requirements.txt     # Python dependencies
└── README.md            # You are here
```

---

## Running the Pipeline

All ML scripts have been integrated into a single unified entry point `main.py` enabling straightforward execution of different variants (SI, IT, LoRA) against any HF model.

### 1. Preprocessing
We do not re-run raw low-level preprocessing. Since the open-access dataset applies ME-ICA automatically, we instead focus on generating valid feature arrays (data engineering).
- Use `preprocessing/preprocessing.ipynb` to apply proper gray-matter masking, signal alignment, and temporal block splitting.
- Review `preprocessing/PREPROCESSING_README.md` for our philosophy on avoiding repetitive processing.

### 2. Model Execution

The pipeline is triggered using the `main.py` script. By default, it runs the **Shared + Language-Specific (SI)** baseline.

**Run Baseline (SI - Frozen Model):**
```bash
python main.py --model GSAI-ML/LLaDA-8B-Base --out_dir results/llada
```

**Run LoRA Fine-tuned Extraction:**
```bash
python main.py --lora --model GSAI-ML/LLaDA-8B-Base --out_dir results/llada/LoRA
```

**Run Instruction Tuning (IT):**
```bash
python main.py --it --model qwen/Qwen-7B --out_dir results/llada/IT
```

**For other models** (e.g., Llama / Qwen):
Simply change the `--model` argument.
```bash
# Example for LLaMA implementation
python main.py --lora --model meta-llama/Llama-2-7b-hf --out_dir results/llama/LoRA

# Example for Qwen implementation
python main.py --lora --model qwen/Qwen-7B --out_dir results/qwen/LoRA
```

### 3. Noise Ceiling Calculation
By default, true upper bound metric (Noise Ceiling) is **automatically computed** via Inter-Subject Correlation (ISC) logic found in `evaluation/noise_ceiling.py` and output alongside regular validation metrics.

If you wish to skip it (to save runtime overhead):
```bash
python main.py --no_noise_ceiling
```

---

## Configuration

We use an explicit python-based configuration pipeline located in `config/config.py` to ensure high reproducibility and centralization.
Within `PipelineConfig`, you can tweak:
- `embed_layer` (which intermediate LLM depth layer to use)
- `decoder_type` (Ridge regressors vs Deep MLPs)
- LoRA Parameters (`lora_r`, `lora_alpha`, dropout, etc.)
- Batch sizing, epochs, pooling strategies, and standard subjects list.

---

## Scalability Plan (Adding More Subjects)

The pipeline is engineered to seamlessly scale to many more participants inherently via a smart auto-discovery pattern encoded inside `config.py`. 

**Steps for Scaling:**
1. **Download New Data:** Drop the new subject's preprocessed BIDS derivatives (e.g., `sub-EN060`) into the dataset `data_root` directory.
2. **Preprocess:** Run `preprocessing/preprocessing.ipynb` strictly on the new subjects to apply our standard mask and segment the features.
3. **Auto-Discovery Execution:** Use the `--auto_discover` flag on `main.py`.
   ```bash
   python main.py --auto_discover
   ```
   **How it works under the hood:** The system parses the data directory for `sub-[A-Z]{2}\d+` matching folds, automatically allocates them to specific languages (EN, FR, CN, etc.), and dynamically updates the cross-language transfer mechanisms, Shared/Language-Specific partitioners, and the training loop without writing an extra line of code.

--- 

## Drive links for Model Weights and Adapters

We provide the pre-trained LoRA and Instruction Tuning (IT) adapters, as well as necessary running scripts, for reproducibility. You can download them from the following Google Drive links:

### 1. Qwen
- **LoRA Adapters:** [Download Here](https://drive.google.com/drive/folders/1rtf1Xvp_ODLVJQ6qzxYx_mpx9C0LL2Ni?usp=sharing)
- **IT Adapters:** [Download Here](https://drive.google.com/drive/folders/1VqU_Mp4MJXsThkWXwVPHJshBQaDwNtJ-?usp=sharing)

### 2. Llama
- **Adapters:** [Download Here](https://drive.google.com/drive/folders/1b7c1FH2Kvz1vzb0GF7D3WXser_Q7xZGQ?usp=sharing)

### 3. LLaDA
- **Adapters & Scripts:** [Download Here](https://drive.google.com/drive/folders/18ljBL2bn5WYnKN6ytygp_ILQNqcTKfV-?usp=sharing) *(includes the script to run it as well)*
