![LOGO](https://github.com/DeepWave-KAUST/4DIFWI-dev/blob/main/asset/logo.png)

Reproducible materials for **Implicit Time-Lapse FWI with Level Set Function** by Muhammad Iqbal Khatami, Wolfgang Heidrich, and Tariq Alkhalifah.

## Project Structure

This repository is organized as follows:

- :open_file_folder: **`4DIFWI/`**: Python library containing routines for Implicit Time-Lapse FWI with Level Set Function.
- :open_file_folder: **`asset/`**: Folder containing the project logo.
- :open_file_folder: **`data/`**: Folder containing the datasets and velocity models used in the numerical experiments.
- :open_file_folder: **`ckpt/`**: Folder containing the pretrained model checkpoints.
- :open_file_folder: **`results/`**: Folder for storing experimental results.
- :open_file_folder: **`notebooks/`**: Jupyter notebooks reproducing the experiments presented in the project report (see below for details).

## Notebooks

<!-- To reproduce the experiments, download the required datasets and model checkpoints from [this Google Drive folder](https://drive.google.com/drive/folders/1IFx6_UsQJosAHtBsws4Ubwl-gq5gJFSI?usp=sharing) and place them in their corresponding directories. -->

The following notebooks are provided:

- :orange_book: **1. `4DIFWI-Synthetic-Ideal.ipynb`**: Performs Implicit Time-Lapse FWI with Level Set Function under ideal conditions.
- :orange_book: **2. `4DIFWI-Synthetic-Randomnoise.ipynb`**: Performs Implicit Time-Lapse FWI with Level Set Function under random noise-contaminated conditions.
- :orange_book: **3. `4DIFWI-Synthetic-Seasonal variations.ipynb`**: Performs Implicit Time-Lapse FWI with Level Set Function in the presence of seasonal variations.
- :orange_book: **4. `4DIFWI-Field-Volve Application.ipynb`**: Applies Implicit Time-Lapse FWI with Level Set Function to the Volve field dataset.
- :orange_book: **5. `4DIFWI-Field-Sleipner Application.ipynb`**: Applies Implicit Time-Lapse FWI with Level Set Function to the Sleipner field dataset.

## Getting Started :space_invader: :robot:

To ensure reproducibility, we recommend using the provided `environment.yml` file to set up the Python environment.

First, run the installation script:

```bash
./install_env.sh
```

Next, activate the environment:

```bash
conda activate 4DIFWI
```

Then, install `tiny-cuda-nn` with PyTorch bindings:

```bash
pip install --no-build-isolation \
    "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
```

The installation may take some time. Once the process finishes and `Done!` appears in your terminal, the environment is ready.

**Disclaimer:** All experiments were conducted on a workstation equipped with an Intel(R) Xeon(R) CPU @ 2.10 GHz and a single NVIDIA Quadro RTX 8000 GPU. Different environment configurations may be required depending on the workstation and GPU hardware.
