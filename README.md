<div align="center">

<img src="./assets/banner.svg" alt="Stellar Wasp: an eclipsing binary orbiting while its light curve is traced" width="100%" />

<br/>

**Predict the class of a periodic variable star from its catalogue parameters.**<br/>
A hierarchy of three gradient boosting classifiers, trained on SuperWASP / VeSPA data and served through a Flask app.

<sub>Non-commercial research project &nbsp;·&nbsp; Python &nbsp;·&nbsp; scikit-learn &nbsp;·&nbsp; Flask</sub>

</div>

<br/>

## Contents

[Overview](#overview) · [The four classes](#the-four-classes) · [How it works](#how-it-works) · [Results](#results) · [Run it locally](#run-it-locally) · [Using the web app](#using-the-web-app) · [Project structure](#project-structure) · [Known limitations](#known-limitations) · [Documentation](#documentation) · [Credits](#credits)

<br/>

## Overview

The Wide Angle Search for Planets (WASP) recorded about 31 million light curves between 2004 and 2013. Since 2018 volunteers on Zooniverse have classified the folded light curves of periodic candidates by eye, and the results are published through **VeSPA**, the SuperWASP Variable Star Photometry Archive.

Stellar Wasp asks a simple question: **can the class be predicted from the catalogue numbers alone?** It merges six VeSPA exports (2021 to 2025), engineers physically motivated features from period, brightness, amplitude and sky position, and assigns each source to one of four classes.

| Exports merged | Classes | Models | Split | Seed |
| :---: | :---: | :---: | :---: | :---: |
| **6** (2021 to 2025) | **4** | **3** boosted classifiers | **70 / 30** | **42** |

<br/>

## The four classes

<img src="./assets/classes.svg" alt="The four classes, each with a schematic star and light curve" width="100%" />

<sub>Schematic illustrations with idealised light curves, not observed data. A dot traces each curve as the star moves.</sub>

<br/>

## How it works

<img src="./assets/pipeline.svg" alt="Pipeline from VeSPA exports to a Flask prediction" width="100%" />

**1. Data.** Records are kept only if they are EA/EB, EW, Pulsator or Rotator **and** have at least 3 volunteer classifications. Infinite and missing values are dropped, and the first record of each identifier is kept.

**2. Features.** Period (log, frequency, half and double harmonics), brightness (log magnitudes, magnitude range, mean offset, flux ratio `10^(0.4A)`), period with amplitude (`ln(1+P)·A`, `A/P`) and position (galactic longitude and latitude computed from RA and Dec, with `|b|`, `sin l`, `cos l`).

**3. Preprocessing.** Each stage fits its own `ColumnTransformer` on training data only: median imputation and robust (IQR) scaling for numbers, ordinal encoding for text.

**4. Models.** Every stage is a `HistGradientBoostingClassifier` (`learning_rate=0.05`, `max_iter=200`, `max_depth=8`, `min_samples_leaf=20`, `random_state=42`).

**5. Hierarchy and joint probability.**

<img src="./assets/hierarchy.svg" alt="Hierarchy: stage 1 eclipsing or intrinsic, then stage 2 or stage 3, combined by conditional probability" width="100%" />

At prediction time the class probability is the product of the Stage 1 probability and the conditional probability from the relevant branch. The four products are normalised to sum to 1, the largest is reported, and anything below **0.45** is labelled **Unknown**.

<br/>

## Results

<img src="./assets/accuracy.svg" alt="Train, test and majority-class baseline accuracy for each stage" width="100%" />

| Stage | Test sources | Train | Test | Balanced | Majority baseline |
| :--- | ---: | :---: | :---: | :---: | :---: |
| 1. Eclipsing / Intrinsic | 18,707 | 91.37% | **89.99%** | 88.2% | 60.5% |
| 2. EA/EB / EW | 7,416 | 87.52% | **82.36%** | 82.4% | 50.6% |
| 3. Pulsator / Rotator | 11,292 | 86.15% | **84.70%** | 70.7% | 76.8% |

<img src="./assets/recall.svg" alt="Recall and precision for every class" width="100%" />

Stages 1 and 2 separate their classes well. **Stage 3 is the weak point:** Rotators are found reliably (96.8% recall) but only **44.6% of Pulsators** are recovered, and the stage beats its majority-class baseline by only about 8 points. Class imbalance (Rotators outnumber Pulsators more than three to one) and similar periods and amplitudes are the likely causes; neither has been tested yet.

> **Read the numbers carefully.** Each stage is tested on its own test set. The pooled accuracy of 86.88% joins three separate test sets and is **not** an end-to-end accuracy of the joint probability method, which has not been measured yet.

<br/>

## Run it locally

Everything from a fresh clone to the web page on `localhost`.

**Prerequisites:** Python 3.12 or newer, `git` and `pip`.

### 1. Clone the repository

```bash
git clone https://github.com/BhaskarMishra05/StellarWASP
cd StellarWASP
```

### 2. Create and activate a virtual environment

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow it for this window only and run the activation line again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

</details>

<details>
<summary><b>Windows (Command Prompt)</b></summary>

```bat
python -m venv venv
venv\Scripts\activate.bat
```

</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
python3 -m venv venv
source venv/bin/activate
```

</details>

### 3. Install the requirements

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Optional) Re-train the models

The repository ships with trained models and preprocessors in `archive/model/`, so you can skip this step. Run it if those files are missing, or if you see a scikit-learn version warning when the app loads them.

```bash
python main.py
```

This runs data transformation and model training, then saves the fitted preprocessors and models for the metadata, eclipsing and intrinsic stages under `archive/model/`.

### 5. Start the web app

```bash
python app.py
```

If your `app.py` does not start the server itself, use Flask's runner instead:

```bash
flask --app app run
```

### 6. Open it in your browser

Flask serves on port 5000 by default, so open:

```
http://127.0.0.1:5000
```

If `app.py` sets a different host or port, use the address printed in the terminal. Press `Ctrl + C` to stop the server.

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Fix |
| :--- | :--- |
| `python` is not recognised | Install Python 3.12+ and tick **Add Python to PATH**, or try `py -3.12 -m venv venv` on Windows |
| Activation is blocked on Windows | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first |
| `Address already in use` | Another program is using port 5000. Stop it, or set a different port in `app.py` |
| `InconsistentVersionWarning` or the models fail to load | The `.pkl` files were saved with another scikit-learn version. Run `python main.py` to re-train |
| `FileNotFoundError` for a `.pkl` file | The model files are missing. Run `python main.py` |
| `ModuleNotFoundError` | The virtual environment is not active. Activate it, then run `pip install -r requirements.txt` again |

</details>

<br/>

## Using the web app

| Route | Method | What it does |
| :--- | :---: | :--- |
| `/` | GET | Home page |
| `/explore` | GET | Manual entry and bulk upload tabs |
| `/predict/manual` | POST | Classifies one source |
| `/predict/bulk` | POST | Classifies an uploaded CSV file |
| `/download/<filename>` | GET | Returns a prediction file |

**Manual entry.** Required: period, RA, Dec, the three magnitudes (maximum, minimum, mean) and amplitude. Optional fields default to folding flag `Uncertain`, sigma `0.0` and classification count `3`.

**Bulk mode.** Upload a `.csv` file (other formats are rejected). The first 15 rows are previewed and the full result can be downloaded. Uploads are stored in `archive/uploads/` and predictions in `archive/predictions/`.

**Output.** For each source: the predicted `class`, its `category` (family), a `confidence` value and the four class probabilities. Sources whose top probability is under 0.45 are reported as `Unknown`.

<br/>

## Project structure

```text
StellarWASP/
├── app.py                      Flask web interface
├── main.py                     Runs transformation and training
├── setup.py
├── requirements.txt
├── archive/
│   ├── data/                   Train / test / raw splits (metadata, eclipsing, intrinsic)
│   ├── model/                  Fitted preprocessors and models for each stage
│   ├── predictions/            Downloadable bulk results
│   ├── uploads/                Uploaded CSV files
│   ├── super_wasp_data_archive/
│   │   └── merged_2021_to_2025/final_archive.csv
│   └── VesPA/                  Six raw VeSPA exports (2021 to 2025) with params and fields
├── documents/                  HLD, LLD and full project report (PDF)
├── logs/                       Timestamped run logs
├── src/
│   ├── components/
│   │   ├── data_inhibition.py      Ingestion, cleaning, train / test split
│   │   ├── data_transformation.py  Feature engineering and preprocessing
│   │   └── model_trainer.py        Fitting, evaluation, saving
│   ├── pipeline/
│   │   └── prediction_pipeline.py  Single and bulk inference
│   ├── exception.py
│   ├── logger.py
│   └── utilities.py
└── Template/                   home.html, index.html
```

<br/>

## Known limitations

These come straight from the project documentation and are worth knowing before you rely on any prediction.

- **The web app does not reproduce the training features exactly.** Sixteen training inputs (for example class count, folding flag, the harmonic periods, the log magnitudes and flux ratio) are not built under the same names in the app and are filled with 0, two others are calculated differently, and the Stage 1 preprocessor is applied to all three models. **The accuracies above describe the training script, not the app's predictions**, and the app has not been separately evaluated.
- **Joint probability is not evaluated end to end** on a common held-out set.
- **Two inputs come from the volunteer process** (classification count and folding flag) and would not exist for a brand-new, unclassified source.
- **Labels are volunteer classifications**, not independently confirmed, and the models have never seen what an unclassifiable source looks like because Unknown was excluded.
- **Single random split**, not stratified, with no cross-validation.

**Planned next:** align the app with the training features, evaluate the full hierarchy on one held-out set with cross-validation, test removing the volunteer-derived inputs, handle Stage 3 class imbalance (class weights or resampling) and add light-curve image features through the VeSPA plot links.

<br/>

## Documentation

| Document | Contents |
| :--- | :--- |
| [`Stellar_Wasp_Report.pdf`](./documents/Stellar_Wasp_Report.pdf) | Full report: background, star types, mathematics, features, results |
| [`Stellar_Wasp_HLD.pdf`](./documents/Stellar_Wasp_HLD.pdf) | High-level design: workflow, hierarchy, results summary |
| [`Stellar_Wasp_LLD.pdf`](./documents/Stellar_Wasp_LLD.pdf) | Low-level design: modules, feature definitions, inference pipeline, routes |

<br/>

## Credits

Data comes from **VeSPA**, the SuperWASP Variable Star Photometry Archive, built on the volunteer classifications of the **SuperWASP Variable Stars** project on Zooniverse.

1. McMaster, A. et al. (2021). *VeSPA: The SuperWASP Variable Star Photometry Archive.* Research Notes of the AAS, 5, 228.
2. Thiemann, H. B. et al. (2021). *SuperWASP variable stars: classifying light curves using citizen science.* MNRAS, 502, 1299–1311.
3. Norton, A. J. (2018). *A Zooniverse Project to Classify Periodic Variable Stars from SuperWASP.* Research Notes of the AAS, 2, 216.
4. Pollacco, D. L. et al. (2006). *The WASP Project and the SuperWASP Cameras.* PASP, 118, 1407–1418.
5. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.

<div align="center">
<br/>
<sub>Built as a reproducible baseline for automated variable star classification.</sub>
</div>
