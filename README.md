# EQ-AUDIO-DSL  
**Cross-domain Generalization Between Seismology and Audio in a Foundation Model Scenario**

---

## Abstract
This project explores whether the generalization capabilities of large-scale audio foundation models extend to seismic waveforms.  
We adapt **Wav2Vec2.0**, trained on audio with a masked contrastive objective, for **seismological data** and evaluate it on a **foreshock–aftershock classification** task.  
Results show limited cross-domain transfer when using frozen encoders, highlighting the need for new objectives and architectures tailored to low-frequency seismic signals.

---

## Overview
Audio foundation models trained on large-scale datasets have demonstrated strong generalization capabilities across signal-processing tasks.  
This project investigates whether such generalization extends to **seismological data**.

We adapt **Wav2Vec2.0**, a self-supervised audio foundation model trained with a masked contrastive objective, to seismic waveforms using the **STEAD** dataset.  
The learned representations are evaluated on a **foreshock–aftershock classification** task using seismic data from the *2016 M6.5 Norcia earthquake sequence*.

Despite slight improvements from domain-adaptive pretraining, we find that the Wav2Vec2.0 contrastive objective and architecture are poorly aligned with downstream seismological tasks when the encoder is frozen.  
Performance remains substantially below that of reconstruction-based audio models reported in prior work, highlighting limitations of **loss function design** and **temporal downsampling** for cross-domain transfer.

---

## Repository Contents
```
EQ-AUDIO-DSL
├── README.md
├── requirements.txt
├── analysis/                    # Evaluation and analysis notebooks
│   └── downstream_accuracy.ipynb
├── figures/                     # Figures used in report and poster
├── foreshock-aftershock/        # Downstream classification task
│   ├── downstream.py
│   └── epoch.sh
├── pretraining/                 # Seismic domain adaptation of Wav2Vec2.0
│   ├── train_pretrained_model.py
│   └── run_fine_tuning.sh
├── results/                     # CSV summaries of experimental results
├── utils/                       # Dataset download and environment setup
│   ├── dataset_download.py
│   └── setup_env.sh
└── reports/                     # Project report and poster (PDF)
```

---

## Method Summary
| Component | Description |
|------------|-------------|
| **Base model** | Wav2Vec2.0 (encoder-only) |
| **Pretraining data** | STEAD seismic dataset |
| **Objective** | Masked contrastive loss with quantized latent targets |
| **Channel handling** | Independent encoders for Z, N, and E channels |
| **Downstream task** | Foreshock–aftershock classification (Norcia dataset) |
| **Evaluation** | Frozen encoder with lightweight CNN classification head |

---

## Running Experiments

### 1. Environment Setup
Install dependencies:
```
pip install -r requirements.txt
```

Optional setup script:
```
bash utils/setup_env.sh
```

---

### 2. Seismic Domain Pretraining
Run pretraining:
```
python pretraining/train_pretrained_model.py
```
or
```
bash pretraining/run_fine_tuning.sh
```

Note: Pretrained encoders are **not included** in this repository due to file size limitations.

---

### 3. Downstream Foreshock–Aftershock Classification
Run downstream evaluation:
```
python foreshock-aftershock/downstream.py
```
This evaluates **frozen Wav2Vec2.0 encoders** and trains a small **CNN classification head**.

---

## Key Findings
- Domain-adaptive pretraining on seismic data yields only **marginal improvements** over audio-only pretraining when encoders are frozen.  
- Downstream accuracy peaks after minimal pretraining and **degrades with continued optimization**, suggesting misalignment between the pretraining objective and seismological tasks.  
- **Aggressive temporal downsampling** and a **contrastive loss** tailored for 16 kHz audio cause information loss in 100 Hz seismic signals.  
- End-to-end fine-tuning reaches high accuracy but **violates the goal** of a general-purpose frozen seismic encoder.

---

## Data Availability
Raw seismic datasets (**STEAD**, **Norcia**) are not included due to size constraints.  
Dataset access and preprocessing procedures are described in the accompanying report.

---

## Reference Implementation
For detailed results, figures, and analysis, see:

- `reports/DataScienceLab_Report_Team_03.pdf`  
- `reports/DataScienceLab_Poster_Team_03.pdf`

---

## Authors
**Team 03 — Data Science Lab, ETH Zurich**  
*Stephen Marcou* · *Mabel Wylie*  
**Supervision:** Laura Laurenti · Irene Cannistraci

Disclosure: GenAI used to generate README