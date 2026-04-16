# CharBERT Extension for Domain Adaptation and Multilingual Setting

## Overview

This project extends [CharBERT](https://arxiv.org/abs/2011.01513) (Character-aware Pre-trained Language Model) to investigate its effectiveness in **domain adaptation** and **multilingual** settings. Building on the original CharBERT architecture, which augments BERT with character-level representations, we evaluate performance on Named Entity Recognition (NER) and Question Answering (QA) tasks across different domains and languages.

The project includes three lines of experimentation:

1. **Baseline Models** — Reproducing CharBERT results on standard English benchmarks (CoNLL-2003 NER, SQuAD QA) to establish baselines.
2. **Domain Adaptation** — Adapting CharBERT to the biomedical domain using PubMed data for Masked Language Model (MLM) pre-training, then evaluating on medical NER and BioASQ QA.
3. **Multilingual Extension** — Pre-training CharBERT on combined English and Italian Wikipedia data using a multilingual BERT backbone, then evaluating NER on both English (CoNLL-2003) and Italian (CoNLL-2003 Italian) datasets.

For a detailed analysis and results, see [`CharBERT-NLP_Report.pdf`](CharBERT-NLP_Report.pdf).

## Features

- **Character-level representations**: Leverages CharBERT's character-aware architecture for improved robustness over standard BERT.
- **Biomedical domain adaptation**: MLM pre-training on PubMed, with fine-tuning and evaluation on medical NER and BioASQ QA tasks.
- **Multilingual NER**: Joint English–Italian MLM pre-training with `bert-base-multilingual-cased`, evaluated on CoNLL-2003 NER in both languages.
- **End-to-end experiment notebooks**: Self-contained Jupyter notebooks that download data, run pre-training, fine-tune, and evaluate — ready to run in Google Colab or a local environment.
- **Dataset download utilities**: Scripts to automatically fetch and prepare CoNLL-2003 (English and Italian), Wikipedia, PubMed QA, medical NER, and BioASQ datasets.

## Repository Structure

```
.
├── CharBERT/                        # Core CharBERT implementation (forked from the original repo)
│   ├── modeling/                    # Model architecture (BERT, RoBERTa, CharBERT)
│   ├── processors/                  # Data processors and tokenizers
│   ├── data/                        # Character dictionaries and attack datasets
│   ├── shell/                       # Example shell scripts for training and evaluation
│   ├── run_squad.py                 # Fine-tuning script for SQuAD QA
│   ├── run_ner.py                   # Fine-tuning script for NER
│   ├── run_lm_finetuning.py         # MLM pre-training script
│   ├── run_glue.py                  # Fine-tuning script for GLUE tasks
│   ├── run_pos.py                   # Fine-tuning script for POS tagging
│   └── README.md                    # Original CharBERT documentation
├── datasets/                        # Dataset download and preparation scripts
│   ├── download_conll2003.py        # Download English CoNLL-2003 NER data
│   ├── download_conll2003_italian.py# Download Italian CoNLL-2003 NER data
│   ├── download_wiki_small.py       # Download and prepare English/Italian Wikipedia data
│   ├── download_medical_dataset.py  # Download PubMed QA data for MLM pre-training
│   ├── download_medical_ner.py      # Download medical NER data
│   ├── convert_bioasq_to_squad.py   # Convert BioASQ data to SQuAD format
│   └── bioasq/                      # BioASQ dataset files
├── experiment_baseline_models.ipynb  # Baseline experiments (English NER, SQuAD)
├── experiment_domain_adaptation.ipynb# Domain adaptation experiments (medical)
├── experiment_multilingual.ipynb     # Multilingual experiments (English + Italian)
├── run_squad.ipynb                   # SQuAD QA evaluation notebook
├── run_bioasq.ipynb                  # BioASQ QA evaluation notebook
├── CharBERT-NLP_Report.pdf           # Detailed project report with results
├── requirements.txt                  # Python dependencies
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.8+
- A CUDA-compatible GPU is recommended for training

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MHDHSN99/CharBERT-Extension-for-Domain-Adaptation-and-Multilingual-Setting.git
   cd CharBERT-Extension-for-Domain-Adaptation-and-Multilingual-Setting
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data** (required for tokenization):
   ```python
   import nltk
   nltk.download('punkt')
   ```

### Running Experiments

Each experiment is provided as a self-contained Jupyter notebook. Open the desired notebook and run the cells sequentially. The notebooks handle dataset downloading, pre-training, fine-tuning, and evaluation.

| Notebook | Description |
|----------|-------------|
| `experiment_baseline_models.ipynb` | Baseline CharBERT on English CoNLL-2003 NER and SQuAD QA |
| `experiment_domain_adaptation.ipynb` | Biomedical domain adaptation with PubMed MLM pre-training, medical NER, and BioASQ QA |
| `experiment_multilingual.ipynb` | Multilingual CharBERT with English + Italian Wikipedia pre-training and cross-lingual NER |
| `run_squad.ipynb` | Standalone SQuAD QA evaluation |
| `run_bioasq.ipynb` | Standalone BioASQ QA evaluation |

### Experiment Pipeline

Each experiment follows a common pipeline:

1. **Data preparation** — Download and preprocess datasets using the scripts in `datasets/`.
2. **MLM pre-training** — Continue pre-training CharBERT on domain- or language-specific corpora using `CharBERT/run_lm_finetuning.py`.
3. **Fine-tuning** — Fine-tune the pre-trained model on downstream tasks (NER via `CharBERT/run_ner.py`, QA via `CharBERT/run_squad.py`).
4. **Evaluation** — Evaluate model performance on held-out test sets.

## Key Dependencies

| Package | Version |
|---------|---------|
| torch | 2.0.0 |
| transformers | 4.35.2 |
| tensorflow | 2.15.0 |
| numpy | 1.25.0 |
| nltk | 3.8 |
| seqeval | 1.2.2 |

See [`requirements.txt`](requirements.txt) for the full list.

## Acknowledgements

This project builds on the original CharBERT work:

> **CharBERT: Character-aware Pre-trained Language Model**
> Wentao Ma, Yiming Cui, Chenglei Si, Ting Liu, Shijin Wang, Guoping Hu
> COLING 2020 — [arXiv:2011.01513](https://arxiv.org/abs/2011.01513)

The core CharBERT implementation in `CharBERT/` is derived from the [original repository](https://github.com/wtma/CharBERT) (Apache 2.0 License).

## License

The CharBERT source code is licensed under the [Apache License 2.0](CharBERT/LICENSE).
