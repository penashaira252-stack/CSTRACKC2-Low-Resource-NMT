# Low-Resource Neural Machine Translation for Bikol Dialect Variants

## Project Overview
This project fine-tunes NLLB-200 Distilled 600M using LoRA for English-to-Caramoran and English-to-Virac translation.

## Model Information
- Base model: facebook/nllb-200-distilled-600M
- Method: LoRA
- Rank: 8
- Alpha: 16
- Target modules: q_proj and v_proj
- Epochs: 15
- Training device: NVIDIA Tesla T4

## Dataset
The cleaned candidate corpus contains 1,288 unique English source records, each with Caramoran and Virac translations.

- Training: 901 source records (1,802 directional pairs)
- Validation: 193 source records (386 directional pairs)
- Testing: 194 source records (388 directional pairs)

The source-level split has zero overlapping source records. Translations still require fluent-speaker verification.

## Training Results
- Final training loss: 6.218480
- Lowest validation loss: 1.165304 (epoch 14)
- Epochs completed: 15

## Fine-Tuned Evaluation Results

Overall:
- BLEU: 51.1231
- chrF++: 67.7799
- TER: 38.7724

Caramoran:
- BLEU: 52.5829
- chrF++: 68.9854
- TER: 37.9991

Virac:
- BLEU: 49.6999
- chrF++: 66.6254
- TER: 39.5230

## Baseline Evaluation
- BLEU: 0.065016
- chrF++: 8.297252
- TER: 119.818457

The baseline used a tokenizer containing custom dialect tokens with newly initialized embeddings. This limits the fairness of the comparison.

## API
FastAPI endpoint: POST /api/v1/translate

Supported target languages:
- caramoran
- virac

The API was tested locally in Google Colab, not publicly deployed.

## API Latency
Preliminary individual measurements:

| Input words | Language | Latency (ms) |
|---:|---|---:|
| 2 | Caramoran | 254.60 |
| 2 | Virac | 247.86 |
| 5 | Caramoran | 328.17 |
| 5 | Virac | 338.07 |
| 11 | Caramoran | 598.31 |
| 11 | Virac | 624.55 |

These are individual request measurements, not repeated-trial averages.

## Project Structure
- README.md: Project documentation
- train.py: Training workflow
- main.py: FastAPI translation service
- NOTEBOOKS/: Main notebook
- DATASET/: Cleaned candidate corpus
- 03_MODEL/: LoRA adapter
- 04_RESULTS/: Evaluation and prediction files
- REPORT/: Capstone report

## Error Analysis
The 50-row error-analysis file contains preliminary classifications and requires fluent-speaker review. These are not 50 confirmed model errors.

## Model Packaging Limitation
The LoRA adapter does not contain custom token embedding tensors for <caramoran> and <virac>. Clean-environment reconstruction has not been independently verified.

## Limitations
- Corpus translations require fluent-speaker verification.
- The corpus has 1,288 unique English source records.
- Baseline comparison has a custom-token initialization limitation.
- API latency measurements are preliminary.
- API testing was local only.
- Clean-runtime model reconstruction remains unverified.

## Acknowledgment
Base model: facebook/nllb-200-distilled-600M.
