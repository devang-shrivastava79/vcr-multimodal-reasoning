# Visual Commonsense Reasoning (VCR) — Answer + Rationale Selection

Multimodal VCR pipeline built on Qwen2.5-VL-3B-Instruct, fine-tuned with LoRA.

Given an image and a question, the model selects the correct answer from 4 options,
then selects the rationale that best explains that answer from 4 options.

## Results (50-example evaluation subset)

| Metric | Zero-shot | Fine-tuned (LoRA) |
|---|---|---|
| Q→A accuracy | 62.00% | 76.00% |
| QA→R accuracy | 64.52% | 65.79% |
| Q→AR accuracy (primary) | 40.00% | 50.00% |

## Setup

- Base model: Qwen2.5-VL-3B-Instruct
- Fine-tuning: LoRA (r=16, alpha=32, dropout=0.05) on q/k/v/o attention projections
- Trainable params: 7.37M / 3.76B (0.196%)
- Training data: 500 examples sampled from VCR train split
- Training: 500 steps, 1 epoch, batch size 1, AdamW lr=1e-4
- Hardware: Kaggle Notebooks, single Tesla T4 (free tier)

## Files

- `vcr_notebook.ipynb` — full pipeline: data loading, baseline eval, LoRA fine-tuning, evaluation
- `test_predictions.json` — predictions on 100 test examples
- `final_results.json` — summary metrics
- `report.docx` — full project report

## Notes

Trained on a subset (not the full ~212K train split) due to free-tier GPU compute constraints;
see report for details and design choices.
