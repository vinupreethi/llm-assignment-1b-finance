# Assignment 1B — Finance Domain LLM Adaptation & Production Optimization

This repository contains a completed end-to-end Finance domain LLM adaptation pipeline:

- Domain PDF text extraction and cleaning
- Baseline SmolLM2-360M-Instruct outputs
- Grounded instruction dataset generation
- Adapter B QLoRA fine-tuning
- Greedy, beam, Top-K, Top-P, and temperature decoding benchmarks
- Speculative decoding setup
- 4-bit NF4 and production cost analysis notebook

## Main Deliverables

- `Assignment_1B_Finance.ipynb` — complete executable notebook with outputs
- `Assignment_1B_Finance.html` — exported notebook with visible outputs
- `instruction_dataset.jsonl` — 68 instruction-response pairs
- `domain_corpus/*.txt` — five cleaned English Finance documents
- `baseline_outputs.csv` — baseline model outputs
- `baseline_vs_adapter.csv` — adapter comparison
- `decoding_comparison.csv` — decoding strategy outputs and throughput
- `production_metrics.csv` — production configuration metrics
- `speculative_benchmark.csv` — speculative decoding benchmark status

## Execution Environment

The notebook was executed locally on Apple M4 MPS. CUDA-only 4-bit BitsAndBytes and speculative decoding cells remain environment-aware fallbacks and do not fabricate unavailable CUDA measurements.
