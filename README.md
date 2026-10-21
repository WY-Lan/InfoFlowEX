# InfoFlowEX

基于 LlamaFactory 的 InfoFlowEX 复现框架，用于可泛化的生物医学命名实体识别（NER）和关系抽取（RE）。

This repository implements the pipeline described in **“A unified framework and benchmark for generalizable biomedical knowledge extraction and applications with large language models”** (Lan et al., *Cell Reports Medicine*, 2026). It is designed for review and reproducible reruns; the paper's raw/processed datasets and model checkpoints are not redistributed here.

## Reproduction scope

The implementation follows the paper's three core stages:

1. **Ontology-guided alignment** — normalize heterogeneous dataset labels to 25 entity schemas and 3 molecular interaction relations. The optional encoder path uses a frozen CODER/UMLS biomedical encoder plus an MLP classifier; a deterministic lexical path is available when the optional ML stack is absent.
2. **Schema-conditioned instruction construction** — render the relevant positive schemas and sampled negative schemas as Python-like code definitions, then export LlamaFactory Alpaca-format SFT records.
3. **NER/RE benchmark evaluation** — preserve source dataset, domain, and split metadata; compute strict span-and-type NER F1, relation F1, per-label metrics, and bootstrap confidence intervals.

The repository does not claim the paper's reported scores without the authors' exact Zenodo release, checkpoints, hardware settings, and restricted EHR data. The public MedDX-MD8 data are not included; access must be requested from the authors.

## Repository layout

```text
configs/
  alignment.yaml                         # alignment training defaults
  llama_factory/                         # LoRA SFT configurations

data/
  dataset_info.json                      # LlamaFactory dataset mapping
  raw/README.md                          # input contract; no fabricated samples
  processed/                             # generated corpus and benchmark files

scripts/
  download_resources.py                  # Zenodo asset listing/download
  prepare_corpus.py                      # align and export BIE-Corpus records
  train_aligner.py                       # frozen encoder + MLP training entry point
  evaluate.py                            # strict NER/RE metrics

src/infoflowex/
  schema.py                              # 28 canonical schemas and prompt builder
  alignment.py                           # alignment and optional MLP classifier
  data.py                                # JSONL normalization and SFT conversion
  metrics.py                             # evaluation and bootstrap CI
```

No demo or synthetic dataset is stored in this repository.

## Installation

Core JSONL conversion, schema rendering, lexical alignment, and metrics use the Python standard library. Install the complete stack for model training and embedding-based alignment:

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
```

The training configuration assumes a CUDA-capable environment. Change `bf16`, batch size, gradient accumulation, and model paths in the YAML file when using another accelerator.

## Data preparation

The public processed BIE-Corpus release is referenced by the paper through Zenodo. Inspect the available assets first:

```bash
python3 scripts/download_resources.py --list
python3 scripts/download_resources.py --file <zenodo-asset-name>
```

The importer accepts one or more JSONL files or a directory of JSONL files. Each row should have this structure:

```json
{
  "id": "record-001",
  "text": "EGFR mutations are common in lung cancer.",
  "entities": [{"text": "EGFR", "label": "Gene"}],
  "relations": [],
  "source": "BC2GM",
  "split": "train",
  "domain": "genes_and_proteins"
}
```

Common aliases are accepted: `span`/`mention`, `type`/`entity_type`, `start`/`end`, and `head`/`tail`. The source label is preserved for auditing, while the canonical label and alignment method are written to the processed output.

Prepare the corpus with the embedding path:

```bash
python3 scripts/prepare_corpus.py \
  --input data/raw/<source>.jsonl \
  --output-dir data/processed
```

For a CPU-only preprocessing check, use deterministic lexical alignment:

```bash
python3 scripts/prepare_corpus.py \
  --input data/raw/<source>.jsonl \
  --output-dir data/processed \
  --lexical-only
```

The command writes:

- `bie_corpus.jsonl` — aligned records with audit metadata;
- `instruction_train.jsonl`, `instruction_validation.jsonl`, `instruction_test.jsonl` — LlamaFactory SFT records;
- `ner_bench.jsonl`, `re_bench.jsonl` — benchmark records;
- `alignment_report.json` — label, split, entity, and relation counts.

## Alignment model

The paper trains the classifier from 25,000 BIOS supervision examples, with 1,000 examples per entity category plus an explicit `Unknown` class. Given a JSONL file with `text` and canonical `label` fields, train the optional classifier with:

```bash
python3 scripts/train_aligner.py \
  --input data/raw/bios_alignment.jsonl \
  --model GanjinZero/UMLSBert_ENG \
  --epochs 20
```

`configs/alignment.yaml` records the corresponding defaults. The encoder remains frozen; the trainable component is the MLP classifier.

## LlamaFactory fine-tuning

The generated files are registered in `data/dataset_info.json` using the official Alpaca mapping. The default configuration reproduces the paper's LLaMA-3.1-8B-Instruct SFT setting with LoRA:

```bash
llamafactory-cli train \
  configs/llama_factory/llama3_1_8b_infoflowex_lora.yaml
```

An alternative Qwen2.5-7B-Instruct configuration is available at:

```text
configs/llama_factory/qwen2_5_7b_infoflowex_lora.yaml
```

The SFT prompt contains the input text, schema definitions, positive annotations, and randomly sampled negative schemas. At inference time, callers can pass either the full schema collection or a targeted subset through `build_schema_prompt` in `src/infoflowex/schema.py`.

## Evaluation

Model predictions should be JSONL with the same `entities` or `relations` structure as the benchmark file. Run strict NER evaluation with:

```bash
python3 scripts/evaluate.py \
  --gold data/processed/ner_bench.jsonl \
  --pred outputs/ner_predictions.jsonl \
  --task ner
```

For relation extraction, replace the files and use `--task re`. Correctness requires exact span/type matching for NER and exact head/relation/tail matching for RE. The report includes per-label F1 and a 1,000-resample non-parametric 95% bootstrap interval.

## Validation status

The repository has been checked with Python compilation and temporary JSONL smoke tests covering schema counts, label alignment, corpus conversion, and strict metrics. Full training and the paper's numerical results require external datasets, model weights, and suitable accelerator hardware.

## Citation

```bibtex
@article{lan2026infoflowex,
  title   = {A unified framework and benchmark for generalizable biomedical knowledge extraction and applications with large language models},
  author  = {Lan, Wuyang and Zhang, Siqi and Wang, Wenzheng and others},
  journal = {Cell Reports Medicine},
  year    = {2026},
  doi     = {10.1016/j.xcrm.2026.102975}
}
```
