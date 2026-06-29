# BRAF-MLLM

Official implementation for **Toward Thyroid Cancer BRAF V600E Mutation Prediction via Multimodal Large Language Model: Dataset and Model Development**.

BRAF-MLLM studies BRAF V600E mutation prediction for papillary thyroid carcinoma from multimodal clinical data, including thyroid ultrasound images, ultrasound reports, clinicopathological information, and mutation labels. The framework combines supervised multimodal fine-tuning with Tumor-centric Multimodal Dual-scale Alignment (TMDA) to improve fine-grained tumor-specific perception.

![BRAF-MLLM overview](figs/figure1.png)

## Highlights

- **MM-BRAF dataset**: a multimodal thyroid cancer dataset with 3,120 ultrasound image samples from 1,258 patients.
- **Multimodal inputs**: each sample combines an ultrasound image, clinical/ultrasound text, and BRAF V600E mutation status.
- **Patient-level split**: patients are split before sample construction to avoid train-test leakage.
- **BRAF-MLLM framework**: Qwen2.5-VL is adapted for BRAF mutation prediction from ultrasound images and clinical text.
- **TMDA alignment**: intra-tumoral and extra-tumoral visual features are aligned with fine-grained clinical semantics to suppress background noise and highlight mutation-relevant cues.

## Repository Layout

```text
BRAF-MLLM/
|-- braf_mllm/
|   |-- models/
|   |   `-- tmda_heads.py
|   |-- trainer/
|   |   `-- tmda_trainer.py
|   |-- metric_feasibility.py
|   |-- train_sft.py
|   `-- train_tmda.py
|-- configs/
|   |-- qwen25vl_tmda_braf.yaml
|   |-- qwen25vl_sft_braf.yaml
|   |-- zero2.yaml
|   `-- zero2_offload_optimizer.yaml
|-- dataset/
|   `-- README.md
|-- figs/
|   `-- figure1.png
|-- evaluate_braf.py
|-- pyproject.toml
`-- requirements.txt
```

## Installation

```bash
conda create -n braf-mllm python=3.11
conda activate braf-mllm
pip install -r requirements.txt
pip install -e .
```

Optional FlashAttention installation:

```bash
pip install flash-attn --no-build-isolation
```

## Dataset

The dataset is not included in this repository. Please request access through the dataset link provided by the authors, then place the downloaded files under `dataset/`.

Expected layout:

```text
dataset/
|-- train/
|   |-- braf_train_new2.25.json
|   `-- img/
`-- test/
    |-- braf_test_new2.25.json
    `-- img/
```

Each JSON item should follow this format:

```json
{
  "image": "dataset/train/img/example.jpg",
  "system_prompt": "You are an expert medical AI specializing in BRAF mutation prediction.",
  "problem": "Clinical and ultrasound information for this case...",
  "answer": "Positive"
}
```

The `answer` field should be either `Positive` or `Negative`.

## Training

### Supervised Fine-Tuning

Launch Qwen2.5-VL SFT with Accelerate and DeepSpeed:

```bash
accelerate launch \
  --config_file configs/zero2.yaml \
  braf_mllm/train_sft.py \
  --config configs/qwen25vl_sft_braf.yaml
```

The default config uses `Qwen/Qwen2.5-VL-3B-Instruct`. You can modify `configs/qwen25vl_sft_braf.yaml` to change the base model, batch size, precision, maximum image pixels, number of epochs, and output directory.

For optimizer CPU offloading, replace the Accelerate config:

```bash
accelerate launch \
  --config_file configs/zero2_offload_optimizer.yaml \
  braf_mllm/train_sft.py \
  --config configs/qwen25vl_sft_braf.yaml
```

### TMDA Training

Train the full BRAF-MLLM framework with Tumor-centric Multimodal Dual-scale Alignment:

```bash
accelerate launch \
  --config_file configs/zero2.yaml \
  braf_mllm/train_tmda.py \
  --config configs/qwen25vl_tmda_braf.yaml
```

## Evaluation

Run generation-based binary classification evaluation:

```bash
MODEL_PATH=outputs/qwen25vl_3b_braf_sft \
BASE_MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
TEST_DATA_PATH=dataset/test/braf_test_new2.25.json \
OUTPUT_RESULT_PATH=outputs/braf_sft_results.json \
python evaluate_braf.py
```

The evaluator prompts the model to answer with `Positive` or `Negative`, saves detailed predictions, and reports accuracy, macro precision, macro recall, macro F1, class-wise metrics, and the confusion matrix.

## Paper Results

The paper reports the following results on the MM-BRAF test set:

| Method | Acc | F-Score | Recall |
| --- | ---: | ---: | ---: |
| LLaVA-1.5-7B (SFT) | 0.7211 | 0.6371 | 0.6215 |
| Qwen2.5-VL-7B (SFT) | 0.7443 | 0.6598 | 0.6383 |
| BRAF-MLLM | 0.7735 | 0.6979 | 0.7129 |

## Notes

- Dataset files, model checkpoints, logs, and generated outputs are intentionally excluded.
- This project is for research use only and is not intended for clinical diagnosis or treatment decisions.
- Please ensure that dataset access and use comply with the corresponding data agreement and institutional requirements.

## Citation

If this project is helpful for your research, please cite:

```bibtex
@misc{hao2026brafmllm,
  title={Toward Thyroid Cancer BRAF V600E Mutation Prediction via Multimodal Large Language Model: Dataset and Model Development},
  author={Hao, Pengfei and Li, Shuaibo and Wang, Hongqiu and He, Sixu and Huang, Chunwang and Zhu, Lei},
  year={2026}
}
```

## Acknowledgement

This project builds on Qwen2.5-VL, Hugging Face Transformers, TRL, PEFT, Accelerate, and DeepSpeed.
