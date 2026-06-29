import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


MODEL_PATH = os.environ.get("MODEL_PATH", "outputs/qwen25vl_3b_braf_sft")
BASE_MODEL_PATH = os.environ.get("BASE_MODEL_PATH", "Qwen/Qwen2.5-VL-3B-Instruct")
TEST_DATA_PATH = os.environ.get("TEST_DATA_PATH", "dataset/test/braf_test_new2.25.json")
OUTPUT_RESULT_PATH = os.environ.get("OUTPUT_RESULT_PATH", "outputs/braf_sft_results.json")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "10"))


def label_from_answer(answer):
    answer = str(answer).strip()
    if "Positive" in answer:
        return "Positive"
    if "Negative" in answer:
        return "Negative"
    return None


def label_from_generation(text):
    text_lower = str(text).lower()
    if "positive" in text_lower:
        return "Positive"
    if "negative" in text_lower:
        return "Negative"
    return "Unknown"


def build_messages(item):
    system_text = item.get(
        "system_prompt",
        "You are an expert medical AI specializing in BRAF mutation prediction. "
        "Respond ONLY with 'Positive' or 'Negative'.",
    )
    problem_text = item.get("problem", "")
    image_path = item.get("image", "")

    return [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "This is the thyroid ultrasound image."},
                {"type": "image", "image": image_path},
                {
                    "type": "text",
                    "text": (
                        f"Clinical and ultrasound information: {problem_text}\n"
                        "Predict the BRAF mutation status. Respond ONLY with 'Positive' or 'Negative'."
                    ),
                },
            ],
        },
    ]


def load_model_and_processor():
    model_path = Path(MODEL_PATH)
    adapter_config = model_path / "adapter_config.json"

    if adapter_config.exists():
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    return model.eval(), processor


def compute_and_print_metrics(results):
    y_true = [item["true_label"] for item in results]
    y_pred = [item["predicted"] for item in results]
    y_pred_clean = [
        pred if pred in ["Positive", "Negative"] else ("Negative" if truth == "Positive" else "Positive")
        for pred, truth in zip(y_pred, y_true)
    ]

    acc = accuracy_score(y_true, y_pred_clean)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred_clean,
        labels=["Negative", "Positive"],
        average="macro",
        zero_division=0,
    )
    positive_precision = precision_score(y_true, y_pred_clean, pos_label="Positive", zero_division=0)
    positive_recall = recall_score(y_true, y_pred_clean, pos_label="Positive", zero_division=0)
    positive_f1 = f1_score(y_true, y_pred_clean, pos_label="Positive", zero_division=0)
    negative_recall = recall_score(y_true, y_pred_clean, pos_label="Negative", zero_division=0)

    print(f"Accuracy: {acc:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Positive Precision: {positive_precision:.4f}")
    print(f"Positive Recall: {positive_recall:.4f}")
    print(f"Positive F1: {positive_f1:.4f}")
    print(f"Negative Recall: {negative_recall:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_clean, target_names=["Negative", "Positive"]))
    print("Confusion Matrix [Negative, Positive]:")
    print(confusion_matrix(y_true, y_pred_clean, labels=["Negative", "Positive"]))


def main():
    model, processor = load_model_and_processor()
    device = model.device

    with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    results = []
    for item in tqdm(test_data, desc="Evaluating"):
        true_label = label_from_answer(item.get("answer", ""))
        if true_label is None:
            continue

        messages = build_messages(item)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

        generated_ids_trimmed = [
            output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        pred_label = label_from_generation(output_text)
        result = dict(item)
        result["true_label"] = true_label
        result["predicted"] = pred_label
        result["raw_output"] = output_text
        result["is_correct"] = pred_label == true_label
        results.append(result)

    output_path = Path(OUTPUT_RESULT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    compute_and_print_metrics(results)
    print(f"Saved detailed results to {output_path}")


if __name__ == "__main__":
    main()
