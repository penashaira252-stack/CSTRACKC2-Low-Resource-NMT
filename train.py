
"""
LoRA fine-tuning configuration for English-to-Caramoran and
English-to-Virac translation.

The original training run was performed in POVERTY_NMT_PROJECT.ipynb.
This script documents the reproducible training workflow.
"""

import os
import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from peft import LoraConfig, TaskType, get_peft_model

BASE_MODEL = "facebook/nllb-200-distilled-600M"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_RESULTS")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_MODEL", "nllb_caramoran_virac_lora")

MAX_LENGTH = 256
EPOCHS = 15
BATCH_SIZE = 2
LEARNING_RATE = 3e-4

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled GPU is required.")

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_pairs.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "validation_pairs.csv"))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    tokenizer.add_special_tokens({
        "additional_special_tokens": ["<caramoran>", "<virac>"]
    })

    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    model.resize_token_embeddings(len(tokenizer))

    config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )

    model = get_peft_model(model, config)

    def preprocess(batch):
        prompts = [
            f"Translate English to {lang}: {text}"
            for text, lang in zip(batch["source"], batch["target_language"])
        ]

        inputs = tokenizer(
            prompts,
            max_length=MAX_LENGTH,
            truncation=True
        )

        targets = tokenizer(
            text_target=batch["target"],
            max_length=MAX_LENGTH,
            truncation=True
        )

        dialect_tokens = {
            "Caramoran": "<caramoran>",
            "Virac": "<virac>"
        }

        labels = []
        for ids, lang in zip(targets["input_ids"], batch["target_language"]):
            token_id = tokenizer.convert_tokens_to_ids(
                dialect_tokens[lang]
            )
            labels.append([token_id] + ids)

        inputs["labels"] = labels
        return inputs

    train_ds = Dataset.from_pandas(train_df).map(
        preprocess, batched=True, remove_columns=train_df.columns.tolist()
    )
    val_ds = Dataset.from_pandas(val_df).map(
        preprocess, batched=True, remove_columns=val_df.columns.tolist()
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100
    )

    args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        fp16=True,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("Training and adapter export completed.")

if __name__ == "__main__":
    main()
