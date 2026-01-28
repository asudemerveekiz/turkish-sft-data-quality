#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import time
import argparse
from typing import Dict, Any

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.trainer_callback import TrainerCallback
from trl import SFTTrainer, SFTConfig


parser = argparse.ArgumentParser(description="Tulu2 SFT Experiment Runner")
parser.add_argument("--size", type=str, required=True, choices=["2k", "5k", "15k"])
parser.add_argument("--type", type=str, required=True, choices=["quality", "random"])
args = parser.parse_args()

# -----------------------------
# Ayarlar & Yollar
# -----------------------------
MODEL_PATH = "/PATH/models/olmo-family/tulu2-7b-it"
BASE_DATA_DIR = "/PATH/sft_project/dataset/experiment_subsets"

# Çıktı klasörü ismi: tulu2-quality-2k vb.
RUN_NAME = f"tulu2-{args.type}-{args.size}"
OUTPUT_DIR = f"/PATH/sft_project/codes/training/model_outputs/{RUN_NAME}"

DATASET_PATH = f"{BASE_DATA_DIR}/train_{args.type}_{args.size}"
EVAL_DATASET_PATH = f"{BASE_DATA_DIR}/test_fixed_1k"

SEED = 42
SYSTEM_PREFIX = "Sen yardımsever bir asistansın. Cevaplarını kısa ve net ver."

MAX_LENGTH = 1024
EPOCHS = 1
PER_DEVICE_BATCH = 8
GRAD_ACCUM = 2
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.03
LOGGING_STEPS = 5

# -----------------------------
# Helpers
# -----------------------------
def to_messages(example: Dict[str, Any]) -> Dict[str, Any]:
    instr = (example.get("instruction") or "").strip()
    inp = (example.get("input") or "").strip()
    out = (example.get("output") or "").strip()

    prefix = (SYSTEM_PREFIX.strip() + "\n\n") if SYSTEM_PREFIX else ""
    user_content = f"{prefix}{instr}\n\nGirdi:\n{inp}" if inp else f"{prefix}{instr}"

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": out},
        ]
    }

class SimpleETA(TrainerCallback):
    def __init__(self, total_steps: int):
        self.total_steps = max(1, total_steps)
        self.t0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()
        print(f"\n🚀 [TRAIN] {RUN_NAME} Başladı. Toplam Adım: {self.total_steps}")
        print(f"📂 Çıktı Dizini: {OUTPUT_DIR}\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.t0 or not logs: return
        step = int(state.global_step)
        if step <= 0: return
        elapsed = time.time() - self.t0
        steps_per_sec = step / max(elapsed, 1e-9)
        remaining_steps = max(self.total_steps - step, 0)
        eta_sec = remaining_steps / max(steps_per_sec, 1e-9)

        if step % args.logging_steps == 0:
            hh, mm, ss = int(eta_sec // 3600), int((eta_sec % 3600) // 60), int(eta_sec % 60)
            loss = logs.get('loss', 'N/A')
            print(f"📊 Step {step}/{self.total_steps} | Loss: {loss} | ETA: {hh:02d}:{mm:02d}:{ss:02d}")

# -----------------------------
# Main Training
# -----------------------------
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    set_seed(SEED)


    train_ds_raw = load_from_disk(DATASET_PATH)["train"]
    eval_ds_raw = load_from_disk(EVAL_DATASET_PATH)["test"]

    train_ds = train_ds_raw.map(to_messages, remove_columns=train_ds_raw.column_names)
    eval_ds = eval_ds_raw.map(to_messages, remove_columns=eval_ds_raw.column_names)


    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if bf16_ok else torch.float16,
    )
    model.config.use_cache = False

    effective_batch = PER_DEVICE_BATCH * GRAD_ACCUM
    total_steps = math.ceil((len(train_ds) * EPOCHS) / effective_batch)
    eval_and_save_steps = max(1, total_steps // 10)


    sft_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        run_name=RUN_NAME,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        max_length=MAX_LENGTH,
        
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        
        eval_strategy="steps",
        eval_steps=eval_and_save_steps,
        save_strategy="steps",
        save_steps=eval_and_save_steps,
        save_total_limit=2,
        
        seed=SEED,
        gradient_checkpointing=True,
        report_to="none" 
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[SimpleETA(total_steps=total_steps)],
    )

    print("\n🔍 [BASELINE] Eğitim öncesi ilk değerlendirme yapılıyor...")
    initial_metrics = trainer.evaluate()
    print(f"📊 İlk Evaluation Loss: {initial_metrics['eval_loss']:.4f}\n")

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n[DONE] {RUN_NAME} tamamlandı. Model: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()