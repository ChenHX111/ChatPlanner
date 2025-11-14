# /mnt/TPC_LLMAgent/scripts/train_lora_sft.py
import os
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_NAME = os.environ.get("BASE_MODEL", "/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct")
DATA_DIR   = "/mnt/TPC_LLMAgent/data/packed_dataset"
OUTPUT_DIR = "/mnt/TPC_LLMAgent/outputs/qwen2p5_7b_lora"

USE_4BIT   = True
BF16       = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
FP16       = not BF16
EPOCHS     = 2            # ↑ data size: start with 2 epochs to avoid overfit
LR         = 1.5e-4       # slightly gentler than 2e-4 for numeric stability
BATCH      = 1
GRAD_ACC   = 16
MAX_LEN    = 2048
LOG_STEPS  = 20

def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if BF16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

def target_modules_for_llama_qwen():
    return ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]

def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ds = load_from_disk(DATA_DIR)
    train_ds, eval_ds = ds["train"], ds["validation"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if USE_4BIT:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=get_bnb_config(),
            device_map="auto",
            trust_remote_code=True
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16 if BF16 else torch.float16,
            device_map="auto",
            trust_remote_code=True
        )

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules_for_llama_qwen()
    )
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    # Loss only on assistant (JSON)
    collator = DataCollatorForCompletionOnlyLM(
        instruction_template="[USER]\n",
        response_template="[ASSISTANT]\n",
        tokenizer=tokenizer
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=min(4, max(1, BATCH)),
        gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
    
        logging_strategy="steps",
        logging_steps=LOG_STEPS,
    
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
    
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        bf16=BF16,
        fp16=FP16,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
    
        # 👇 enable TB + CSV logs
        report_to=["tensorboard", "dvclive"],
        logging_dir=f"{OUTPUT_DIR}/runs",
        dataloader_num_workers=2,
    
        # (optional but nice when you add metrics later)
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=MAX_LEN,
        packing=False,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()
