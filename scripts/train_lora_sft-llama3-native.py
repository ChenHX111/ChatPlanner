import os
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ----------------- USER CONFIG -----------------
MODEL_NAME = os.environ.get(
    "BASE_MODEL",
    "/mnt/TPC_LLMAgent/data/models/llama3_8b_instruct_ms/LLM-Research/Meta-Llama-3-8B-Instruct"
)
DATA_DIR   = "/mnt/TPC_LLMAgent/data/packed_dataset"   # already built with [SYSTEM]/[USER]/[ASSISTANT]
OUTPUT_DIR = "/mnt/TPC_LLMAgent/outputs/llama3_8b_lora"

USE_4BIT   = True          # QLoRA
BF16       = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
FP16       = not BF16
EPOCHS     = 2             # start with 2 (bigger dataset); extend if needed
LR         = 1.5e-4        # slightly gentler to stabilize float emission
BATCH      = 1
GRAD_ACC   = 16
MAX_LEN    = 2048
LOG_STEPS  = 20

# Llama-3 assistant header (prefix immediately before assistant content)
LLAMA3_ASSISTANT_PREFIX = "<|start_header_id|>assistant<|end_header_id|>\n\n"

SYSTEM = (
    "You are a strict information extractor for public transit requests. "
    "Return JSON only (no extra text). Use keys exactly: start_stop, end_stop, requested_arrival_time, "
    "and a nested 'scores' with keys: accessibility, crowdedness, safety, sightseeing. "
    "All scores must be decimals in [0,1] with exactly two digits after the decimal (e.g., 0.44)."
)
# ------------------------------------------------

def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if BF16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

def target_modules_for_llama():
    return ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]

def parse_instr_and_gold(txt: str):
    # Packed format in your dataset:
    # <s>[SYSTEM]...[/SYSTEM]\n[USER]\nINSTR\n[/USER]\n[ASSISTANT]\nGOLD_JSON
    inst = txt.split("[USER]\n", 1)[1].split("\n[/USER]", 1)[0]
    gold = txt.split("[ASSISTANT]\n", 1)[1]
    return inst, gold

def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    ds = load_from_disk(DATA_DIR)
    train_raw, eval_raw = ds["train"], ds["validation"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Map packed text -> native Llama-3 chat template text
    def to_chat(example):
        inst, gold = parse_instr_and_gold(example["text"])
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user",   "content": inst},
            {"role": "assistant", "content": gold},
        ]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": chat}

    train_ds = train_raw.map(to_chat, remove_columns=train_raw.column_names)
    eval_ds  = eval_raw.map(to_chat,  remove_columns=eval_raw.column_names)

    if USE_4BIT:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=get_bnb_config(),
            device_map="auto",
            trust_remote_code=True
        )
        model = prepare_model_for_kbit_training(model)   # QLoRA: ensures grads flow with checkpointing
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
        target_modules=target_modules_for_llama()
    )
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    # Compute loss only on assistant portion
    collator = DataCollatorForCompletionOnlyLM(
        response_template=LLAMA3_ASSISTANT_PREFIX,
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
        packing=False,                 # required with CompletionOnly collator
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()
