# /mnt/TPC_LLMAgent/agent/models.py
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch

def _bf16_available():
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

def load_chat_model(model_dir: str, four_bit: bool = True):
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if four_bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            model_dir, device_map="auto", quantization_config=bnb, trust_remote_code=True
        )
    else:
        dtype = torch.bfloat16 if _bf16_available() else torch.float16
        mdl = AutoModelForCausalLM.from_pretrained(
            model_dir, device_map="auto", torch_dtype=dtype, trust_remote_code=True
        )
    mdl.eval()
    return tok, mdl

def load_parser_model(base_dir: str, lora_dir: str, four_bit: bool = True):
    tok = AutoTokenizer.from_pretrained(base_dir, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if four_bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_dir, device_map="auto", quantization_config=bnb, trust_remote_code=True
        )
    else:
        dtype = torch.bfloat16 if _bf16_available() else torch.float16
        base = AutoModelForCausalLM.from_pretrained(
            base_dir, device_map="auto", torch_dtype=dtype, trust_remote_code=True
        )
    model = PeftModel.from_pretrained(base, lora_dir).eval()
    return tok, model

def apply_chat_template(tok, messages, add_generation_prompt=True):
    # Works for both Qwen and Llama chat families
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
