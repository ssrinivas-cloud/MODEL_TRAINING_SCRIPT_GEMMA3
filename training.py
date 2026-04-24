import os
import re
import ast
import copy
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


def dict_to_string(d): # Flatten the input data to single string for GEMMA3 models
    values = [str(v) for v in d.values() if str(v).lower() != 'nan' and str(v).strip() != '']
    return " ".join(values)

# Process data to reduce tokens {,} were considered as a token
def process_messages(example): 
    new_messages = copy.deepcopy(example["messages"])
    for msg in new_messages:
        content = msg["content"]
        target_match = re.search(r"Map the given lab term - (\{.*?\}) to any", content)
        if target_match:
            raw_dict_str = target_match.group(1)
            safe_dict_str = re.sub(r'\bnan\b', '"nan"', raw_dict_str)
            try:
                content = content.replace(raw_dict_str, dict_to_string(ast.literal_eval(safe_dict_str)))
            except: pass
        list_match = re.search(r"The LOINC lab terms are (\[.*\])", content)
        if list_match:
            raw_list_str = list_match.group(1)
            safe_list_str = re.sub(r'\bnan\b', '"nan"', raw_list_str)
            try:
                loinc_list = ast.literal_eval(safe_list_str)
                clean_list = "\n" + "\n".join([f"- {dict_to_string(d)}" for d in loinc_list])
                content = content.replace(raw_list_str, clean_list)
            except: pass

        msg["content"] = content
    return {"messages": new_messages}


def run_finetuning(config):
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"])
    tokenizer.padding_side = "right"
    system_message = config.get("system_message", "")
    has_sys_msg = bool(system_message.strip())
    completion_only = config.get("completion_only_loss", True)
    raw_dataset = load_dataset(config["dataset_id"], split="train")
    clean_dataset = raw_dataset.map(process_messages)

    def tokenize_and_mask(sample): # implements completion_only_loss , tried actually built in method , didn't work
        # Conditionally add system message
        if has_sys_msg:
            full_msgs = [{"role": "system", "content": system_message}] + sample["messages"]
        else:
            full_msgs = sample["messages"]

        # Apply chat templates for the full sequence
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        full_encoded = tokenizer(full_text, truncation=True, max_length=config["max_seq_length"], add_special_tokens=False)
        full_tokens = full_encoded["input_ids"]

        if completion_only:
            # Encode only the prompt to find its length
            prompt_text = tokenizer.apply_chat_template(full_msgs[:-1], tokenize=False, add_generation_prompt=True)
            prompt_encoded = tokenizer(prompt_text, truncation=True, max_length=config["max_seq_length"], add_special_tokens=False)
            prompt_len = len(prompt_encoded["input_ids"])
            
            # Mask out user prompts for completion-only training
            labels = [-100] * prompt_len + full_tokens[prompt_len:]
            labels = labels[:len(full_tokens)] + [-100] * (max(0, len(full_tokens) - len(labels)))
        else:
            # Train on the entire sequence
            labels = full_tokens.copy()

        return {
            "input_ids": full_tokens,
            "attention_mask": full_encoded["attention_mask"],
            "labels": labels[:len(full_tokens)]
        }

    tokenized_data = clean_dataset.shuffle(seed=config["seed"]).map(
        tokenize_and_mask,
        remove_columns=clean_dataset.column_names
    )

    split_data = tokenized_data.train_test_split(test_size=0.1)

    # 3. Model Configuration (LoRA vs QLoRA & Attention)
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    use_qlora = config.get("use_qlora", False)
    use_flash_attention = config.get("use_flash_attention", False)

    
    attn_implementation = "flash_attention_2" if use_flash_attention else "sdpa"

    model_kwargs = {
        "torch_dtype": torch_dtype,
        "device_map": "auto",
        "attn_implementation": attn_implementation
    }

    if use_qlora:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype
        )

    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        **model_kwargs
    )
    
    model.gradient_checkpointing_enable()

    if use_qlora:
        # Prepares the model for k-bit training (only for QLoRA)
        model = prepare_model_for_kbit_training(model)

    # Apply LoRA (Standard or Quantized depending on the base model loaded above)
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["lora_target_modules"],
        bias="none",
        task_type=config["task_type"]
    )
    model = get_peft_model(model, lora_config)

    # 4. Training Arguments
    training_args = SFTConfig(
        output_dir=config["output_dir"],
        max_length=config["max_seq_length"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        learning_rate=config["learning_rate"],
        bf16=(torch_dtype == torch.bfloat16),
        logging_steps=1,
        eval_strategy="no",
        prediction_loss_only=True,
        save_strategy="epoch",
        dataset_kwargs={"skip_prepare_dataset": True}
    )

    # 5. Trainer Initialization & Execution
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=split_data["train"],
        eval_dataset=split_data["test"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model)
    )

    trainer.train()

if __name__ == "__main__":
    my_config = {
        "model_id": "google/gemma-3-270m-it",
        "dataset_id": "champ7/my_ds_full", # to test tiny subset use my_ds alone
        "system_message": "",# if empty this code will not take the system message 
        "use_qlora": True,                       
        "use_flash_attention": False,              
        "completion_only_loss": True, # logic written in tokenize_and_mask() unction that calculates loss only for response and -100 s set for other tokens             
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,
        "max_seq_length": 4096,
        "seed": 42,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "task_type": "CAUSAL_LM",
        "output_dir": "gemma270m-cps",
    }
    
run_finetuning(my_config)
