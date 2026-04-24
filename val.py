import torch
import random
import re
import ast
import copy
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


BASE_MODEL_ID = "google/gemma-3-270m-it"
ADAPTER_PATH = "medgemma-simple-test/checkpoint-1047" # Your saved model folder
DATASET_ID = "champ7/my_ds_full"

MAX_PROMPT_LIMIT = 8192  
MAX_GEN_LIMIT = 8192      

def dict_to_string(d):
    values = [str(v) for v in d.values() if str(v).lower() != 'nan' and str(v).strip() != '']
    return " | ".join(values)

def process_messages(example):
    new_messages = copy.deepcopy(example["messages"])
    for msg in new_messages:
        content = msg["content"]
        target_match = re.search(r"Map the given lab term - (\{.*?\}) to any", content)
        if target_match:
            try: content = content.replace(target_match.group(1), dict_to_string(ast.literal_eval(re.sub(r'\bnan\b', '"nan"', target_match.group(1)))))
            except: pass
        list_match = re.search(r"The LOINC lab terms are (\[.*\])", content)
        if list_match:
            try:
                loinc_list = ast.literal_eval(re.sub(r'\bnan\b', '"nan"', list_match.group(1)))
                content = content.replace(list_match.group(1), "\n" + "\n".join([f"- {dict_to_string(d)}" for d in loinc_list]))
            except: pass
        msg["content"] = content
    return {"messages": new_messages}

def run_validation_audit():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    # 3. Find a suitable datapoint from test set
    print(f"[INFO] Scanning test data for a sample < {MAX_PROMPT_LIMIT} tokens...")
    raw_test_ds = load_dataset(DATASET_ID, split="train").train_test_split(test_size=0.1, seed=42)["test"]
    
    # Process/Debloat first
    clean_test_ds = raw_test_ds.map(process_messages)
    
    valid_samples = []
    for i in range(len(clean_test_ds)):
        prompt_text = tokenizer.apply_chat_template(clean_test_ds[i]["messages"][:-1], tokenize=False, add_generation_prompt=True)
        length = len(tokenizer.encode(prompt_text))
        if length < MAX_PROMPT_LIMIT:
            valid_samples.append((clean_test_ds[i], length))
    
    if not valid_samples:
        print("No samples found under the token limit!")
        return

    # Randomly pick one
    sample, p_length = random.choice(valid_samples)
    print(f"[INFO] Selected sample with prompt length: {p_length} tokens")
    prompt_text = tokenizer.apply_chat_template(sample["messages"][:-1], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    stop_token_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_GEN_LIMIT*2, 
            eos_token_id=stop_token_ids,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False # Fixed: Removed temperature=0.0 since do_sample is False
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    decoded_output = tokenizer.decode(generated_ids, skip_special_tokens=False)
    print(f"\n[PROMPT SUMMARY]: {prompt_text[:200]}...")
    print(f"\n[MODEL RESPONSE]:\n{decoded_output}")

    last_token = generated_ids[-1].item()
    num_gen = len(generated_ids)

    
#check if the completion ends with <end_of_sentence> if then it is success else fail
if __name__ == "__main__":
    run_validation_audit()
