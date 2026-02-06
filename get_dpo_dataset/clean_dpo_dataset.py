import json
from tqdm import tqdm

INPUT_FILE = "dpo_dataset_new.jsonl"
OUTPUT_FILE = "dpo_dataset_cleaned_new.jsonl"


try:
    with open(INPUT_FILE, 'r', encoding='utf-8') as infile:
        for i,line in tqdm(enumerate(infile)):
            if not line.strip(): continue
            data = json.loads(line)

            try:
                if 'system' in data: 
                    system = data.get('system', "")
                instruction = data.get("prompt", "")
                chosen = data.get('chosen', "")
                rejected = data.get('rejected', "")

                if not instruction or not chosen:
                    continue

                full_prompt = f"{system}\n\n{instruction}" if system else instruction
                entry = {
                    'prompt' : full_prompt.strip(),
                    'chosen' : chosen,
                    'rejected' : rejected
                }

                with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"Error: {e} in line {i+1}")
except Exception as e:
    print(f"Error: {e}")
print("\nDone")