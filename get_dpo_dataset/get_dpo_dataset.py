import json
import time
import random
import requests
from tqdm import tqdm

# ================= CONFIGURATION =================
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2" 
OUTPUT_FILE = "dpo_dataset_new_llama.jsonl"
TARGET_ROW_COUNT = 501

DOMAINS = [
    "Python Coding & Debugging", "Creative Writing", "Professional Emails",
    "History Facts", "Physics & Science", "Logic Puzzles", "Philosophy",
    "Resume Advice", "Cooking & Recipes", "Travel Planning", "Tech Support",
    "Literary Analysis", "Marketing Copy", "Mental Health Support", "Trivia",
    "SQL Queries", "Excel Formulas", "Language Translation", "Debate Arguments"
]

# ================= OLLAMA CALL FUNCTION =================
def generate_batch_local(domain, n=5):
    prompt = f"""
    You are an expert dataset creator.
    Generate {n} diverse DPO training examples for: "{domain}".
    
    Return ONLY a raw JSON list. No intro text.
    Format:
    [
      {{"prompt": "User question...", "chosen": "Good answer with reasonable explanations like a chatbot (such as ChatGPT, Gemini) style answers. There should never be one word or one sentence answer...
      For example, a response like:
      That is a brilliant question..... or Sure, let me help you with that..... or other kinds of header
      
      (Then you can move on with answering the question with explanations)", "rejected": "Bad answer..."}}
    ]
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.7, "num_ctx": 4096}
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        content = response.json()['message']['content']
        return json.loads(content)
    except Exception as e:
        # print(f"Error with domain '{domain}': {e}")
        return []

# ================= MAIN LOOP =================
existing_data = []
current_count = 0

print(f"Starting Local Generation with {MODEL_NAME}...")
pbar = tqdm(total=TARGET_ROW_COUNT)

while current_count < TARGET_ROW_COUNT:
    random.shuffle(DOMAINS)
    
    for domain in DOMAINS:
        if current_count >= TARGET_ROW_COUNT: break
            
        raw_data = generate_batch_local(domain, n=5)
        
        # --- FIX: DATA SANITIZER ---
        # 1. Handle if model returns a Dict instead of List (e.g. {"items": [...]})
        if isinstance(raw_data, dict):
            # Try to find the list inside the values
            found_list = False
            for value in raw_data.values():
                if isinstance(value, list):
                    raw_data = value
                    found_list = True
                    break
            if not found_list: continue # Skip if no list found

        # 2. Handle if model returned None or empty
        if not isinstance(raw_data, list):
            continue

        valid_items = []
        for item in raw_data:
            # 3. Ensure every item is actually a Dictionary
            if not isinstance(item, dict): 
                continue
            
            # 4. Ensure it has the required keys
            if "prompt" in item and "chosen" in item and "rejected" in item:
                item['system'] = "You are a helpful, intelligent assistant."
                valid_items.append(item)
        
        # --- END FIX ---

        if valid_items:
            existing_data.extend(valid_items)
            
            # Update counts
            batch_size = len(valid_items)
            current_count += batch_size
            pbar.update(batch_size)
            
            # Save
            with open(OUTPUT_FILE, 'w') as f:
                for entry in existing_data:
                    f.write(json.dumps(entry) + "\n")

pbar.close()
print(f"\n✅ COMPLETE! Saved {len(existing_data)} rows to {OUTPUT_FILE}")