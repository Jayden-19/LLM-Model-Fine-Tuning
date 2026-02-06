import json
from tqdm import tqdm
import random

LAZY_RESPONSES = [
    "This resume looks fine. I wouldn't change much.",
    "The formatting is acceptable. Good luck with your application.",
    "I have reviewed your resume and it fits the Advocate category.",
    "You listed your skills and experience. It seems standard.",
    "Please check for typos. The rest is okay.",
    "Resume received. It lists your past jobs.",
    "Focus on your experience section. That is all.",
    "This document appears to be a resume."
]




try:
    with open("train_dataset (2).jsonl", 'r', encoding='utf-8') as f:
        for i, line in tqdm(enumerate(f)):
            if i > 499: break

            data = json.loads(line)
            
            try:
                system_msg = data['messages'][0]['content']
                user_resume = data['messages'][1]['content']
                critique = data['messages'][2]['content']

                entry = {
                    "prompt" : f"{system_msg}\n\n{user_resume}",
                    "chosen" : critique,
                    "rejected" : random.choice(LAZY_RESPONSES)
                }
                with open('dpo_dataset_new.jsonl', 'a', encoding='utf-8') as f:
                        f.write(json.dumps(entry) + "\n")
            except (KeyError, IndexError) as e:
                print(f"Error: {e}")
    
except Exception as e:
    print(f"Error: {e}")


