#!/usr/bin/env python3
"""
create_unique_luganda.py
Generate unique English (instruction, response) pairs using Qwen model,
translate both to Luganda using Sunbird model, and save in JSON and TXT formats.
"""

import argparse
import json
import os
import time
import urllib.request
from typing import List, Dict, Tuple, Set

import torch
import transformers
from tqdm import tqdm

# ------------------------------------------------------------------
# 1. CLI
# ------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--num_examples", type=int, default=1000, help="Number of training examples to generate")
parser.add_argument("--alpaca_out", type=str, default="alpaca_unique_lug.json", help="Alpaca format JSON output file")
parser.add_argument("--sharegpt_out", type=str, default="sharegpt_unique_lug.json", help="ShareGPT format JSON output file")
parser.add_argument("--txt_out", type=str, default="luganda_conversations.txt", help="TXT format output file")
args = parser.parse_args()

# ------------------------------------------------------------------
# 2. Sunbird translator
# ------------------------------------------------------------------
print("Loading Sunbird NLLB 8-bit translator...")
try:
    model = transformers.M2M100ForConditionalGeneration.from_pretrained(
        "Sunbird/translate-nllb-1.3b-salt-8bit", device_map="auto"
    )
    tok = transformers.NllbTokenizer.from_pretrained("Sunbird/translate-nllb-1.3b-salt")
    lang = {"eng": 256047, "lug": 256110}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Translation model loaded on device: {device}")
except Exception as e:
    print(f"Error loading translation model: {e}")
    exit(1)

def translate(text: str) -> str:
    """Translate English text to Luganda using Sunbird model"""
    try:
        inputs = tok(text, return_tensors="pt").to(device)
        inputs["input_ids"][0][0] = lang["eng"]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                forced_bos_token_id=lang["lug"],
                max_length=150,
                num_beams=5,
            )
        return tok.batch_decode(out, skip_special_tokens=True)[0]
    except Exception as e:
        print(f"Translation error: {e}")
        return text  # Return original text if translation fails

# ------------------------------------------------------------------
# 3. Qwen model query via Ollama
# ------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:14b"

def query_qwen(prompt: str, role: str = "user") -> str:
    """Query Qwen model via Ollama API"""
    try:
        data = {
            "model": OLLAMA_MODEL,
            "seed": int(time.time()),  # Use timestamp for variety
            "temperature": 0.8,
            "top_p": 0.9,
            "messages": [{"role": role, "content": prompt}]
        }
        payload = json.dumps(data).encode()
        req = urllib.request.Request(OLLAMA_URL, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")
        
        full_response = ""
        with urllib.request.urlopen(req) as r:
            while True:
                line = r.readline().decode()
                if not line:
                    break
                try:
                    response_data = json.loads(line)
                    if "message" in response_data and "content" in response_data["message"]:
                        full_response += response_data["message"]["content"]
                except json.JSONDecodeError:
                    continue
        
        return full_response.strip()
    except Exception as e:
        print(f"Error querying Qwen model: {e}")
        return "Error generating response"

def generate_conversational_pair() -> Tuple[str, str]:
    """Generate a conversational English instruction-response pair using Qwen"""
    conversation_prompts = [
        "Create a natural conversation between a person asking for advice and someone giving helpful guidance. Format as: QUESTION|||ANSWER",
        "Generate a simple question-answer pair about everyday topics like cooking, travel, or hobbies. Format as: QUESTION|||ANSWER", 
        "Create a conversation where someone asks for help with a task and gets a practical response. Format as: QUESTION|||ANSWER",
        "Generate a friendly exchange where someone asks about learning something new. Format as: QUESTION|||ANSWER",
        "Create a conversation about solving a common problem people face. Format as: QUESTION|||ANSWER"
    ]
    
    # Rotate through different conversation types
    prompt_idx = int(time.time()) % len(conversation_prompts)
    prompt = conversation_prompts[prompt_idx]
    
    raw_response = query_qwen(prompt, role="user")
    
    try:
        # Try to split on ||| first
        if "|||" in raw_response:
            instruction, response = map(str.strip, raw_response.split("|||", 1))
        else:
            # Fall back to splitting on newlines
            lines = [line.strip() for line in raw_response.split('\n') if line.strip()]
            if len(lines) >= 2:
                instruction = lines[0]
                response = " ".join(lines[1:])
            else:
                # Generate fallback content
                instruction = "How can I improve my daily routine?"
                response = "Start with small changes like waking up 15 minutes earlier and setting daily goals."
    except Exception:
        # Fallback conversation
        instruction = "What's a good way to stay motivated?"
        response = "Set small, achievable goals and celebrate your progress along the way."
    
    return instruction, response

# ------------------------------------------------------------------
# 4. Build unique conversational dataset
# ------------------------------------------------------------------
print(f"Generating {args.num_examples} unique conversational pairs...")
seen: Set[Tuple[str, str]] = set()
records: List[Dict[str, str]] = []

with tqdm(total=args.num_examples, desc="Creating unique conversational pairs") as pbar:
    attempts = 0
    max_attempts = args.num_examples * 3  # Prevent infinite loops
    
    while len(records) < args.num_examples and attempts < max_attempts:
        attempts += 1
        
        try:
            en_instruction, en_response = generate_conversational_pair()
            
            # Normalize to check for duplicates
            key = (en_instruction.strip().lower(), en_response.strip().lower())
            if key in seen or len(en_instruction.strip()) == 0 or len(en_response.strip()) == 0:
                continue
            
            seen.add(key)
            
            # Translate to Luganda
            lug_instruction = translate(en_instruction)
            lug_response = translate(en_response)
            
            records.append({
                "english_instruction": en_instruction,
                "english_response": en_response,
                "lug_instruction": lug_instruction,
                "lug_response": lug_response,
            })
            
            pbar.update(1)
            time.sleep(0.2)  # Brief pause to avoid overwhelming the API
            
        except Exception as e:
            print(f"Error generating pair {len(records) + 1}: {e}")
            continue

print(f"Successfully generated {len(records)} unique conversational pairs.")

# ------------------------------------------------------------------
# 5. Save in multiple formats
# ------------------------------------------------------------------

# Save Alpaca format JSON (Luganda only)
print(f"Saving Alpaca format to {args.alpaca_out}")
with open(args.alpaca_out, "w", encoding="utf-8") as f:
    alpaca_data = []
    for r in records:
        alpaca_data.append({
            "instruction": r["lug_instruction"],
            "input": "",
            "output": r["lug_response"]
        })
    json.dump(alpaca_data, f, ensure_ascii=False, indent=2)

# Save ShareGPT format JSON (Luganda only)
print(f"Saving ShareGPT format to {args.sharegpt_out}")
with open(args.sharegpt_out, "w", encoding="utf-8") as f:
    sharegpt_data = []
    for r in records:
        sharegpt_data.append({
            "conversations": [
                {"from": "human", "value": r["lug_instruction"]},
                {"from": "gpt", "value": r["lug_response"]}
            ]
        })
    json.dump(sharegpt_data, f, ensure_ascii=False, indent=2)

# Save bilingual Alpaca format JSON (both English and Luganda)
bilingual_alpaca_out = args.alpaca_out.replace('.json', '_bilingual.json')
print(f"Saving bilingual Alpaca format to {bilingual_alpaca_out}")
with open(bilingual_alpaca_out, "w", encoding="utf-8") as f:
    bilingual_alpaca_data = []
    for r in records:
        bilingual_alpaca_data.append({
            "english_instruction": r["english_instruction"],
            "english_output": r["english_response"],
            "luganda_instruction": r["lug_instruction"],
            "luganda_output": r["lug_response"]
        })
    json.dump(bilingual_alpaca_data, f, ensure_ascii=False, indent=2)

# Save bilingual ShareGPT format JSON (both English and Luganda)
bilingual_sharegpt_out = args.sharegpt_out.replace('.json', '_bilingual.json')
print(f"Saving bilingual ShareGPT format to {bilingual_sharegpt_out}")
with open(bilingual_sharegpt_out, "w", encoding="utf-8") as f:
    bilingual_sharegpt_data = []
    for r in records:
        bilingual_sharegpt_data.append({
            "english_conversation": [
                {"from": "human", "value": r["english_instruction"]},
                {"from": "gpt", "value": r["english_response"]}
            ],
            "luganda_conversation": [
                {"from": "human", "value": r["lug_instruction"]},
                {"from": "gpt", "value": r["lug_response"]}
            ]
        })
    json.dump(bilingual_sharegpt_data, f, ensure_ascii=False, indent=2)

# Save TXT format
print(f"Saving TXT format to {args.txt_out}")
with open(args.txt_out, "w", encoding="utf-8") as f:
    for i, r in enumerate(records, 1):
        f.write(f"=== Conversation {i} ===\n")
        f.write(f"English Question: {r['english_instruction']}\n")
        f.write(f"English Answer: {r['english_response']}\n")
        f.write(f"Luganda Question: {r['lug_instruction']}\n")
        f.write(f"Luganda Answer: {r['lug_response']}\n")
        f.write("\n")

print("\nGeneration completed successfully!")
print(f"Generated {len(records)} conversational pairs")
print("Output files:")
print(f"  Alpaca JSON (Luganda): {os.path.abspath(args.alpaca_out)}")
print(f"  ShareGPT JSON (Luganda): {os.path.abspath(args.sharegpt_out)}")
print(f"  Bilingual Alpaca JSON: {os.path.abspath(bilingual_alpaca_out)}")
print(f"  Bilingual ShareGPT JSON: {os.path.abspath(bilingual_sharegpt_out)}")
print(f"  TXT file: {os.path.abspath(args.txt_out)}")