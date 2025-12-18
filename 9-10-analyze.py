from llms_from_scratch_utils import (GPT_MODEL_CONFIGS, BASE_GPT_CONFIG,
                                    generate, generate_text_greedy, query_ollama)

import torch, tiktoken
import os
import sys
import shutil
from torch.utils.data import Dataset, DataLoader
import json, copy
import re
import pprint
from typing import Dict, Tuple
import torch.nn.functional as F
import argparse
from copy import deepcopy
import time
from tqdm import tqdm
from functools import partial
from transformers import AutoTokenizer, AutoModel
import random
from qwen_from_scratch_utils import Qwen3Tokenizer, get_qwen3_config
from qwen_from_scratch import Qwen3Model
from llms_rl_utils import extract_final_answer, extract_reasoning_steps, compute_reasoning_reward
import torch.nn as nn

tokenizer = Qwen3Tokenizer()

# tokenizer = tiktoken.get_encoding("gpt2")


class QwenWithValueHead(nn.Module):
    "Critic network to predict expected return from state s"
    def __init__(self, qwen_model, config):
        super().__init__()
        self.qwen = qwen_model

        # Value head: maps final hidden state to scalar value
        # We add a small MLP to increase capacity
        # Sigmoid allows exact endpoints (0, 1) to match reward scale
        self.value_head = nn.Sequential(
            nn.Linear(config['emb_dim'], config['emb_dim'] // 2, dtype=torch.bfloat16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config['emb_dim'] // 2, 1, dtype=torch.bfloat16),
            nn.Sigmoid()
        )
        self.config = config

    def forward(self, input_ids):
        return self.qwen(input_ids)

    def get_values(self, qwen_hidden_state):
        # Tanh outputs [-1, 1], scale to [0, 1]
        return self.value_head(qwen_hidden_state).squeeze(-1)

THINK_START = "<think>"
THINK_END = "</think>"

def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"Be concise in your thinking and reasoning and mark the answer with ### Final: "
        f"\n### Instruction:\n{entry['instruction']}\n"
    )
    input_text = f"\n### Input:\n{entry['input']}\n" if entry["input"] else ""

    messages = [
        {"role": "system", "content": instruction_text},
        {"role": "user", "content": input_text}
    ]
    return messages

class TeeLogger:
    """Writes output to both terminal and a log file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # Ensure real-time writing to file

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()

class ReasoningDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

        self.formatted_data = []
        for item in data:
            prompt = tokenizer.apply_chat(format_input(item))
            reasoning_with_tags =f"\n{THINK_START}\n{item['reasoning_trace']}\n{THINK_END}\n### Final: {item['final_answer']}"

            full_text = prompt + reasoning_with_tags

            # Tokenize the prompt
            prompt_tokens = tokenizer.encode(prompt, allowed_special={'<|endoftext|>'})

            self.formatted_data.append({
                'prompt': prompt,  # Keep string for decoding/display
                'prompt_tokens': prompt_tokens,  # Tokenized for batching
                'full_text': full_text,
                'reasoning_trace': item['reasoning_trace'],
                'final_answer': item['final_answer'],
                'reasoning_steps': item['reasoning_steps']
            })

    def __len__(self):
        return len(self.formatted_data)

    def __getitem__(self, idx):
        return self.formatted_data[idx]

def load_file(file_path):
    """Load JSON data from file."""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data

def analyze_model_response(input, output, model_response, judge_model="gpt-oss:20b", ollama_url="http://localhost:11434/api/chat"):
    prompt = (
        f"Given the input `{input}` "
        f"and correct output `{output}` "
        f"score the model's response `{model_response}` "
        f"on a scale of 0 to 100, where 0 is the worst and 100 is the best score. "
        f"The most import judging criteria is whether the model gave the correct '### Final:' answer"
        f"Reserve at least 50 out of 100 points for whether the final answer was correct or not."
        f"You must also judge to make sure that the model response faithfully follows the correct output format which is "
        f"'<think> [step by step reasoning trace where each step is numbered and is succint rather than verbose] </think>\n### Final: [final answer]"
        f"The model response should strictly adhere to the format of the expected output rather than be free wheeling."
        f"Your output should be in the following format: Score: <integer> \nRationale: <explanation>"
    )
    score, rationale = None, None
    try:
        judge_response = query_ollama(prompt, model=judge_model, url=ollama_url)
    except Exception as e:
        print(f"Unable to query ollama: {e}")

    try:
        # Extract score from response
        score_str = judge_response.split("Score: ")[1].split("Rationale:")[0].strip()
        # Handle various formats like "Score: 85" or "Score: 85."
        score = int(score_str.rstrip('.'))
        rationale = judge_response.split("Rationale:")[1].strip() if "Rationale:" in judge_response else ""

    except Exception as e:
        print(f"\nError parsing score for entry: {input[:50]}...")
        print(f"Judge response: {judge_response[:200]}...")

    return score, rationale



def generate_and_save_responses_data_only(model, test_data, section_name, max_new_tokens=75, device=torch.device("cpu"), temp_file=None):
    """
    Generate model responses for test data and return analysis data (without saving).
    Optionally write progress to a temporary file.

    Args:
        model: The trained model
        test_data: List of test data entries
        section_name: Name of the section (e.g., "test", "validation", "train_100")
        max_new_tokens: Maximum tokens to generate per response
        device: Device to use for generation
        temp_file: Optional path to temporary file for progress tracking

    Returns:
        Dictionary containing analysis results
    """
    model.eval()

    test_data_with_responses = []
    all_rewards = []
    correct_answers = 0
    has_reasoning_count = 0
    proper_format_count = 0

    # Initialize temp file with header if specified
    if temp_file:
        with open(temp_file, 'w', encoding='utf-8') as f:
            header = {
                "section_name": section_name,
                "total_entries": len(test_data),
                "started_at": time.time(),
                "format": "One JSON object per line - each line is a progress update with new result"
            }
            f.write(json.dumps(header, ensure_ascii=False) + '\n')

    with torch.no_grad():
        # tqdm to show progress
        for i, entry in enumerate(tqdm(test_data, desc="Generating responses")):
            input_txt = tokenizer.apply_chat(format_input(entry))
            generated_text = generate(
                model=model,
                tokenizer=tokenizer,
                start_context=input_txt,
                max_new_tokens=max_new_tokens,
                context_size=1024,
                eos_id=tokenizer.eot_token,
                device=device
            )

            # strip out the input stuff
            generated_text = (
                generated_text[len(input_txt):]
                .replace("### Response:", "")
                .strip()
            )

            # Check answer
            predicted = extract_final_answer(generated_text)
            is_correct = predicted == entry['final_answer']
            if is_correct:
                correct_answers += 1

            # Check reasoning
            num_steps = extract_reasoning_steps(generated_text)
            has_reasoning = num_steps > 0
            if has_reasoning:
                has_reasoning_count += 1

            # Check format
            has_tags = THINK_START in generated_text and THINK_END in generated_text
            has_answer = "### Final:" in generated_text
            is_proper_format = has_tags and has_answer
            if is_proper_format:
                proper_format_count += 1

            # Compute reward
            reward = compute_reasoning_reward(generated_text, entry)
            all_rewards.append(reward)

            expected_output = f"<think> {entry['reasoning_trace']} </think>\n### Final: {entry['final_answer']}"

            # analyze response using a judge model
            judge_score, judge_rationale = analyze_model_response(input_txt, expected_output, generated_text)

            entry_with_response = entry.copy()
            entry_with_response['model_response'] = generated_text
            entry_with_response['s_predicted_answer'] = predicted
            entry_with_response['s_is_correct'] = is_correct
            entry_with_response['s_num_reasoning_steps'] = num_steps
            entry_with_response['s_has_proper_format'] = is_proper_format
            entry_with_response['s_reward'] = reward
            entry_with_response['s_judge'] = judge_score
            entry_with_response['s_judge_rationale'] = judge_rationale

            test_data_with_responses.append(entry_with_response)

            # Write progress to temp file if specified (append-only)
            if temp_file:
                # Calculate current statistics for progress
                current_rewards = [r for r in all_rewards if r is not None]
                current_avg_reward = sum(current_rewards) / len(current_rewards) if current_rewards else 0.0

                # Create a single entry with progress info and the new result
                temp_entry = {
                    "timestamp": time.time(),
                    "progress": f"{i+1}/{len(test_data)}",
                    "current_stats": {
                        "processed_entries": i + 1,
                        "correct_answers": correct_answers,
                        "accuracy": correct_answers / (i + 1),
                        "has_reasoning": has_reasoning_count,
                        "proper_format": proper_format_count,
                        "average_reward": current_avg_reward
                    },
                    "new_result": entry_with_response
                }

                # Append to file (one JSON object per line)
                with open(temp_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(temp_entry, ensure_ascii=False) + '\n')

    # Calculate statistics
    valid_rewards = [r for r in all_rewards if r is not None]
    if valid_rewards:
        avg_reward = sum(valid_rewards) / len(valid_rewards)
        min_reward = min(valid_rewards)
        max_reward = max(valid_rewards)
    else:
        avg_reward = min_reward = max_reward = 0.0

    # Structure output with summary and detailed results
    analysis_output = {
        "summary": {
            "section_name": section_name,
            "total_entries": len(test_data),
            "correct_answers": correct_answers,
            "accuracy": correct_answers / len(test_data) if len(test_data) > 0 else 0.0,
            "has_reasoning": has_reasoning_count,
            "proper_format": proper_format_count,
            "average_reward": avg_reward,
            "min_reward": min_reward,
            "max_reward": max_reward
        },
        "detailed_results": test_data_with_responses
    }

    # Print summary
    print(f"\n{section_name.upper()} Section Analysis:")
    print(f"  Total entries: {len(test_data)}")
    print(f"  Correct answers: {correct_answers}/{len(test_data)} ({100*correct_answers/len(test_data):.1f}%)")
    print(f"  Has reasoning: {has_reasoning_count}/{len(test_data)} ({100*has_reasoning_count/len(test_data):.1f}%)")
    print(f"  Proper format: {proper_format_count}/{len(test_data)} ({100*proper_format_count/len(test_data):.1f}%)")
    print(f"  Average reward: {avg_reward:.3f}")
    print(f"  Min reward: {min_reward:.3f}")
    print(f"  Max reward: {max_reward:.3f}")

    return analysis_output

def main():
    # Detect device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    parser = argparse.ArgumentParser(description="Train GRPO alignment model")

    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Full path to base model file (e.g., /path/to/gpt2-medium-355M-sft-default.pth)"
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default='/tmp/',
        help="Directory to store results (default: PATH_PREFIX)"
    )

    parser.add_argument(
        "--prefix",
        type=str,
        default='',
        help="Prefix to add to store results (default: '')"
    )

    parser.add_argument(
        "--has-valuehead",
        action="store_true",
        help="Model comes with the value head"
    )
    args = parser.parse_args()

    torch.manual_seed(123)
    print(f"Loading base model: {args.base_model}")
    # Extract directory and filename from the full path
    model_filename = os.path.basename(args.base_model)
    base_name = os.path.splitext(model_filename)[0]  # Remove .pth extension

    data = load_file('9-reasoning-data/reasoning-data.json')
    # base_name += "-darith"
    print(f"Loaded dataset {len(data)}")



    # BASE_GPT_CONFIG.update(GPT_MODEL_CONFIGS["gpt2-medium (355M)"])
    # policy_model = GPTModel(BASE_GPT_CONFIG)

    QWEN3_CONFIG = get_qwen3_config("0.6B")
    policy_model = Qwen3Model(QWEN3_CONFIG)

    if args.has_valuehead:
        cfg = {'emb_dim': 1024}
        policy_with_value = QwenWithValueHead(policy_model, cfg)
        policy_with_value.load_state_dict(torch.load(args.base_model, weights_only=True))
        policy_model = copy.deepcopy(policy_with_value.qwen)
    else:
        policy_model.load_state_dict(torch.load(args.base_model, weights_only=True))
    policy_model.to(device)
    print(f"Policy model moved to {device}")

    # Setup logging to file
    log_filename = f"{args.out_dir}/{base_name}-rl-analyze_log.txt"
    logger = TeeLogger(log_filename)
    sys.stdout = logger
    print(f"\n{'='*60}")
    print(f"Logging to file: {log_filename}")
    print(f"{'='*60}\n")

    print(f"\n{'='*60}")
    print("GENERATING TEST DATA RESPONSES")
    print(f"{'='*60}")

    # Create temporary files for progress tracking
    temp_dir = os.path.join(args.out_dir, f"tmp_{base_name}")
    os.makedirs(temp_dir, exist_ok=True)
    temp_files = {
        "test": os.path.join(temp_dir, f"{base_name}_test_analysis_progress.json"),
        "validation": os.path.join(temp_dir, f"{base_name}_val_analysis_progress.json"),
        "train_100": os.path.join(temp_dir, f"{base_name}_train100_analysis_progress.json")
    }

    print(f"Using temporary directory: {temp_dir}")

    # Generate all three sections
    test_section = generate_and_save_responses_data_only(
        model=policy_model,
        test_data=data[550:650],
        section_name="test",
        max_new_tokens=200,
        device=device,
        temp_file=temp_files["test"]
    )

    val_section = generate_and_save_responses_data_only(
        model=policy_model,
        test_data=data[500:550],
        section_name="validation",
        max_new_tokens=200,
        device=device,
        temp_file=temp_files["validation"]
    )

    train_section = generate_and_save_responses_data_only(
        model=policy_model,
        test_data=data[:50],
        section_name="train_100",
        max_new_tokens=200,
        device=device,
        temp_file=temp_files["train_100"]
    )

    # Consolidate into single file with summaries at top
    consolidated_results = {
        "model_name": base_name,
        "section_summaries": {
            "test": test_section["summary"],
            "validation": val_section["summary"],
            "train_100": train_section["summary"]
        },
        "detailed_results": {
            "test": test_section["detailed_results"],
            "validation": val_section["detailed_results"],
            "train_100": train_section["detailed_results"]
        }
    }

    # Save consolidated file
    consolidated_file = f"{args.out_dir}/{base_name}_ca.json"
    with open(consolidated_file, 'w', encoding='utf-8') as f:
        json.dump(consolidated_results, f, indent=4, ensure_ascii=False)

    # Clean up temporary files and directory
    try:
        shutil.rmtree(temp_dir)
        print(f"Cleaned up temporary directory: {temp_dir}")
    except Exception as e:
        print(f"Warning: Could not clean up temp directory {temp_dir}: {e}")

    # Print overall summary
    print(f"\n{'='*60}")
    print("OVERALL CONSOLIDATED SUMMARY")
    print(f"{'='*60}")
    print(f"Model: {base_name}")
    print(f"Consolidated analysis saved to: {consolidated_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()