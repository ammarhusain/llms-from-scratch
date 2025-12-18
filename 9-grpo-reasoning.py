from llms_rasbt_repo import GPTModel
from llms_from_scratch_utils import (GPT_MODEL_CONFIGS, BASE_GPT_CONFIG, 
                                    generate, generate_text_greedy, query_ollama)

import torch, tiktoken
import os
import sys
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

tokenizer = Qwen3Tokenizer()

# tokenizer = tiktoken.get_encoding("gpt2")

THINK_START = "<think>"
THINK_END = "</think>"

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

def load_file(file_path):
    """Load JSON data from file."""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data

def format_input_gpt2(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text + f"\n\n### Response:\n"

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

def custom_collate_fn(batch, pad_token_id=151643, allowed_max_length=None):
    """
    Custom collate function for GRPO batching.
    Pads tokenized prompts to the max length in the batch.

    Args:
        batch: List of dataset items
        pad_token_id: Token ID to use for padding
        allowed_max_length: Maximum sequence length (truncate if longer)

    Returns:
        Dictionary with padded prompts and metadata
    """
    batch_data = {
        "prompt_tokens": [],
        "prompt_mask": [],
        "prompts": [],  # Keep original strings
        "items": []  # Keep original items for reward computation
    }

    # Determine the longest sequence to set a common padding length
    max_length = 0
    if batch:
        max_length = max(len(item['prompt_tokens']) for item in batch)

    # Process each item in batch
    for item in batch:
        prompt_tokens = item['prompt_tokens']
        padded = prompt_tokens + [pad_token_id] * (max_length - len(prompt_tokens))
        mask = torch.ones(len(padded)).bool()

        # Set mask for padding tokens to false
        mask[len(prompt_tokens):] = False

        batch_data["prompt_tokens"].append(torch.tensor(padded))
        batch_data["prompt_mask"].append(mask)
        batch_data["prompts"].append(item['prompt'])
        batch_data["items"].append(item)

    # Stack tensors
    batch_data["prompt_tokens"] = torch.stack(batch_data["prompt_tokens"])
    batch_data["prompt_mask"] = torch.stack(batch_data["prompt_mask"])

    # Apply max length truncation if specified
    if allowed_max_length is not None:
        batch_data["prompt_tokens"] = batch_data["prompt_tokens"][:, :allowed_max_length]
        batch_data["prompt_mask"] = batch_data["prompt_mask"][:, :allowed_max_length]

    return batch_data

#############################################
## Reward Model functions ##
#############################################

def extract_reasoning_content(generated_text: str) -> str:
    "Extract content between <think> ... </think> tags"
    match = re.search(fr"{THINK_START}(.*?){THINK_END}", generated_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def extract_final_answer(generated_text: str) -> str:
    "Look for ### Final: patter after </think>"
    match = re.search(r"### Final:\s*(.+?)(?:\n|$)", generated_text)
    if match:
        return match.group(1).strip()
    return None

def extract_reasoning_steps(generated_text: str) -> str:
   "count reasoning steps within <think> tags"
   reasoning = extract_reasoning_content(generated_text)
   if reasoning:
     steps = re.findall(r"Step \d+:", reasoning)
     return len(steps)
   return 0

def compute_reasoning_length_bonus(reasoning_text: str, min_length: int = 15, max_length: int = 75) -> float:
    if not reasoning_text:
        return 0.0
    l = len(reasoning_text)
    if l < min_length:
        return 0.0
    if l > max_length:
        return 1.0
    # linearly interpolate
    return (l - min_length) / (max_length - min_length)

def reasoning_trace_math(reasoning_text: str) -> float:
    "just checks if the reasoning traces has math operators and numbers"
    if not reasoning_text:
        return 0.0

    has_numbers = bool(re.search(r'\d+', reasoning_text))
    has_ops = bool(re.search(r'[+\-x%÷*=/]', reasoning_text))

    if has_numbers and has_ops:
        return 1.0
    elif has_numbers:
        return 0.5
    else:
        return 0.0

def get_similarity_measure(generated_text: str, formatted_data: Dict) -> float:
    """
    Compute similarity using token-level F1 score.
    More fine-grained than BERT embeddings, prevents mode collapse.
    """
    exp = f"<think> {formatted_data['reasoning_trace']} </think>\n### Final: {formatted_data['final_answer']}"

    # Tokenize (simple whitespace split, lowercased)
    gen_tokens = set(generated_text.lower().split())
    exp_tokens = set(exp.lower().split())

    if not gen_tokens or not exp_tokens:
        return 0.0

    # Token-level precision and recall
    intersection = gen_tokens & exp_tokens
    precision = len(intersection) / len(gen_tokens)
    recall = len(intersection) / len(exp_tokens)

    # F1 score
    if precision + recall == 0:
        return 0.0

    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def compute_reasoning_reward(generated_text: str, formatted_data: Dict) -> float:
    # max reward of 100.0
    reward = 0.0

    pred_ans = extract_final_answer(generated_text)
    if pred_ans and pred_ans == formatted_data['final_answer']:
        reward += 40.0

    num_steps = extract_reasoning_steps(generated_text)
    if num_steps > 0 and num_steps < 4:
        reward += 5.0
    
    reasoning_content = extract_reasoning_content(generated_text)
    # reward += (5.0 * compute_reasoning_length_bonus(reasoning_content))
    reward += 40.0 * get_similarity_measure(generated_text, formatted_data)

    if reasoning_content is not None:
        reward += (5.0 * reasoning_trace_math(reasoning_content))

    has_think_tags = THINK_START in generated_text and THINK_END in generated_text
    if has_think_tags:
        reward += 5.0
    has_final_tag = "### Final:" in generated_text
    if has_final_tag:
        reward += 5.0


    return reward

#############################################
## GRPO stuff
#############################################
def sample_completion_with_logprobs(model, prompt: str, max_new_tokens: int = 75,
                                    temperature: float = 1.0, top_p: float = 1.1, device = torch.device("cpu")) -> Tuple[str, float]:

    model.eval()

    # 1 - tokenize prompt
    input_ids = tokenizer.encode(prompt, allowed_special={'<|endoftext|>'})
    input_tensor = torch.tensor([input_ids]).to(device)

    generated_ids = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            # 2 - forward pass to get logits
            logits = model(input_tensor)[:,-1,:] # shape: (batch_size, vocab_size) -> picks the last tensor to sample the next word from

            # 3 - apply temperature scaling
            probs = F.softmax(logits / temperature, dim=-1)

            # 4 - apply top-p (nucleus) sampling
            if top_p < 1.0:
                # Sort probabilities in descending order
                sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

                # Compute cumulative probabilities
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p

                # Shift the indices to the right to keep the first token above the threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                # Create a mask in the original order by scattering
                indices_to_remove = torch.zeros_like(probs, dtype=torch.bool)
                indices_to_remove.scatter_(1, sorted_indices, sorted_indices_to_remove)

                # Zero out the probabilities of tokens to remove
                probs = probs.masked_fill(indices_to_remove, 0.0)

                # Renormalize the probabilities (add small epsilon to avoid division by zero)
                probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)

            # 5 - sample next token
            next_token = torch.multinomial(probs, num_samples=1)

            # 6 - accumulate token
            generated_ids.append(next_token.item())

            # 7 - append token for next iteration
            input_tensor = torch.cat([input_tensor, next_token], dim=1)

            # stop with eos token
            if next_token.item() == tokenizer.eot_token:
                break

    completion_text = tokenizer.decode(generated_ids)
    return completion_text


def compute_kl_divergence(policy_model, reference_model, prompt: str, completion: str, device = torch.device("cpu")) -> float:

    # 1 - combine prompt & completion
    full_text = prompt + completion
    input_ids = tokenizer.encode(full_text, allowed_special={'<|endoftext|>'})

    if len(input_ids) == 0:
        return 0.0

    input_tensor = torch.tensor([input_ids]).to(device)

    # 2 - get logits from both models
    with torch.no_grad():
        policy_logits = policy_model(input_tensor)
        reference_logits = reference_model(input_tensor)

    # 3 - figure out which tokens are completion only
    completion_ids = tokenizer.encode(completion, allowed_special={'<|endoftext|>'})
    completion_len = len(completion_ids)

    if completion_len == 0:
        return 0.0

    # logits ar position i predict token i+1, so we slice [-completion_len-1 : -1]
    policy_logprobs = F.log_softmax(policy_logits[:, -completion_len-1:-1, :], dim=-1)
    reference_logprobs = F.log_softmax(reference_logits[:, -completion_len-1:-1, :], dim=-1)

    # 4- compute KL divergence
    # KL(p||q) = sum_x( p(x) * (log p(x) - log q(x)))
    policy_probs = policy_logprobs.exp() # converts log probs to probs
    kl = (policy_probs * (policy_logprobs - reference_logprobs)).sum(dim=-1).mean()

    return kl.item()

def compute_log_probs_gradient(policy_model, prompt: str, completion: str, tokenizer, device) -> torch.Tensor:
    # computes the gradients of the sampled tokens
    full_text = prompt + completion
    input_ids = tokenizer.encode(full_text, allowed_special={'<|endoftext|>'})

    input_tensor = torch.tensor([input_ids]).to(device)

    # get logits WITH gradients for these sequence of tokens
    logits = policy_model(input_tensor)

    # figure out the completion only tokens to mask out the input
    completion_ids = tokenizer.encode(completion, allowed_special={'<|endoftext|>'})
    completion_len = len(completion_ids)

    # logits at position i predicts token i+1
    # so we offset one back because thats where the completions start
    logits_for_completion = logits[:,-completion_len-1:-1,:] # (1, completion_len, vocab_size)

    log_probs = F.log_softmax(logits_for_completion, dim=-1) # (1, completion_len, vocab_size)

    # gather the log probabilities of the actual tokens that were generated
    # (1, completion_len) where each element is the log prob per completion token
    completion_tensor = torch.tensor(completion_ids).unsqueeze(0).to(device) # (1, completion_len)
    selected_log_probs = log_probs.gather(index=completion_tensor.unsqueeze(-1), dim=-1).squeeze(-1) 

    # sum across the entire sequence
    log_probs_sum = selected_log_probs.sum()

    return log_probs_sum

def compute_grpo_loss(policy_model, reference_model, batch, group_size: int = 8, beta_kl: float = 0.1, device = torch.device("cpu")) -> Tuple[torch.Tensor, Dict]:
    """
    Compute GRPO loss for a batch from DataLoader.

    Args:
        policy_model: Policy model to train
        reference_model: Frozen reference model
        batch: Batch dictionary from DataLoader with 'prompts' and 'items'
        group_size: Number of completions to generate per prompt
        beta_kl: KL penalty coefficient
        device: Device to use

    Returns:
        (loss, metrics)
    """
    prompts = batch['prompts']
    items = batch['items']

    total_loss = 0.0
    all_rewards = []
    all_advantages = []
    all_kls = []

    for i, prompt in enumerate(prompts):
        item = items[i]

        # Generate multiple completions for this prompt
        completions = []
        completion_set = set()
        for i in range(group_size):
            ctr = 0
            # resample 10 times if the completion is already in the set
            while True:
                temp = random.uniform(0.8, 1.4)
                # top_p = random.uniform(0.85, 0.95)  # Vary top_p for diversity
                completion_text = sample_completion_with_logprobs(
                    policy_model, prompt, temperature=temp, 
                    max_new_tokens=200, device=device
                )
                ctr += 1
                if completion_text not in completion_set or ctr > 10:
                    break
            completion_set.add(completion_text)
            completions.append(completion_text)

        # Compute rewards & KL divergences
        rewards = []
        log_probs = []
        kls = []

        for completion_text in completions:
            # compute log_probs with gradients for sampled text
            log_prob = compute_log_probs_gradient(policy_model, prompt, completion_text, device)

            with torch.no_grad():
                # compute kl divergence
                # its just a regularization penalty term so dont need gradients for it
                # simply informs how far the policy is to the reference
                kl = compute_kl_divergence(policy_model, reference_model, prompt, completion_text, device=device)

                # compute reward using the verifiers we setup
                reward = compute_reasoning_reward(completion_text, item)

            rewards.append(reward)
            log_probs.append(log_prob)
            kls.append(kl)

        # convert lists of arrays into tensors
        log_probs_tensor = torch.stack(log_probs)

        rewards_tensor = torch.tensor(rewards).to(device)
        kls_tensor = torch.tensor(kls).to(device)

        # Group normalization to compute baseline -- key innovation of GRPO
        if len(rewards) > 1 and rewards_tensor.std() > 1e-8:
            advantages = (rewards_tensor - rewards_tensor.mean()) / (rewards_tensor.std() + 1e-8)
        else:
            # fallback if all rewards are identical
            print(f"all rewards are identical: {rewards_tensor.tolist()[0]}")
            print(f"completions {len(completion_set)} : {completion_set}")
            print(f"prompt: {prompt}")
            advantages = torch.zeros_like(rewards_tensor)
            # print(f"completions:")
            # for c in completions:
            #     print(c)
            # advantages = rewards_tensor

        # Compute Policy Gradient Loss
        # loss = -E[advantage * log pi(y|x)]
        # the detach ensures that advantages are treated as constants for gradient computation
        # gradients should only come from log_probs
        policy_loss = -(advantages.detach() * log_probs_tensor).mean()

        # Add KL penalty
        kl_loss = beta_kl * kls_tensor.mean()

        # print(f"policy_loss {policy_loss} --- kl_loss {kl_loss}")
        # print(f"adv {advantages} --- rew {rewards_tensor.tolist()}")
        # print(f"log-probs {log_probs_tensor.tolist()}")
        # final loss
        loss = policy_loss + kl_loss

        total_loss += loss
        all_rewards.extend(rewards)
        all_advantages.extend(advantages.tolist())
        all_kls.extend(kls)

    avg_loss = total_loss / len(prompts)

    # metrics for monitoring
    # Convert to tensors first, then to scalars to handle mixed types
    avg_reward = torch.tensor(all_rewards).mean().item() if all_rewards else 0.0
    avg_kl = torch.tensor(all_kls).mean().item() if all_kls else 0.0

    metrics = {
        'loss': avg_loss.item(),
        'avg_reward': avg_reward,
        'avg_advantage': sum(all_advantages) / len(all_advantages) if all_advantages else 0.0,
        'avg_kl': avg_kl,
        'reward_std': torch.tensor(all_rewards).std().item() if all_rewards else 0.0
    }

    return avg_loss, metrics

#############################################

def train_grpo_epoch(policy_model, reference_model, train_loader, val_loader, optimizer, device, beta_kl=0.1, group_size=8):
    """
    Train one epoch of GRPO.

    Args:
        policy_model: Policy model to train
        reference_model: Frozen reference model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        optimizer: Optimizer
        device: Device to use
    """
    policy_model.train()
    epoch_metrics = {
        'loss':[],
        'reward':[],
        'kl':[]
    }
    max_grad_norm = 1.0
    # accumulate gradients to make updates with more samples
    gradient_accumulation_steps = 4
    optimizer.zero_grad()

    for batch_idx, batch in tqdm(enumerate(train_loader), desc='Batch Iterations'):
        # Move batch tensors to device
        batch['prompt_tokens'] = batch['prompt_tokens'].to(device)
        batch['prompt_mask'] = batch['prompt_mask'].to(device)

        loss, metrics = compute_grpo_loss(policy_model, reference_model, batch, device=device, beta_kl=beta_kl, group_size=group_size)

        # scale loss by accumulation steps so the effective learning rate stays the same
        loss = loss /gradient_accumulation_steps
        loss.backward()

        # only update weights every N batches
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

        epoch_metrics['loss'].append(metrics['loss'])
        epoch_metrics['reward'].append(metrics['avg_reward'])
        epoch_metrics['kl'].append(metrics['avg_kl'])

        if (batch_idx + 1) % 25 == 0:
            print(f"Batch {batch_idx+1}/{len(train_loader)}: "
            f"Loss={metrics['loss']:.3f}, "
            f"Reward={metrics['avg_reward']:.3f}, "
            f"KL={metrics['avg_kl']:.4f}"
            )

    # Handle remaining accumulated gradients
    if (batch_idx + 1) % gradient_accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

    policy_model.eval()
    print("Evaluating policy model on validation set")

    # Evaluate on validation set
    val_losses = []
    val_rewards = []
    val_kls = []

    with torch.no_grad():
        for batch in val_loader:
            # Move batch tensors to device
            batch['prompt_tokens'] = batch['prompt_tokens'].to(device)
            batch['prompt_mask'] = batch['prompt_mask'].to(device)

            _, val_metrics = compute_grpo_loss(policy_model, reference_model, batch, device=device, beta_kl=beta_kl, group_size=group_size)
            val_losses.append(val_metrics['loss'])
            val_rewards.append(val_metrics['avg_reward'])
            val_kls.append(val_metrics['avg_kl'])

    avg_val_metrics = {
        'loss': sum(val_losses) / len(val_losses),
        'avg_reward': sum(val_rewards) / len(val_rewards),
        'avg_kl': sum(val_kls) / len(val_kls)
    }
    pprint.pprint(avg_val_metrics)

    return {
        k: sum(v) /len(v) if v else 0.0
        for k,v in epoch_metrics.items()
    }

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
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)"
    )
    parser.add_argument(
        "--group_k",
        type=int,
        default=8,
        help="Number of samples per group (default: 8)"
    )
    parser.add_argument(
        "--beta_kl",
        type=float,
        default=0.2,
        help="Penalty for deviating from the reference model (default: 0.2)"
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
    args = parser.parse_args()

    data = load_file('9-reasoning-data/reasoning-data.json')
    print(f"Loaded dataset {len(data)}")
    train_dataset = ReasoningDataset(data[:500], tokenizer)
    val_dataset = ReasoningDataset(data[500:550], tokenizer)
    test_dataset = ReasoningDataset(data[550:650], tokenizer)

    # Create DataLoaders
    customized_collate_fn = partial(
        custom_collate_fn,
        allowed_max_length=4096
    )

    batch_size = 4
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )

    torch.manual_seed(123)

    print(f"Loading base model: {args.base_model}")

    # Extract directory and filename from the full path
    model_filename = os.path.basename(args.base_model)
    base_name = os.path.splitext(model_filename)[0]  # Remove .pth extension

    # BASE_GPT_CONFIG.update(GPT_MODEL_CONFIGS["gpt2-medium (355M)"])
    # policy_model = GPTModel(BASE_GPT_CONFIG)

    QWEN3_CONFIG = get_qwen3_config("0.6B")
    policy_model = Qwen3Model(QWEN3_CONFIG)

    policy_model.load_state_dict(torch.load(args.base_model, weights_only=True))
    policy_model.to(device)
    print(f"Policy model moved to {device}")

    # Create reference model (frozen copy)
    print("Creating reference model (frozen copy)...")
    reference_model = deepcopy(policy_model)
    reference_model.to(device)
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False
    print(f"Reference model moved to {device}")


    # Setup logging to file
    log_filename = f"{args.out_dir}/{base_name}-grpo_log.txt"
    logger = TeeLogger(log_filename)
    sys.stdout = logger
    print(f"\n{'='*60}")
    print(f"Logging to file: {log_filename}")
    print(f"{'='*60}\n")

    model_name = f"{args.prefix}{base_name}-grpo"
    if args.group_k != 8:
        model_name += f"-k{args.group_k}"
    if args.beta_kl != 0.2:
        model_name += f"-bkl{args.beta_kl}"

    # Setup optimizer
    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=1e-5,
        weight_decay=0.01
    )

    print(f"\nStarting GRPO training for {args.epochs} epochs...")
    print(f"Beta KL: {args.beta_kl}, Group K: {args.group_k}")

    for epoch in range(args.epochs):
        start_time = time.time()
        print(f"Epoch {epoch} / {args.epochs}")

        metrics = train_grpo_epoch(policy_model, reference_model, train_loader, val_loader, 
                                optimizer, device, beta_kl=args.beta_kl, group_size=args.group_k)

        # Warning if KL too high
        if metrics['kl'] > 0.75:
            print(f"  ⚠️ WARNING: KL divergence is high ({metrics['kl']:.4f})")
        pprint.pprint(f"Epoch {epoch}, time {(time.time() - start_time) / 60:.2f}, metrics : {metrics}")

        epoch_model_file = f"{args.out_dir}/{model_name}_e{epoch+1}.pth"
        torch.save(policy_model.state_dict(), epoch_model_file)
        print(f"Model saved to {epoch_model_file}")


    # Cleanup: restore stdout and close log file
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"Full training log saved to: {log_filename}")
    print(f"{'='*60}")
    sys.stdout = logger.terminal
    logger.close()

if __name__ == "__main__":
    main()