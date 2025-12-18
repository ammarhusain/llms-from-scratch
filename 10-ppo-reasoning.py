from llms_from_scratch_utils import (generate, generate_text_greedy, query_ollama)

import torch, tiktoken
import os
import sys
from torch.utils.data import Dataset, DataLoader
import json, copy
import re
import pprint
from typing import Dict, Tuple
import torch.nn.functional as F
import torch.nn as nn
import argparse
from copy import deepcopy
import time
from tqdm import tqdm
from functools import partial
from transformers import AutoTokenizer, AutoModel
import random
from qwen_from_scratch_utils import Qwen3Tokenizer, get_qwen3_config
from qwen_from_scratch import Qwen3Model


# Detect device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

###################################################################
## Dataset stuff
###################################################################

THINK_START = "<think>"
THINK_END = "</think>"

def load_file(file_path):
    """Load JSON data from file."""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data

def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately solves the problem given to you."
        f"Be concise in your thinking using not more than 100 or so words."
        f"Use step by step thinking with simple equations whenever possible"
        f"DO NOT OVERTHINK - these problems are simple and not trick questions."
        f"You must mark the answer in the end with ### Final: "
        f"\n### Instruction:\n{entry['instruction']}\n"
    )
    input_text = f"\n### Input:\n{entry['input']}\n" if entry["input"] else ""

    messages = [
        {"role": "system", "content": instruction_text},
        {"role": "user", "content": input_text}
    ]
    return messages

# compute the mean of a list of dictionaries by their keys
from collections import defaultdict

def mean_dicts(dicts):
    """
    Computes the mean of a list of dictionaries by their keys.
    Assumes all dicts have the same keys and all values are numbers.
    """
    if not dicts:
        return {}
    sums = defaultdict(float)
    counts = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            sums[k] += v
            counts[k] += 1
    return {k: sums[k] / counts[k] for k in sums}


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
                'reasoning_steps': item['reasoning_steps'],
                'expected_response': reasoning_with_tags
            })


    def __len__(self):
        return len(self.formatted_data)

    def __getitem__(self, idx):
        return self.formatted_data[idx]

######################################################################
## Crux of PPO
######################################################################
from llms_rl_utils import compute_kl_divergence, compute_log_probs_gradient, sample_completion_with_logprobs
from llms_rl_utils import compute_reasoning_reward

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

def pretrain_value_head(policy_with_value, dataset, optimizer_value, tokenizer, epochs=3):
    for p in policy_with_value.qwen.parameters():
        p.requires_grad = False
    
    grad_acc_steps = 10

    for e in range(epochs):
        value_losses = []
        # shuffle dataset
        optimizer_value.zero_grad()

        shuffled_dataset = list(dataset)
        random.shuffle(shuffled_dataset)
        for i, item in enumerate(shuffled_dataset):
            # randomly take ground truth or sample from model
            # 15% of the time create garbled text anywhere between 10 to 200 characters - use the same random number
            rnd = random.random()
            if  rnd < 0.50:
                _, generated_ids = sample_completion_with_logprobs(policy_with_value.qwen, input_ids=item['prompt_tokens'], device=device)
                full_ids = item['prompt_tokens'] + generated_ids
                reward_value = compute_reasoning_reward(tokenizer.decode(generated_ids), item)
            elif rnd < 0.65:
                length = random.randint(0, 200)
                full_ids = item['prompt_tokens'] + [random.randint(1, tokenizer.tokenizer.vocab_size) for _ in range(length)]
                reward_value = compute_reasoning_reward(tokenizer.decode(full_ids), item)
            else:
                full_ids = tokenizer.encode(item['full_text'])
                reward_value = compute_reasoning_reward(item['expected_response'], item)
            
            input_tensor = torch.tensor([full_ids], dtype=torch.long).to(device)
            with torch.no_grad():
                qwen_hidden_state = policy_with_value.qwen(input_tensor, get_hidden_state=True)
            values = policy_with_value.get_values(qwen_hidden_state)
            value_pred = values[0,-1] # value at final state
            reward_value = torch.tensor(reward_value, dtype=torch.bfloat16).to(device)

            # MSE loss between predicted value and actual return
            value_loss = nn.functional.mse_loss(value_pred, reward_value) / grad_acc_steps
            print(f'value_pred: {value_pred.item():.4f} ; reward_value: {reward_value.item():.4f} ; value_loss: {value_loss.item():.6f}')
            value_loss.backward()
            value_losses.append(value_loss.item() * grad_acc_steps)

            if (i+1) % grad_acc_steps == 0:
                torch.nn.utils.clip_grad_norm_(policy_with_value.value_head.parameters(), 1.0)
                optimizer_value.step()
                optimizer_value.zero_grad()
                print(f'{i} -- {value_loss}')
        print(f"Value warm up epoch {e} -- avg value loss {sum(value_losses) / float(len(value_losses))}")

    for p in policy_with_value.qwen.parameters():
        p.requires_grad = True


def collect_rollouts(policy_with_value, dataset, tokenizer):
    policy_with_value.eval()
    rollouts = []

    for item in dataset:
        prompt = item['prompt']

        prompt_ids = tokenizer.encode(prompt)
        log_prob, completion_ids = sample_completion_with_logprobs(policy_with_value, prompt_ids, device=device)
        generation = tokenizer.decode(completion_ids)
        reward = compute_reasoning_reward(generation, item)

        full_ids = prompt_ids + completion_ids
        input_tensor = torch.tensor([full_ids]).to(device)

        with torch.no_grad():
            qwen_hidden_state = policy_with_value.qwen(input_tensor, get_hidden_state=True)
            values = policy_with_value.get_values(qwen_hidden_state) # (batch_sz, sequence_length)
            value_final = values[0,-1].item() 
            # print(f"vf: {value_final}")
        rollouts.append({
            'prompt': prompt,
            'completion': generation,
            'prompt_ids': prompt_ids,
            'completion_ids': completion_ids,
            'value': value_final,
            'log_prob': log_prob,
            'reward': reward
        })

    return rollouts

def compute_ppo_loss(policy_with_value, ref_model, rollouts: list[Dict],
                    epsilon: float = 0.2, value_coef: float = 0.5,
                    beta_kl: float = 0.02) -> Tuple[torch.Tensor, Dict]:
    """
    Total loss = Policy loss + Value Loss + KL penalty
    Policy loss: L^CLIP = -E[min(r_t·A_t, clip(r_t, 1-ε, 1+ε)·A_t)]
    Value loss: L^VF = (V(s) - R)²
    KL penalty: β·KL(π || π_ref)
    """
    policy_losses = []
    value_losses = []
    kl_divs = []
    ratios = []
    clip_fractions = []

    for rollout in rollouts:
        prompt = rollout['prompt']
        prompt_ids = rollout['prompt_ids']
        completion_ids = rollout['completion_ids']
        old_log_prob = rollout['log_prob']
        advantage = rollout['advantage']
        return_value = rollout['return']

        # 1 - recompute log probability with gradients for optimizing
        new_log_prob = compute_log_probs_gradient(policy_with_value.qwen, prompt_ids, completion_ids, device)

        # 2 - compute importance sampling ratio
        ratio = torch.exp(new_log_prob - old_log_prob)
        ratios.append(ratio.item())

        # 3 - clipped surrogate objective
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * advantage
        policy_loss = -torch.min(surr1, surr2)
        policy_losses.append(policy_loss)
        # track clipping stats
        is_clipped = (ratio.item() < 1. - epsilon) or (ratio.item() > 1. + epsilon)
        clip_fractions.append(float(is_clipped))

        # 4 - value function loss
        full_ids = prompt_ids + completion_ids
        input_tensor = torch.tensor([full_ids]).to(device)

        # do not recompute graidents on the full qwen model - just on the last value head this time
        with torch.no_grad():
            qwen_hidden_state = policy_with_value.qwen(input_tensor, get_hidden_state=True)
        values = policy_with_value.get_values(qwen_hidden_state)
        value_pred = values[0,-1] # value at final state
        # MSE loss between predicted value and actual return
        value_loss = nn.functional.mse_loss(value_pred, return_value)
        value_losses.append(value_loss)

        # 5 - KL divergence penalty
        kl = compute_kl_divergence(policy_with_value.qwen, ref_model, prompt_ids, completion_ids, device)
        kl_divs.append(kl)

    # 6 - combine losses
    total_policy_loss = torch.stack(policy_losses).mean()
    total_value_loss = torch.stack(value_losses).mean()
    total_kl = sum(kl_divs) / len(kl_divs) if kl_divs else 0.0
    # print(f"total_policy_loss: {total_policy_loss}, total_value_loss: {total_value_loss}, total_kl: {total_kl}")
    total_loss = total_policy_loss + value_coef * total_value_loss #+ beta_kl * total_kl
    # print(f"PPO loss {total_loss}")
    metrics = {
        'loss': total_loss.item(),
        'policy_loss': total_policy_loss.item(),
        'value_loss': total_value_loss.item(),
        'kl': total_kl,
        'clip_fraction': sum(clip_fractions) / len(clip_fractions),
        'avg_ratio': sum(ratios) / len(ratios)
    }
    return total_loss, metrics

def compute_gae_advantage(rewards: list[float], values: list[float],
                        gamma: float = 0.99, lambda_gae: float = 0.95) -> Tuple[list[float], list[float]]:
    advantages = []
    returns = []
    gae = 0.0

    # Compute backwards from terminal state
    for t in reversed(range(len(rewards))):
        # TD error: d_t = r_t + gamma*V(s_t+1) - V(s_t)
        next_value = values[t+1] if t+1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]

        gae = delta + gamma * lambda_gae * gae
        # print(f"next value {next_value} ; delta {delta} ; gae {gae}")
        # add to the front of the list because we are iterating backwards
        advantages.insert(0, gae)

        returns.insert(0, gae + values[t])
    
    return advantages, returns

        
def ppo_update_step(policy_with_value, reference_model, rollouts: list[Dict],
                    optimizer_policy, optimizer_value, config):
    """
    PPO performs K epochs of updates on the same batch of rollouts.
    This is more sample efficient than GRPO which uses each sample once
    """

    K_epochs = config['ppo_epochs']

    for rollout in rollouts:
        # for simplicity we treat each generation as a single step
        # more sophisticates implementation but have intermediate rewards over reasoning steps
        rewards = [rollout['reward']]
        values = [rollout['value'], 0.0] # terminal state value is 0

        advantages, returns = compute_gae_advantage(rewards, values)
        # print(f"rew: {rollout['reward']} ; val: {rollout['value']} ; adv: {advantages} ; ret: {returns}")

        rollout['advantage'] = advantages[0]
        rollout['return'] = torch.tensor(returns[0], dtype=torch.bfloat16).to(device)

    # normalize advantages
    all_adv = [r['advantage'] for r in rollouts]
    mean_adv = sum(all_adv) / len(all_adv)
    std_adv = (sum((a-mean_adv)**2 for a in all_adv) / len(all_adv)) ** 0.5
    for r in rollouts:
        r['advantage'] = (r['advantage'] - mean_adv) / (std_adv + 1e-8)
        print(f"rlo {r['completion']} reward: {r['reward']} value: {r['value']} log_prob: {r['log_prob']} advantage: {r['advantage']}")


    epoch_metrics = []
    for _ in range(K_epochs):
        optimizer_policy.zero_grad()
        optimizer_value.zero_grad()

        loss, metrics = compute_ppo_loss(policy_with_value, reference_model, rollouts)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_with_value.qwen.parameters(), config['max_grad_norm'])
        torch.nn.utils.clip_grad_norm_(policy_with_value.value_head.parameters(), config['max_grad_norm'])

        optimizer_policy.step()
        optimizer_value.step()

        epoch_metrics.append(metrics)
    pprint.pprint(mean_dicts(epoch_metrics))
    return epoch_metrics

def train_ppo_epoch(policy_with_value, reference_model, dataset, tokenizer,
                    optimizer_policy, optimizer_value, config):

    policy_with_value.train()

    full_epoch_metrics = []
    num_samples = len(dataset)
    batch_size = config['batch_size']
    num_batches = num_samples // batch_size

    indices = list(range(num_samples))
    random.shuffle(indices)
    for batch_idx in tqdm(range(num_batches), desc='Batch Iterations'):
        st = batch_idx * batch_size
        en = st + batch_size
        batch_data = [dataset[i] for i in range(st, en)]
        rollouts = collect_rollouts(policy_with_value, batch_data, tokenizer) # no gradients computed in this function
        batch_update_metrics = ppo_update_step(policy_with_value, reference_model, rollouts, optimizer_policy, optimizer_value, config)
        full_epoch_metrics.append(batch_update_metrics)
        # if batch_idx % 5 == 1:
        #     print(f"Batch {batch_idx}")
        #     pprint.pprint(f"Mean Metrics so far {mean_dicts(full_epoch_metrics)}")
    return full_epoch_metrics

def evaluate_model(policy_model, reference_model, data_item, tokenizer):
    policy_model.eval()
    with torch.no_grad():
        prompt = data_item['prompt']
        prompt_ids = tokenizer.encode(prompt)

        _, policy_completion_ids = sample_completion_with_logprobs(policy_model, prompt_ids, device=device)

        _, ref_completion_ids = sample_completion_with_logprobs(reference_model, prompt_ids, device=device)

        full_policy_text = prompt + tokenizer.decode(policy_completion_ids)
        full_ref_text = prompt + tokenizer.decode(ref_completion_ids)

        policy_reward = compute_reasoning_reward(full_policy_text, data_item)
        ref_reward = compute_reasoning_reward(full_ref_text, data_item)

    print(f"policy_reward {policy_reward}, ref_reward {ref_reward}")
    policy_model.train()
        

def main():

    parser = argparse.ArgumentParser(description="Train PPO alignment model")

    parser.add_argument(
        "--no-pretrain",
        action="store_true",
        help="Skip pretraining the value head - use --base-model with pretrained value head instead"
    )

    parser.add_argument(
        "--value-head",
        type=str,
        required=False,
        default='',
        help="Use path pretrained value head instead"
    )

    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Full path to base model file (e.g., /path/to/gpt2-medium-355M-sft-default.pth)"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 3)"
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
    # add options for dataset between reason-default or reason-arith
    parser.add_argument(
        "--dataset",
        type=str,
        default='reason-default',
        choices=['reason-default', 'reason-arith'],
        help="Dataset to use: 'reason-default' for reasoning-data.json or 'reason-arith' for reasoning-data-arith.json"
    )
    args = parser.parse_args()

    PPO_CONFIG = {
        'num_epochs': args.epochs,
        'batch_size': 8,
        'learning_rate': 5e-6,
        'max_grad_norm': 1.0,
        'emb_dim': 1024,                 # Embedding dimension

        'ppo_epochs': 4,
        'epsilon': 0.2,
        'value_coef': 0.5,
        'beta_kl': 0.02,

        'gamma': 0.99,
        'lambda_gae': 0.95,

        'target_kl': 1.5
    }

    # Extract directory and filename from the full path
    model_filename = os.path.basename(args.base_model)
    base_name = os.path.splitext(model_filename)[0]  # Remove .pth extension
    value_model_name = f"{args.prefix}{base_name}-vh"
    model_name = f"{args.prefix}{base_name}-ppo"

    tokenizer = Qwen3Tokenizer()

    if args.dataset == 'reason-default':
        data = load_file('9-reasoning-data/reasoning-data.json')
    elif args.dataset == 'reason-arith':
        data = load_file('9-reasoning-data/reasoning-data-med-arith.json')
        model_name += f"-arith"
        value_model_name = f"-arith"

    else:
        raise ValueError(f"Invalid dataset: {args.dataset}")

    data = load_file('9-reasoning-data/reasoning-data.json')
    print(f"Loaded dataset {len(data)}")
    train_dataset = ReasoningDataset(data[:500], tokenizer)
    val_dataset = ReasoningDataset(data[500:550], tokenizer)
    test_dataset = ReasoningDataset(data[550:650], tokenizer)


    pretrain = not args.no_pretrain
    print(f"Loading base model: {args.base_model} -- value head: {args.value_head} -- pretrain: {pretrain}")
    QWEN3_CONFIG = get_qwen3_config("0.6B")
    policy_with_value = QwenWithValueHead(Qwen3Model(QWEN3_CONFIG), PPO_CONFIG)
    if len(args.value_head) > 1:
        policy_with_value.value_head.load_state_dict(torch.load(args.value_head, weights_only=True))
    try:
        policy_with_value.qwen.load_state_dict(torch.load(args.base_model, weights_only=True))
    except:
        print(f"Failed to load base Qwen model trying the full model instead: {args.base_model}")
        policy_with_value.load_state_dict(torch.load(args.base_model, weights_only=True))


    policy_with_value.to(device)
    policy_with_value.train()

    reference_model = copy.deepcopy(policy_with_value.qwen)
    reference_model.to(device)
    for param in reference_model.parameters():
      param.requires_grad = False
    reference_model.eval()

    optimizer_policy = torch.optim.AdamW(policy_with_value.qwen.parameters(), lr=1e-6)
    optimizer_value = torch.optim.AdamW(policy_with_value.value_head.parameters(), lr=1e-4)

    if pretrain:
        print("🔥 Stage 1: Pre-training value head on known rewards...")
        pretrain_value_head(policy_with_value, train_dataset, optimizer_value, tokenizer)
        torch.save(policy_with_value.value_head.state_dict(), f'{args.out_dir}/{value_model_name}.pth')

    for epoch in range(PPO_CONFIG['num_epochs']):
        start_time = time.time()

        metrics = train_ppo_epoch(policy_with_value, reference_model, train_dataset, tokenizer,
                                optimizer_policy, optimizer_value, PPO_CONFIG)
        # print("="*80)
        # print(f"Epoch: {epoch}")
        # pprint(mean_dicts(metrics))
        # print("="*80)
        epoch_model_file = f"{args.out_dir}/{model_name}_e{epoch+1}.pth"
        torch.save(policy_with_value.state_dict(), epoch_model_file)
        print(f"Model saved to {epoch_model_file}")

        elapsed_time = (time.time() - start_time) / 60 
        print(f"Epoch  {epoch + 1} - {elapsed_time} mins")

        evaluate_model(policy_with_value, reference_model, val_dataset[0], tokenizer)

if __name__ == "__main__":
    main()