
from qwen_from_scratch import Qwen3Model
from qwen_from_scratch_utils import Qwen3Tokenizer, get_qwen3_config
import torch, tiktoken
from torch.utils.data import Dataset, DataLoader
import json, copy
import re
import pprint
from typing import Dict, List, Tuple
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm
import time, random

THINK_START = "<think>"
THINK_END = "</think>"

def sample_completion_with_logprobs(model, input_ids: List[int], max_new_tokens: int = 128,
                                    temperature: float = 1.0, top_k: int = 50, eot_token=151643, device=None):

    model.eval()
    input_tensor = torch.tensor([input_ids]).to(device)

    generated_ids = []
    log_prob_sum = 0.0

    with torch.no_grad():
        for step in range(max_new_tokens):
            # 2 - forward pass to get logits
            logits = model(input_tensor)[:,-1,:] # shape: (batch_size, vocab_size) -> picks the last tensor to sample the next word from

            # 3 - apply top-k filtering
            if top_k is not None and top_k > 0:
                top_vals, top_idx = torch.topk(logits, top_k)
                # only consider top k tokens
                probs = F.softmax(top_vals / temperature, dim=-1)
                sample_idx = torch.multinomial(probs, num_samples=1)
                next_token = top_idx.gather(-1, sample_idx) # [batch_size, 1]

                # get log probability of sampled token
                token_logp = F.log_softmax(top_vals / temperature, dim=-1).gather(-1, sample_idx)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                token_logp = F.log_softmax(logits / temperature, dim=-1).gather(-1, next_token)
            
            # 4 - accumulate log probability
            generated_ids.append(next_token.item())
            log_prob_sum += token_logp.item()

            # 5 - append token for next iteration
            input_tensor = torch.cat([input_tensor, next_token], dim=1)

            # stop with eos token
            if next_token.item() == eot_token:
                break

    model.train()
    return log_prob_sum, generated_ids

# 0.0 means policy is very close to reference
# 0.1 moderate but acceptable drift
# >0.5 large drift - not good
def compute_kl_divergence(policy_model, reference_model, input_ids: List[int], completion_ids: List[int], device) -> float:

    # 1 - combine prompt & completion
    full_ids = input_ids + completion_ids
    if len(full_ids) == 0:
        return 0.0

    full_tensor = torch.tensor([full_ids]).to(device)

    # 2 - get logits from both models
    with torch.no_grad():
        policy_logits = policy_model(full_tensor)
        reference_logits = reference_model(full_tensor)

    # 3 - figure out which tokens are completion only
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

def compute_log_probs_gradient(policy_model, input_ids: List[int], completion_ids: List[int], device) -> torch.Tensor:
    # computes the gradients of the sampled tokens
    policy_model.train()

    # 1 - combine prompt & completion
    full_tensor = torch.tensor([input_ids + completion_ids]).to(device)

    # get logits WITH gradients for these sequence of tokens
    logits = policy_model(full_tensor)

    # figure out the completion only tokens to mask out the input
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
    if pred_ans:
        if pred_ans == formatted_data['final_answer']:
            reward += 40.0
        # else check if final answer and predicted answer is a number
        elif pred_ans.isnumeric() and formatted_data['final_answer'].isnumeric():
            # scale reward based on how close the numbers are normalized by the actual final answer
            final_answer = float(formatted_data['final_answer'])
            pred_ans_val = float(pred_ans)
            if abs(final_answer) < 1e-8:  # Handle zero case
                error = abs(pred_ans_val)
            else:
                error = abs(pred_ans_val - final_answer) / abs(final_answer)  # Relative error
            reward += max(0, 40.0 * (1.0 - error))  # 40 when error=0, decreases as error increases
            # reward += (abs(float(pred_ans) - float(formatted_data['final_answer'])) / float(formatted_data['final_answer'])) * 40.0
        else:
            reward += 0.0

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


    return reward / 100.0