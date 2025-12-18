#!/usr/bin/env python3
"""
Training script for DPO (Direct Preference Optimization) alignment.

Usage:
    python train_dpo_model.py --base-model gpt2-medium-355M-sft-default.pth
    python train_dpo_model.py --base-model gpt2-medium-355M-lora-default-r64-a64.pth --lora --lora-rank 64 --lora-alpha 64
"""

import argparse
import json
import time
from functools import partial
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
# import tiktoken
import os
from tqdm import tqdm

from llms_from_scratch_utils import (
    # GPT_355M_FILE,
    # GPT_MODEL_CONFIGS,
    # BASE_GPT_CONFIG,
    # PATH_PREFIX,
    generate,
    replace_linear_with_lora,
)
# from llms_rasbt_repo import GPTModel
from qwen_from_scratch import Qwen3Model
from qwen_from_scratch_utils import get_qwen3_config, Qwen3Tokenizer

# ============================================================================
# Dataset preparation
# ============================================================================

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
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    messages = [
        {"role": "system", "content": instruction_text},
        {"role": "user", "content": input_text}
    ]
    return messages


class PreferenceDataset(Dataset):
    """Dataset for DPO preference training."""

    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            prompt = tokenizer.apply_chat(format_input(entry))
            rejected_response = entry['rejected']
            chosen_response = entry['chosen']
            # rejected_response = entry['chosen']
            # chosen_response = entry['rejected']

            prompt_tokens = tokenizer.encode(prompt)
            chosen_full_text = f"{prompt}\n{chosen_response}"
            rejected_full_text = f"{prompt}\n{rejected_response}"

            chosen_full_tokens = tokenizer.encode(chosen_full_text)
            rejected_full_tokens = tokenizer.encode(rejected_full_text)

            self.encoded_texts.append({
                "prompt": prompt_tokens,
                "chosen": chosen_full_tokens,
                "rejected": rejected_full_tokens,
            })

    def __len__(self):
        return len(self.encoded_texts)

    def __getitem__(self, index):
        return self.encoded_texts[index]


def custom_collate_fn(
    batch,
    pad_token_id=151643,
    allowed_max_length=None,
    mask_prompt_tokens=True
):
    """Custom collate function for DPO batching."""
    batch_data = {
        "prompt": [],
        "chosen": [],
        "rejected": [],
        "rejected_mask": [],
        "chosen_mask": [],
    }

    # Determine the longest sequence to set a common padding length
    max_length_common = 0
    if batch:
        for key in ["chosen", "rejected"]:
            current_max = max(len(item[key]) + 1 for item in batch)
            max_length_common = max(max_length_common, current_max)

    # Process each item in batch
    for item in batch:
        prompt = torch.tensor(item["prompt"])
        batch_data["prompt"].append(prompt)

        for key in ["chosen", "rejected"]:
            sequence = item[key]
            padded = sequence + [pad_token_id] * (max_length_common - len(sequence))
            mask = torch.ones(len(padded)).bool()

            # Set mask for all padding tokens to false
            mask[len(sequence):] = False

            # Set mask for all input tokens to false
            # +2 sets the 2 newlines ("\n") tokens before "### Response" to false (old)
            # +1 to just mask out the <im_start>assistant token
            if mask_prompt_tokens:
                mask[:prompt.shape[0]] = False

            batch_data[f"{key}_mask"].append(mask)
            batch_data[key].append(torch.tensor(padded))

    # Final processing
    for key in ["chosen", "rejected", "chosen_mask", "rejected_mask"]:
        tensor_stack = torch.stack(batch_data[key])
        if allowed_max_length is not None:
            tensor_stack = tensor_stack[:, :allowed_max_length]
        batch_data[key] = tensor_stack

    return batch_data


# ============================================================================
# DPO Loss computation
# ============================================================================

def compute_logprobs(logits, labels, selection_mask=None):
    """
    Compute log probabilities for the labels.

    Args:
        logits: shape (batch_size, num_tokens, vocab_size)
        labels: shape (batch_size, num_tokens)
        selection_mask: shape (batch_size, num_tokens)

    Returns:
        avg_log_prob: shape (batch_size,)
    """
    # Labels are the inputs shifted by 1
    labels = labels[:, 1:].clone()

    # Truncate logits to match the length of labels
    logits = logits[:, :-1, :]

    log_probs = F.log_softmax(logits, dim=-1)

    # Get the probability assigned by the model to the "label" token
    selected_log_probs = torch.gather(
        input=log_probs,
        dim=-1,
        index=labels.unsqueeze(-1)
    ).squeeze(-1)

    if selection_mask is not None:
        mask = selection_mask[:, 1:].clone()
        # Apply the mask to filter out padding tokens
        selected_log_probs = selected_log_probs * mask

        # Calculate the average log probability excluding padding tokens
        avg_log_prob = selected_log_probs.sum(dim=-1) / mask.sum(dim=-1)
    else:
        avg_log_prob = selected_log_probs.mean(dim=-1)

    return avg_log_prob


def compute_dpo_loss_trajectory(
    model_chosen_logprobs,
    model_rejected_logprobs,
    reference_chosen_logprobs,
    reference_rejected_logprobs,
    beta=0.1
):
    """
    Compute the DPO loss from log probabilities.

    Args:
        model_chosen_logprobs: shape (batch_size,)
        model_rejected_logprobs: shape (batch_size,)
        reference_chosen_logprobs: shape (batch_size,)
        reference_rejected_logprobs: shape (batch_size,)
        beta: Temperature parameter for DPO

    Returns:
        loss: scalar
        chosen_rewards: shape (batch_size,)
        rejected_rewards: shape (batch_size,)
    """
    model_logratios = model_chosen_logprobs - model_rejected_logprobs
    reference_logratios = reference_chosen_logprobs - reference_rejected_logprobs
    logits = model_logratios - reference_logratios

    # DPO - equation 7 from paper
    losses = -F.logsigmoid(beta * logits)

    print(f"logits {logits}")
    print(f"model_chosen_logprobs {model_chosen_logprobs}")
    print(f"model_rejected_logprobs {model_rejected_logprobs}")
    # Optional values to track progress during training
    chosen_rewards = (model_chosen_logprobs - reference_chosen_logprobs).detach()
    rejected_rewards = (model_rejected_logprobs - reference_rejected_logprobs).detach()

    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


def compute_dpo_loss_batch(batch, policy_model, reference_model, beta, device=None):
    """Compute the DPO loss on an input batch."""

    batch["chosen"] = batch["chosen"].to(device)
    batch["rejected"] = batch["rejected"].to(device)
    batch["chosen_mask"] = batch["chosen_mask"].to(device)
    batch["rejected_mask"] = batch["rejected_mask"].to(device)
    policy_chosen_log_probs = compute_logprobs(
        logits=policy_model(batch["chosen"]),
        labels=batch["chosen"],
        selection_mask=batch["chosen_mask"]
    )

    policy_rejected_log_probs = compute_logprobs(
        logits=policy_model(batch["rejected"]),
        labels=batch["rejected"],
        selection_mask=batch["rejected_mask"]
    )

    with torch.no_grad():
        ref_chosen_log_probs = compute_logprobs(
            logits=reference_model(batch["chosen"]),
            labels=batch["chosen"],
            selection_mask=batch["chosen_mask"]
        )

        ref_rejected_log_probs = compute_logprobs(
            logits=reference_model(batch["rejected"]),
            labels=batch["rejected"],
            selection_mask=batch["rejected_mask"]
        )

    print(f'batch["chosen"] {batch["chosen"]}')
    print(f'batch["chosen_mask"] {batch["chosen_mask"]}')

    print(f"policy_chosen_log_probs {policy_chosen_log_probs}")
    print(f"policy_rejected_log_probs {policy_rejected_log_probs}")
    print(f"ref_chosen_log_probs {ref_chosen_log_probs}")
    print(f"ref_rejected_log_probs {ref_rejected_log_probs}")

    loss, chosen_rewards, rejected_rewards = compute_dpo_loss_trajectory(
        policy_chosen_log_probs,
        policy_rejected_log_probs,
        ref_chosen_log_probs,
        ref_rejected_log_probs,
        beta=beta
    )

    print(f"loss {loss} - chosen {chosen_rewards} rejected {rejected_rewards}")

    return loss, chosen_rewards, rejected_rewards


def compute_dpo_loss_loader(data_loader, policy_model, reference_model, beta, num_batches, device):
    """Compute DPO loss over multiple batches."""
    total_loss, total_chosen_reward, total_rejected_reward = 0., 0., 0.

    for i, batch in enumerate(data_loader):
        if i >= num_batches:
            break
        loss, chosen_reward, rejected_reward = compute_dpo_loss_batch(
            batch,
            policy_model,
            reference_model,
            beta,
            device
        )
        total_loss += loss.item()
        total_chosen_reward += chosen_reward.item()
        total_rejected_reward += rejected_reward.item()

    total_loss /= num_batches
    total_chosen_reward /= num_batches
    total_rejected_reward /= num_batches

    return total_loss, total_chosen_reward, total_rejected_reward


def evaluate_dpo(policy_model, reference_model, train_loader, val_loader, beta, num_batches=10, device=None):
    """Evaluate DPO model on train and validation sets."""
    policy_model.eval()
    with torch.no_grad():
        train_loss, train_chosen_rew, train_rejected_rew = compute_dpo_loss_loader(
            train_loader, policy_model, reference_model, beta, num_batches=num_batches, device=device
        )
        val_loss, val_chosen_rew, val_rejected_rew = compute_dpo_loss_loader(
            val_loader, policy_model, reference_model, beta, num_batches=num_batches, device=device
        )

    policy_model.train()
    return (train_loss, train_chosen_rew, train_rejected_rew), (val_loss, val_chosen_rew, val_rejected_rew)


def train_dpo_simple(
    policy_model,
    reference_model,
    tokenizer,
    train_loader,
    val_loader,
    optimizer,
    num_epochs=1,
    beta=0.1,
    model_name=None,
    data_splits=None,
    device=None
):
    """Train DPO model."""
    tracking_results = {
        'train_loss': [],
        'train_chosen_reward': [],
        'train_rejected_reward': [],
        'val_loss': [],
        'val_chosen_reward': [],
        'val_rejected_reward': []
    }

    global_step = 0

    for epoch in range(num_epochs):
        policy_model.train()

        for batch in tqdm(train_loader, desc="Training batches"):
            optimizer.zero_grad()

            loss, chosen_reward, rejected_reward = compute_dpo_loss_batch(
                batch, policy_model, reference_model, beta, device
            )
            loss.backward()
            optimizer.step()

            global_step += 1

            if global_step % 5 == 0:
                train_stats, val_stats = evaluate_dpo(
                    policy_model, reference_model,
                    train_loader, val_loader, beta, device=device
                )
                train_reward_margin = train_stats[1] - train_stats[2]
                val_reward_margin = val_stats[1] - val_stats[2]

                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_stats[0]:.3f} "
                      f"Val loss {val_stats[0]:.3f} "
                      f"Train reward margin {train_reward_margin:.3f} "
                      f"Val reward margin {val_reward_margin:.3f}")

                tracking_results['train_loss'].append(train_stats[0])
                tracking_results['train_chosen_reward'].append(train_stats[1])
                tracking_results['train_rejected_reward'].append(train_stats[2])
                tracking_results['val_loss'].append(val_stats[0])
                tracking_results['val_chosen_reward'].append(val_stats[1])
                tracking_results['val_rejected_reward'].append(val_stats[2])

        # Save model after each epoch if model_name and save_path are provided
        if model_name:
            policy_model.eval()
            # epoch_model_file = f"{model_name}_e{epoch+1}.pth"
            epoch_model_file = f"{model_name}_baseline.pth"

            torch.save(policy_model.state_dict(), epoch_model_file)
            print(f"Model saved after epoch {epoch+1}: {epoch_model_file}")
        
            # Generate responses for test data
            print(f"\n{'='*60}")
            print("GENERATING TEST DATA RESPONSES")
            print(f"{'='*60}")
            print(f"Generating responses for {len(data_splits[2])} test examples...")

            test_responses_file = generate_and_save_responses(
                model=policy_model,
                tokenizer=tokenizer,
                test_data=data_splits[2],
                model_name=f"{model_name}_e{epoch+1}",
                max_new_tokens=250,
                device=device
            )

            _ = generate_and_save_responses(
                model=policy_model,
                tokenizer=tokenizer,
                test_data=data_splits[1],
                model_name=f"{model_name}_e{epoch+1}_val",
                max_new_tokens=250,
                device=device
            )
            _ = generate_and_save_responses(
                model=policy_model,
                tokenizer=tokenizer,
                test_data=data_splits[0][:100],
                model_name=f"{model_name}_e{epoch+1}_train_100",
                max_new_tokens=250,
                device=device
            )
            print(f"Test responses saved to {test_responses_file}")
            print(f"{'='*60}")

    return tracking_results


def generate_and_save_responses(model, tokenizer, test_data, model_name, max_new_tokens=250, device=None):
    """
    Generate model responses for test data and save to JSON file.

    Args:
        model: The trained model
        test_data: List of test data entries
        model_name: Name of the model (used in output filename)
        max_new_tokens: Maximum tokens to generate per response

    Returns:
        Path to the saved JSON file
    """
    model.eval()

    test_data_with_responses = []

    for entry in test_data:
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

        response_text = (
            generated_text[len(input_txt):]
            .replace("### Response:", "")
            .strip()
        )

        entry_with_response = entry.copy()
        entry_with_response['model_response'] = response_text
        test_data_with_responses.append(entry_with_response)

    # Save test responses
    test_responses_file = f"{model_name}_responses.json"
    with open(test_responses_file, 'w', encoding='utf-8') as f:
        json.dump(test_data_with_responses, f, indent=4, ensure_ascii=False)

    return test_responses_file


# ============================================================================
# Main training function
# ============================================================================

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    parser = argparse.ArgumentParser(description="Train DPO alignment model")
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Base model file to load (e.g., gpt2-medium-355M-sft-default.pth)"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default='/tmp/',
        help="Directory to store results (default: /tmp/)"
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Whether the base model uses LoRA"
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank if using LoRA (default: 16)"
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha if using LoRA (default: 16)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for training (default: 8)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="Learning rate (default: 5e-6)"
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO beta parameter (default: 0.1)"
    )

    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"Training DPO model")
    print(f"{'='*60}")

    # Load preference data
    print("Loading preference data...")
    file_path = "8-alignment/instruction-data-with-preference.json"
    data = load_file(file_path)
    print(f"Total entries: {len(data)}")

    # Split data
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    val_portion = len(data) - train_portion - test_portion

    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]

    print(f"Train: {len(train_data)}, Test: {len(test_data)}, Val: {len(val_data)}")

    # Setup tokenizer and dataloaders
    # tokenizer = tiktoken.get_encoding("gpt2")
    tokenizer = Qwen3Tokenizer()
    customized_collate_fn = partial(
        custom_collate_fn,
        mask_prompt_tokens=True,
        allowed_max_length=1024
    )

    torch.manual_seed(123)

    train_dataset = PreferenceDataset(train_data, tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    val_dataset = PreferenceDataset(val_data, tokenizer)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        collate_fn=customized_collate_fn,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )

    # Load base model
    print(f"Loading base model: {args.base_model}")

    # Extract directory and filename from the full path
    model_filename = os.path.basename(args.base_model)
    base_name = os.path.splitext(model_filename)[0]  # Remove .pth extension

    # BASE_GPT_CONFIG.update(GPT_MODEL_CONFIGS["gpt2-medium (355M)"])
    # policy_model = GPTModel(BASE_GPT_CONFIG)

    QWEN3_CONFIG = get_qwen3_config("0.6B")
    policy_model = Qwen3Model(QWEN3_CONFIG)

    if args.lora:
        print(f"Applying LoRA (rank={args.lora_rank}, alpha={args.lora_alpha})...")
        replace_linear_with_lora(policy_model, rank=args.lora_rank, alpha=args.lora_alpha)

    policy_model.load_state_dict(torch.load(args.base_model, weights_only=True))
    policy_model.to(device)
    # Create reference model (frozen copy)
    print("Creating reference model (frozen copy)...")
    reference_model = deepcopy(policy_model)
    reference_model.to(device)
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False

    # Build model name
    # base_name = args.base_model.replace('.pth', '')
    model_name = f"{base_name}-dpo"
    if args.beta != 0.1:
        model_name += f"-beta{args.beta}"
    if args.lr != 5e-6:
        model_name += f"-lr{args.lr}"
    if args.batch_size != 8:
        model_name += f"-bs{args.batch_size}"
    # if args.epochs != 1:
    #     model_name += f"-e{args.epochs}"

    # Setup optimizer
    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )

    # Train model
    print(f"\nStarting DPO training for {args.epochs} epochs...")
    print(f"Beta: {args.beta}, Learning rate: {args.lr}")
    start_time = time.time()

    tracking_results = train_dpo_simple(
        policy_model=policy_model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        num_epochs=args.epochs,
        beta=args.beta,
        model_name=f"{args.out_dir}/{model_name}",
        data_splits=(train_data, val_data, test_data),
        device=device
    )

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"\nTraining completed in {execution_time_minutes:.2f} minutes.")

    # # Save final model
    # model_file = f"{PATH_PREFIX}{model_name}.pth"
    # torch.save(policy_model.state_dict(), model_file)
    # print(f"Final model saved as {model_file}")

    # Evaluate on validation sample
    print("\nEvaluating model on sample validation data...")
    policy_model.eval()

    sample_idx = 20 if len(val_data) > 20 else 0
    input_txt = tokenizer.apply_chat(format_input(val_data[sample_idx]))

    generated_text = generate(
        model=policy_model,
        tokenizer=tokenizer,
        start_context=input_txt,
        max_new_tokens=50,
        context_size=1024,
        eos_id=tokenizer.eot_token,
    )

    response_text = (
        generated_text[len(input_txt):]
        .replace("<|im_start|>assistant", "")
        .strip()
    )

    print(f"\n{'='*60}")
    print("EVALUATION SAMPLE")
    print(f"{'='*60}")
    print(f"Instruction: {val_data[sample_idx]['instruction']}")
    if val_data[sample_idx]['input']:
        print(f"Input: {val_data[sample_idx]['input']}")
    print(f"Expected: {val_data[sample_idx]['output']}")
    print(f"Chosen: {val_data[sample_idx]['chosen']}")
    print(f"Rejected: {val_data[sample_idx]['rejected']}")
    print(f"Model Response: {response_text}")
    print(f"{'='*60}")

    # Save training stats
    stats = {
        "base_model": args.base_model,
        "model_name": model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "beta": args.beta,
        "training_time_minutes": execution_time_minutes,
        "tracking_results": tracking_results,
    }

    if args.lora:
        stats["lora_rank"] = args.lora_rank
        stats["lora_alpha"] = args.lora_alpha

    stats_file = f"{args.out_dir}/{model_name}_stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"\nTraining stats saved to {stats_file}")



if __name__ == "__main__":
    main()
