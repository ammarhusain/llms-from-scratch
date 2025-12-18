#!/usr/bin/env python3
"""
Training script for instruction fine-tuning with LoRA or full model training.

Usage:
    python train_instruction_model.py lora
    python train_instruction_model.py full
"""

import argparse
import json
import math
import time
from copy import deepcopy
from functools import partial
import os
import shutil
import torch
from torch.utils.data import Dataset, DataLoader
# import tiktoken

from llms_from_scratch_utils import (
    # GPT_355M_FILE,
    # GPT_MODEL_CONFIGS,
    # BASE_GPT_CONFIG,
    train_model_simple,
    generate,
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

class InstructionDataset(Dataset):
    """Dataset for instruction fine-tuning."""

    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            instruction_plus_input = tokenizer.apply_chat(format_input(entry))
            response_text = f"\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id=151643,
    ignore_index=-100,
    allowed_max_length=None,
    mask_instructions=True,
    tokenizer=None,
):
    """
    Custom collate function for batching variable-length sequences.

    Args:
        batch: List of tokenized sequences
        pad_token_id: Token ID used for padding (default: 151643 for <|endoftext|>)
        ignore_index: Value to replace masked tokens with (default: -100)
        allowed_max_length: Maximum sequence length to truncate to
        mask_instructions: Whether to mask instruction tokens in loss calculation (default: True)
        tokenizer: Tokenizer instance used to encode the response marker (required if mask_instructions=True)
    """
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    # Encode the response marker once (used for all items in batch)
    response_token_ids = None
    if mask_instructions and tokenizer is not None:
        response_token_ids = tokenizer.encode("<|im_start|>assistant", allowed_special={"<|endoftext|>"})

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        # Replace padding tokens in targets with ignore_index
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # Mask instruction tokens (everything before and including "### Response:\n")
        if mask_instructions and response_token_ids is not None:
            input_list = inputs.tolist()

            # Find the response marker in the sequence
            response_start = find_subsequence_position(input_list, response_token_ids)

            # If we found the marker, mask everything before the actual response
            if response_start is not None:
                targets[:response_start] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst)
    targets_tensor = torch.stack(targets_lst)

    return inputs_tensor, targets_tensor


def find_subsequence_position(sequence, subsequence):
    """
    Find the end position of a subsequence in a sequence.

    Args:
        sequence: List of token IDs to search in
        subsequence: List of token IDs to search for

    Returns:
        End position of the subsequence (index after last element), or None if not found
    """
    subseq_len = len(subsequence)
    for i in range(len(sequence) - subseq_len + 1):
        if sequence[i:i + subseq_len] == subsequence:
            return i + subseq_len  # Return position after the subsequence
    return None


def generate_responses_data_only(model, tokenizer, test_data, section_name, max_new_tokens=500, temp_file=None):
    """
    Generate model responses for test data and return data (without saving).
    Optionally write progress to a temporary file.

    Args:
        model: The trained model
        tokenizer: The tokenizer
        test_data: List of test data entries
        section_name: Name of the section (e.g., "test", "validation", "train_100")
        max_new_tokens: Maximum tokens to generate per response
        temp_file: Optional path to temporary file for progress tracking

    Returns:
        Dictionary containing responses data
    """
    test_data_with_responses = []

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

    for i, entry in enumerate(test_data):
        input_txt = tokenizer.apply_chat(format_input(entry))
        generated_text = generate(
            model=model,
            tokenizer=tokenizer,
            start_context=input_txt,
            max_new_tokens=max_new_tokens,
            context_size=1024,
            eos_id=tokenizer.eot_token
        )

        response_text = (
            generated_text[len(input_txt):]
            .replace("<|im_start|>assistant", "")
            .strip()
        )

        entry_with_response = entry.copy()
        entry_with_response['model_response'] = response_text
        test_data_with_responses.append(entry_with_response)

        # Write progress to temp file if specified (append-only)
        if temp_file:
            temp_entry = {
                "timestamp": time.time(),
                "progress": f"{i+1}/{len(test_data)}",
                "new_result": entry_with_response
            }

            # Append to file (one JSON object per line)
            with open(temp_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(temp_entry, ensure_ascii=False) + '\n')

    print(f"\n{section_name.upper()} Section:")
    print(f"  Generated responses for {len(test_data)} entries")

    return {
        "section_name": section_name,
        "total_entries": len(test_data),
        "responses": test_data_with_responses
    }


# ============================================================================
# LoRA implementation
# ============================================================================

class LoRALayer(torch.nn.Module):
    """Low-Rank Adaptation layer."""

    def __init__(self, in_dim, out_dim, rank, alpha, dtype=None):
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(in_dim, rank, dtype=dtype))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim, dtype=dtype))
        self.alpha = alpha
        self.rank = rank

    def forward(self, x):
        x = (self.alpha / self.rank) * (x @ self.A @ self.B)
        return x


class LinearWithLoRA(torch.nn.Module):
    """Linear layer with LoRA adaptation."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        # get dtype from linear layer
        dtype = linear.weight.dtype
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha, dtype=dtype)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model, rank, alpha):
    """Recursively replace all Linear layers with LinearWithLoRA."""
    for name, module in model.named_children():
        if isinstance(module, torch.nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)


# ============================================================================
# Main training function
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train instruction fine-tuned model")
    parser.add_argument(
        "model_type",
        type=str,
        choices=["lora", "full"],
        help="Type of training: 'lora' for LoRA fine-tuning or 'full' for full model fine-tuning"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)"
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
        default=0.00005,
        help="Learning rate (default: 0.00005)"
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank (default: 16)"
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha (default: 16)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device to train on (default: cpu)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="default",
        choices=["default", "alpaca", "reason", "reason-sm"],
        help="Dataset to use: 'default' for instruction-data.json or 'alpaca' for alpaca_data.json (default: default)"
    )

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
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"Training {args.model_type.upper()} model")
    print(f"{'='*60}")

    # Load data
    print("Loading data...")
    if args.dataset == "default":
        file_path = "7-finetuning-data/instruction-data.json"
    elif args.dataset == "reason":
        file_path = "9-reasoning-data/reasoning-sft-data.json"
    elif args.dataset == "reason-sm":
        file_path = "9-reasoning-data/reasoning-sft-data-sm.json"
    else:  # alpaca
        file_path = "7-finetuning-data/alpaca_data.json"

    data = load_file(file_path)
    print(f"Dataset: {args.dataset}")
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
        allowed_max_length=1024,
        mask_instructions=True,
        tokenizer=tokenizer
    )

    torch.manual_seed(123)

    train_dataset = InstructionDataset(train_data, tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    val_dataset = InstructionDataset(val_data, tokenizer)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        collate_fn=customized_collate_fn,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load base model
    print(f"Loading base model: {args.base_model}")

    # Extract directory and filename from the full path
    model_filename = os.path.basename(args.base_model)
    base_name = os.path.splitext(model_filename)[0]  # Remove .pth extension

    # BASE_GPT_CONFIG.update(GPT_MODEL_CONFIGS["gpt2-medium (355M)"])
    # gpt = GPTModel(BASE_GPT_CONFIG)
    
    QWEN3_CONFIG = get_qwen3_config("0.6B")
    model = Qwen3Model(QWEN3_CONFIG)

    model.load_state_dict(torch.load(args.base_model, weights_only=True))
    model.eval()


    # Prepare model based on type
    if args.model_type == "lora":
        print(f"Preparing LoRA model (rank={args.lora_rank}, alpha={args.lora_alpha})...")
        model = deepcopy(model)

        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False

        # Add LoRA layers
        replace_linear_with_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

        # Move model to device
        model = model.to(device)
        print(f"Model moved to {device}")

        # Build model name with non-default parameters
        model_name = f"{base_name}-lora-{args.dataset}"
        if args.lora_rank != 16:
            model_name += f"-r{args.lora_rank}"
        if args.lora_alpha != 16:
            model_name += f"-a{args.lora_alpha}"
        if args.lr != 0.00005:
            model_name += f"-lr{args.lr}"
        if args.batch_size != 8:
            model_name += f"-bs{args.batch_size}"
        # if args.epochs != 5:
        #     model_name += f"-e{args.epochs}"
    else:
        print("Preparing full model for fine-tuning...")
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable_params:,}")

        # Move model to device
        model = model.to(device)
        print(f"Model moved to {device}")

        # Build model name with non-default parameters
        model_name = f"{base_name}-sft-{args.dataset}"
        if args.lr != 0.00005:
            model_name += f"-lr{args.lr}"
        if args.batch_size != 8:
            model_name += f"-bs{args.batch_size}"
        # if args.epochs != 5:
        #     model_name += f"-e{args.epochs}"

    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.1
    )

    # Train model
    print(f"\nStarting training for {args.epochs} epochs...")
    start_time = time.time()

    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device=device,
        num_epochs=args.epochs,
        eval_freq=5,
        eval_iter=5,
        start_context=tokenizer.apply_chat(format_input(val_data[0])),
        tokenizer=tokenizer,
        model_name=model_name,
        save_path=args.out_dir
    )

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"\nTraining completed in {execution_time_minutes:.2f} minutes.")

    # model_name = f"{model_name}_e{args.epochs}"
    # # Save model
    # model_file = f"{args.out_dir}/{model_name}.pth"
    # torch.save(model.state_dict(), model_file)
    # print(f"Model saved as {model_file}")

    # Evaluate on validation sample
    print("\nEvaluating model on sample validation data...")
    model.eval()

    sample_idx = 20 if len(val_data) > 20 else 0
    input_txt = tokenizer.apply_chat(format_input(val_data[sample_idx]))

    generated_text = generate(
        model=model,
        tokenizer=tokenizer,
        start_context=input_txt,
        max_new_tokens=500,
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
    print(f"Model Response: {response_text}")
    print(f"{'='*60}")

    # Generate responses for test data
    print(f"\n{'='*60}")
    print("GENERATING TEST DATA RESPONSES")
    print(f"{'='*60}")

    # Create temporary files for progress tracking
    temp_dir = os.path.join(args.out_dir, f"tmp_{model_name}")
    os.makedirs(temp_dir, exist_ok=True)
    temp_files = {
        "test": os.path.join(temp_dir, f"{model_name}_test_progress.json"),
        "validation": os.path.join(temp_dir, f"{model_name}_val_progress.json"),
        "train_100": os.path.join(temp_dir, f"{model_name}_train100_progress.json")
    }

    print(f"Using temporary directory: {temp_dir}")

    # Generate all three sections
    test_section = generate_responses_data_only(
        model=model,
        tokenizer=tokenizer,
        test_data=test_data,
        section_name="test",
        max_new_tokens=500,
        temp_file=temp_files["test"]
    )

    val_section = generate_responses_data_only(
        model=model,
        tokenizer=tokenizer,
        test_data=val_data,
        section_name="validation",
        max_new_tokens=500,
        temp_file=temp_files["validation"]
    )

    train_section = generate_responses_data_only(
        model=model,
        tokenizer=tokenizer,
        test_data=train_data[:100],
        section_name="train_100",
        max_new_tokens=500,
        temp_file=temp_files["train_100"]
    )

    # Consolidate into single file
    consolidated_results = {
        "model_name": model_name,
        "model_type": args.model_type,
        "training_params": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "dataset": args.dataset
        },
        "section_summaries": {
            "test": {
                "section_name": test_section["section_name"],
                "total_entries": test_section["total_entries"]
            },
            "validation": {
                "section_name": val_section["section_name"],
                "total_entries": val_section["total_entries"]
            },
            "train_100": {
                "section_name": train_section["section_name"],
                "total_entries": train_section["total_entries"]
            }
        },
        "detailed_results": {
            "test": test_section["responses"],
            "validation": val_section["responses"],
            "train_100": train_section["responses"]
        }
    }

    # Save consolidated file
    consolidated_file = f"{args.out_dir}/{model_name}_cgr.json"
    with open(consolidated_file, 'w', encoding='utf-8') as f:
        json.dump(consolidated_results, f, indent=4, ensure_ascii=False)

    # Clean up temporary files and directory
    try:
        shutil.rmtree(temp_dir)
        print(f"Cleaned up temporary directory: {temp_dir}")
    except Exception as e:
        print(f"Warning: Could not clean up temp directory {temp_dir}: {e}")

    # Print overall summary
    total_entries = (test_section["total_entries"] +
                    val_section["total_entries"] +
                    train_section["total_entries"])

    print(f"\n{'='*60}")
    print("CONSOLIDATED RESPONSE GENERATION SUMMARY")
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    print(f"Total responses generated: {total_entries}")
    print(f"  - Test: {test_section['total_entries']}")
    print(f"  - Validation: {val_section['total_entries']}")
    print(f"  - Train (100): {train_section['total_entries']}")
    print(f"Consolidated responses saved to: {consolidated_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
