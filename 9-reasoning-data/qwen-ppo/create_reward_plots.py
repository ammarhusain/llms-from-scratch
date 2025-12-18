#!/usr/bin/env python3
"""
Create reward progression plots from PPO training checkpoint data.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

def load_checkpoint_data(directory):
    """Load all checkpoint JSON files and extract reward data."""
    data = {}

    # Define the files we're interested in
    files = [
        "qwen-3-0.6B_ca.json",
        "qwen-3-0.6B-sft-reason-sm_e3_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo_e5_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo_e8_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo_e10_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo_e15_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo_e20_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo-arith_e5_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo-arith_e8_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo-arith_e10_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo-arith_e15_ca.json",
        "qwen-3-0.6B-sft-reason_e1-vh-ppo-arith_e20_ca.json"
    ]

    for filename in files:
        filepath = os.path.join(directory, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                json_data = json.load(f)

            # Extract model type and epoch
            model_name = json_data["model_name"]

            # Parse epoch number and training type
            if "base" in model_name or "qwen-3-0.6B" == model_name:
                epoch = -2  # Base model
                training_type = "base"
            elif "sft-reason-sm" in model_name:
                epoch = -1  # SFT baseline
                training_type = "sft"
            elif "ppo-arith" in model_name:
                epoch = int(model_name.split("_e")[-1])
                training_type = "ppo-arith"
            elif "ppo" in model_name:
                epoch = int(model_name.split("_e")[-1])
                training_type = "ppo"
            else:
                continue

            # Extract reward data for each section
            reward_data = {
                'epoch': epoch,
                'training_type': training_type,
                'test_reward': json_data["section_summaries"]["test"]["average_reward"],
                'validation_reward': json_data["section_summaries"]["validation"]["average_reward"],
                'train_reward': json_data["section_summaries"]["train_100"]["average_reward"],
                'test_accuracy': json_data["section_summaries"]["test"]["accuracy"],
                'validation_accuracy': json_data["section_summaries"]["validation"]["accuracy"],
                'train_accuracy': json_data["section_summaries"]["train_100"]["accuracy"]
            }

            data[model_name] = reward_data

    return data

def create_reward_plots(data, output_dir):
    """Create reward progression plots."""

    # Separate data by training type
    base_data = [v for v in data.values() if v['training_type'] == 'base']
    sft_data = [v for v in data.values() if v['training_type'] == 'sft']
    ppo_data = [v for v in data.values() if v['training_type'] == 'ppo']
    ppo_arith_data = [v for v in data.values() if v['training_type'] == 'ppo-arith']

    # Sort by epoch
    ppo_data = sorted(ppo_data, key=lambda x: x['epoch'])
    ppo_arith_data = sorted(ppo_arith_data, key=lambda x: x['epoch'])

    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('PPO Training Progression: Rewards and Accuracy', fontsize=16, fontweight='bold')

    # Plot 1: Test Set Rewards
    ax1.set_title('Test Set Reward Progression')
    if ppo_data:
        epochs = [d['epoch'] for d in ppo_data]
        rewards = [d['test_reward'] for d in ppo_data]
        ax1.plot(epochs, rewards, 'o-', label='PPO Standard', linewidth=2, markersize=6)

    if ppo_arith_data:
        epochs = [d['epoch'] for d in ppo_arith_data]
        rewards = [d['test_reward'] for d in ppo_arith_data]
        ax1.plot(epochs, rewards, 's--', label='PPO Arithmetic', linewidth=2, markersize=6)

    # Add baseline markers
    if base_data:
        ax1.axhline(y=base_data[0]['test_reward'], color='red', linestyle=':', alpha=0.7, label='Base Model')
    if sft_data:
        ax1.axhline(y=sft_data[0]['test_reward'], color='green', linestyle=':', alpha=0.7, label='SFT Baseline')

    ax1.set_xlabel('PPO Epoch')
    ax1.set_ylabel('Average Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Test Set Accuracy
    ax2.set_title('Test Set Accuracy Progression')
    if ppo_data:
        epochs = [d['epoch'] for d in ppo_data]
        accuracies = [d['test_accuracy'] * 100 for d in ppo_data]
        ax2.plot(epochs, accuracies, 'o-', label='PPO Standard', linewidth=2, markersize=6)

    if ppo_arith_data:
        epochs = [d['epoch'] for d in ppo_arith_data]
        accuracies = [d['test_accuracy'] * 100 for d in ppo_arith_data]
        ax2.plot(epochs, accuracies, 's--', label='PPO Arithmetic', linewidth=2, markersize=6)

    # Add baseline markers
    if base_data:
        ax2.axhline(y=base_data[0]['test_accuracy'] * 100, color='red', linestyle=':', alpha=0.7, label='Base Model')
    if sft_data:
        ax2.axhline(y=sft_data[0]['test_accuracy'] * 100, color='green', linestyle=':', alpha=0.7, label='SFT Baseline')

    ax2.set_xlabel('PPO Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Validation Set Comparison
    ax3.set_title('Validation Set: Reward vs Accuracy')
    if ppo_data:
        epochs = [d['epoch'] for d in ppo_data]
        rewards = [d['validation_reward'] for d in ppo_data]
        accuracies = [d['validation_accuracy'] * 100 for d in ppo_data]

        ax3_twin = ax3.twinx()
        line1 = ax3.plot(epochs, rewards, 'o-', color='blue', label='Reward', linewidth=2, markersize=6)
        line2 = ax3_twin.plot(epochs, accuracies, 's--', color='orange', label='Accuracy (%)', linewidth=2, markersize=6)

        ax3.set_xlabel('PPO Epoch')
        ax3.set_ylabel('Average Reward', color='blue')
        ax3_twin.set_ylabel('Accuracy (%)', color='orange')

        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax3.legend(lines, labels, loc='center right')

    ax3.grid(True, alpha=0.3)

    # Plot 4: All datasets reward comparison
    ax4.set_title('Reward Progression Across All Datasets')
    if ppo_data:
        epochs = [d['epoch'] for d in ppo_data]
        test_rewards = [d['test_reward'] for d in ppo_data]
        val_rewards = [d['validation_reward'] for d in ppo_data]
        train_rewards = [d['train_reward'] for d in ppo_data]

        ax4.plot(epochs, test_rewards, 'o-', label='Test', linewidth=2, markersize=6)
        ax4.plot(epochs, val_rewards, 's-', label='Validation', linewidth=2, markersize=6)
        ax4.plot(epochs, train_rewards, '^-', label='Train_100', linewidth=2, markersize=6)

    ax4.set_xlabel('PPO Epoch')
    ax4.set_ylabel('Average Reward')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the plot
    output_path = os.path.join(output_dir, 'ppo_reward_progression.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print("Reward progression plot saved to: " + output_path)

    return output_path

def create_summary_table(data):
    """Create a summary table of the progression."""
    print("\n" + "="*80)
    print("PPO TRAINING PROGRESSION SUMMARY")
    print("="*80)

    # Sort all data
    sorted_data = []
    for model_name, metrics in data.items():
        sorted_data.append((model_name, metrics))

    # Sort by training type and epoch
    def sort_key(item):
        metrics = item[1]
        if metrics['training_type'] == 'base':
            return (-2, 0)
        elif metrics['training_type'] == 'sft':
            return (-1, 0)
        elif metrics['training_type'] == 'ppo':
            return (0, metrics['epoch'])
        elif metrics['training_type'] == 'ppo-arith':
            return (1, metrics['epoch'])
        return (2, 0)

    sorted_data = sorted(sorted_data, key=sort_key)

    # Print table
    print(f"{'Model':<35} {'Type':<10} {'Epoch':<6} {'Test Acc':<9} {'Val Acc':<8} {'Test Rew':<10} {'Val Rew':<10}")
    print("-" * 80)

    for model_name, metrics in sorted_data:
        short_name = model_name.replace("qwen-3-0.6B-", "").replace("_ca", "")
        if len(short_name) > 32:
            short_name = short_name[:29] + "..."

        epoch_str = str(metrics['epoch']) if metrics['epoch'] >= 0 else 'N/A'
        test_acc = f"{metrics['test_accuracy']*100:.1f}%"
        val_acc = f"{metrics['validation_accuracy']*100:.1f}%"
        test_rew = f"{metrics['test_reward']:.3f}"
        val_rew = f"{metrics['validation_reward']:.3f}"

        print(f"{short_name:<35} {metrics['training_type']:<10} {epoch_str:<6} {test_acc:<9} {val_acc:<8} {test_rew:<10} {val_rew:<10}")

def main():
    # Directory containing the JSON files
    data_dir = "/Users/ammarh/Library/Mobile Documents/iCloud~md~obsidian/Documents/tech/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo"

    print("Loading checkpoint data...")
    data = load_checkpoint_data(data_dir)

    print("Loaded " + str(len(data)) + " checkpoints")

    # Create summary table
    create_summary_table(data)

    # Create reward plots
    print("\nCreating reward progression plots...")
    plot_path = create_reward_plots(data, data_dir)

    print("Analysis complete!")
    print("Plot saved to: " + plot_path)

if __name__ == "__main__":
    main()