#!/usr/bin/env python3
"""
Detailed Reward Histogram Analysis Script
Creates comprehensive histograms of individual reward scores for each PPO run
"""

import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Set style for better plots
try:
    plt.style.use('seaborn-v0_8')
except:
    plt.style.use('seaborn')

def parse_filename(filename):
    """Parse filename to extract training type and epoch number"""
    if 'ppo-arith' in filename:
        match = re.search(r'ppo-arith_e(\d+)', filename)
        return ('ppo-arith', int(match.group(1)) if match else 0)
    elif 'ppo_e' in filename:
        match = re.search(r'ppo_e(\d+)', filename)
        return ('ppo', int(match.group(1)) if match else 0)
    else:
        return ('baseline', 0)

def load_all_reward_data(data_dir):
    """Load all individual reward scores from all runs"""
    all_data = {}

    for filename in os.listdir(data_dir):
        if filename.endswith('_ca.json'):
            filepath = os.path.join(data_dir, filename)
            with open(filepath, 'r') as f:
                data = json.load(f)

            training_type, epoch = parse_filename(filename)

            # Extract individual rewards for each section
            for section in ['test', 'validation', 'train_100']:
                if section in data['detailed_results']:
                    rewards = []
                    judge_scores = []
                    for item in data['detailed_results'][section]:
                        rewards.append(item['s_reward'])
                        judge_scores.append(item['s_judge'])

                    key = f"{training_type}_e{epoch}_{section}" if training_type != 'baseline' else f"baseline_{section}"
                    all_data[key] = {
                        'rewards': rewards,
                        'judge_scores': judge_scores,
                        'training_type': training_type,
                        'epoch': epoch,
                        'section': section
                    }

    return all_data

def create_comprehensive_reward_histograms(all_data, output_dir):
    """Create detailed histograms for all runs and sections"""

    # Separate data by training type and section
    sections = ['test', 'validation', 'train_100']

    # Get all epochs for each training type
    ppo_epochs = []
    ppo_arith_epochs = []

    for key, data in all_data.items():
        if data['training_type'] == 'ppo':
            ppo_epochs.append(data['epoch'])
        elif data['training_type'] == 'ppo-arith':
            ppo_arith_epochs.append(data['epoch'])

    ppo_epochs = sorted(list(set(ppo_epochs)))
    ppo_arith_epochs = sorted(list(set(ppo_arith_epochs)))

    print(f"PPO epochs found: {ppo_epochs}")
    print(f"PPO-Arith epochs found: {ppo_arith_epochs}")

    # 1. Create reward histograms for each section comparing all runs
    for section in sections:
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(f'Reward Distributions - {section.title()} Set', fontsize=16, fontweight='bold')

        # Row 1: PPO runs
        baseline_key = f"baseline_{section}"
        if baseline_key in all_data:
            baseline_rewards = all_data[baseline_key]['rewards']

            # Baseline plot
            axes[0, 0].hist(baseline_rewards, bins=25, alpha=0.7, color='red', edgecolor='black', density=True)
            axes[0, 0].set_title(f'Baseline\nMean: {np.mean(baseline_rewards):.4f}\nStd: {np.std(baseline_rewards):.4f}')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].grid(True, alpha=0.3)

            # PPO epoch 5 and 20 comparisons
            ppo_e5_key = f"ppo_e5_{section}"
            ppo_e20_key = f"ppo_e20_{section}"

            if ppo_e5_key in all_data:
                ppo5_rewards = all_data[ppo_e5_key]['rewards']
                axes[0, 1].hist(ppo5_rewards, bins=25, alpha=0.7, color='blue', edgecolor='black', density=True)
                axes[0, 1].set_title(f'PPO Epoch 5\nMean: {np.mean(ppo5_rewards):.4f}\nStd: {np.std(ppo5_rewards):.4f}')
                axes[0, 1].grid(True, alpha=0.3)

            if ppo_e20_key in all_data:
                ppo20_rewards = all_data[ppo_e20_key]['rewards']
                axes[0, 2].hist(ppo20_rewards, bins=25, alpha=0.7, color='darkblue', edgecolor='black', density=True)
                axes[0, 2].set_title(f'PPO Epoch 20\nMean: {np.mean(ppo20_rewards):.4f}\nStd: {np.std(ppo20_rewards):.4f}')
                axes[0, 2].grid(True, alpha=0.3)

        # Row 2: PPO-Arith runs
        ppo_arith_e5_key = f"ppo-arith_e5_{section}"
        ppo_arith_e20_key = f"ppo-arith_e20_{section}"

        # Repeat baseline for comparison
        if baseline_key in all_data:
            axes[1, 0].hist(baseline_rewards, bins=25, alpha=0.7, color='red', edgecolor='black', density=True)
            axes[1, 0].set_title(f'Baseline (Reference)\nMean: {np.mean(baseline_rewards):.4f}\nStd: {np.std(baseline_rewards):.4f}')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].set_xlabel('Reward')
            axes[1, 0].grid(True, alpha=0.3)

        if ppo_arith_e5_key in all_data:
            ppo_arith5_rewards = all_data[ppo_arith_e5_key]['rewards']
            axes[1, 1].hist(ppo_arith5_rewards, bins=25, alpha=0.7, color='green', edgecolor='black', density=True)
            axes[1, 1].set_title(f'PPO-Arith Epoch 5\nMean: {np.mean(ppo_arith5_rewards):.4f}\nStd: {np.std(ppo_arith5_rewards):.4f}')
            axes[1, 1].set_xlabel('Reward')
            axes[1, 1].grid(True, alpha=0.3)

        if ppo_arith_e20_key in all_data:
            ppo_arith20_rewards = all_data[ppo_arith_e20_key]['rewards']
            axes[1, 2].hist(ppo_arith20_rewards, bins=25, alpha=0.7, color='darkgreen', edgecolor='black', density=True)
            axes[1, 2].set_title(f'PPO-Arith Epoch 20\nMean: {np.mean(ppo_arith20_rewards):.4f}\nStd: {np.std(ppo_arith20_rewards):.4f}')
            axes[1, 2].set_xlabel('Reward')
            axes[1, 2].grid(True, alpha=0.3)

        # Set consistent x-axis limits
        all_rewards = []
        for key, data in all_data.items():
            if section in key:
                all_rewards.extend(data['rewards'])

        if all_rewards:
            x_min, x_max = min(all_rewards), max(all_rewards)
            for ax in axes.flatten():
                ax.set_xlim(x_min - 0.01, x_max + 0.01)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/detailed_reward_histograms_{section}.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 2. Create evolution plots showing how distributions change over epochs
    for section in sections:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Reward Distribution Evolution - {section.title()} Set', fontsize=16)

        # PPO evolution
        baseline_key = f"baseline_{section}"
        if baseline_key in all_data:
            baseline_rewards = all_data[baseline_key]['rewards']
            axes[0].hist(baseline_rewards, bins=20, alpha=0.4, color='red', label='Baseline', density=True)

        colors = ['lightblue', 'blue', 'darkblue']
        epochs_to_show = [5, 10, 20]

        for i, epoch in enumerate(epochs_to_show):
            key = f"ppo_e{epoch}_{section}"
            if key in all_data:
                rewards = all_data[key]['rewards']
                axes[0].hist(rewards, bins=20, alpha=0.6, color=colors[i],
                           label=f'PPO E{epoch}', density=True)

        axes[0].set_title('PPO Training Evolution')
        axes[0].set_xlabel('Reward')
        axes[0].set_ylabel('Density')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # PPO-Arith evolution
        if baseline_key in all_data:
            axes[1].hist(baseline_rewards, bins=20, alpha=0.4, color='red', label='Baseline', density=True)

        colors = ['lightgreen', 'green', 'darkgreen']
        for i, epoch in enumerate(epochs_to_show):
            key = f"ppo-arith_e{epoch}_{section}"
            if key in all_data:
                rewards = all_data[key]['rewards']
                axes[1].hist(rewards, bins=20, alpha=0.6, color=colors[i],
                           label=f'PPO-Arith E{epoch}', density=True)

        axes[1].set_title('PPO-Arith Training Evolution')
        axes[1].set_xlabel('Reward')
        axes[1].set_ylabel('Density')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/reward_evolution_{section}.png', dpi=300, bbox_inches='tight')
        plt.close()

def create_judge_score_histograms(all_data, output_dir):
    """Create detailed histograms for judge scores"""
    sections = ['test', 'validation', 'train_100']

    for section in sections:
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(f'Judge Score Distributions - {section.title()} Set', fontsize=16, fontweight='bold')

        # Row 1: PPO runs
        baseline_key = f"baseline_{section}"
        if baseline_key in all_data:
            baseline_scores = all_data[baseline_key]['judge_scores']

            # Baseline plot
            axes[0, 0].hist(baseline_scores, bins=range(0, 11), alpha=0.7, color='red', edgecolor='black', density=True)
            axes[0, 0].set_title(f'Baseline\nMean: {np.mean(baseline_scores):.2f}\nMode: {max(set(baseline_scores), key=baseline_scores.count)}')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].set_xticks(range(0, 11))
            axes[0, 0].grid(True, alpha=0.3)

            # PPO comparisons
            for i, epoch in enumerate([5, 20]):
                ppo_key = f"ppo_e{epoch}_{section}"
                if ppo_key in all_data:
                    ppo_scores = all_data[ppo_key]['judge_scores']
                    axes[0, i+1].hist(ppo_scores, bins=range(0, 11), alpha=0.7, color='blue', edgecolor='black', density=True)
                    axes[0, i+1].set_title(f'PPO Epoch {epoch}\nMean: {np.mean(ppo_scores):.2f}\nMode: {max(set(ppo_scores), key=ppo_scores.count)}')
                    axes[0, i+1].set_xticks(range(0, 11))
                    axes[0, i+1].grid(True, alpha=0.3)

        # Row 2: PPO-Arith runs
        if baseline_key in all_data:
            axes[1, 0].hist(baseline_scores, bins=range(0, 11), alpha=0.7, color='red', edgecolor='black', density=True)
            axes[1, 0].set_title(f'Baseline (Reference)\nMean: {np.mean(baseline_scores):.2f}\nMode: {max(set(baseline_scores), key=baseline_scores.count)}')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].set_xlabel('Judge Score')
            axes[1, 0].set_xticks(range(0, 11))
            axes[1, 0].grid(True, alpha=0.3)

            for i, epoch in enumerate([5, 20]):
                ppo_arith_key = f"ppo-arith_e{epoch}_{section}"
                if ppo_arith_key in all_data:
                    ppo_arith_scores = all_data[ppo_arith_key]['judge_scores']
                    axes[1, i+1].hist(ppo_arith_scores, bins=range(0, 11), alpha=0.7, color='green', edgecolor='black', density=True)
                    axes[1, i+1].set_title(f'PPO-Arith Epoch {epoch}\nMean: {np.mean(ppo_arith_scores):.2f}\nMode: {max(set(ppo_arith_scores), key=ppo_arith_scores.count)}')
                    axes[1, i+1].set_xlabel('Judge Score')
                    axes[1, i+1].set_xticks(range(0, 11))
                    axes[1, i+1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/detailed_judge_histograms_{section}.png', dpi=300, bbox_inches='tight')
        plt.close()

def generate_detailed_statistics(all_data, output_dir):
    """Generate detailed statistical analysis"""
    stats_data = []

    for key, data in all_data.items():
        rewards = data['rewards']
        judge_scores = data['judge_scores']

        stats_data.append({
            'run_id': key,
            'training_type': data['training_type'],
            'epoch': data['epoch'],
            'section': data['section'],
            'n_samples': len(rewards),
            'reward_mean': np.mean(rewards),
            'reward_std': np.std(rewards),
            'reward_min': np.min(rewards),
            'reward_max': np.max(rewards),
            'reward_median': np.median(rewards),
            'reward_q25': np.percentile(rewards, 25),
            'reward_q75': np.percentile(rewards, 75),
            'judge_mean': np.mean(judge_scores),
            'judge_std': np.std(judge_scores),
            'judge_mode': max(set(judge_scores), key=judge_scores.count),
            'perfect_scores': sum(1 for s in judge_scores if s == 10),
            'failing_scores': sum(1 for s in judge_scores if s <= 5)
        })

    stats_df = pd.DataFrame(stats_data)
    stats_df = stats_df.sort_values(['section', 'training_type', 'epoch'])
    stats_df.to_csv(f'{output_dir}/detailed_statistics.csv', index=False)

    return stats_df

def main():
    # Configuration
    data_dir = '/Users/ammarh/Library/Mobile Documents/iCloud~md~obsidian/Documents/tech/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo'
    output_dir = data_dir

    print("Loading detailed reward data from all runs...")
    all_data = load_all_reward_data(data_dir)

    print(f"Found {len(all_data)} run datasets")
    for key in sorted(all_data.keys()):
        print(f"  - {key}: {len(all_data[key]['rewards'])} samples")

    print("\nCreating comprehensive reward histograms...")
    create_comprehensive_reward_histograms(all_data, output_dir)

    print("Creating judge score histograms...")
    create_judge_score_histograms(all_data, output_dir)

    print("Generating detailed statistics...")
    stats_df = generate_detailed_statistics(all_data, output_dir)

    print("\n" + "="*80)
    print("DETAILED REWARD ANALYSIS SUMMARY")
    print("="*80)

    # Print summary statistics by section
    for section in ['test', 'validation', 'train_100']:
        print(f"\n{section.upper()} SET ANALYSIS:")
        section_data = stats_df[stats_df['section'] == section]

        baseline_row = section_data[section_data['training_type'] == 'baseline']
        if len(baseline_row) > 0:
            baseline = baseline_row.iloc[0]
            print(f"  Baseline: Reward={baseline['reward_mean']:.4f}±{baseline['reward_std']:.4f}, Judge={baseline['judge_mean']:.2f}")

        ppo_final = section_data[(section_data['training_type'] == 'ppo') & (section_data['epoch'] == 20)]
        if len(ppo_final) > 0:
            ppo = ppo_final.iloc[0]
            print(f"  PPO E20:  Reward={ppo['reward_mean']:.4f}±{ppo['reward_std']:.4f}, Judge={ppo['judge_mean']:.2f}")

        ppo_arith_final = section_data[(section_data['training_type'] == 'ppo-arith') & (section_data['epoch'] == 20)]
        if len(ppo_arith_final) > 0:
            ppo_arith = ppo_arith_final.iloc[0]
            print(f"  PPO-A E20: Reward={ppo_arith['reward_mean']:.4f}±{ppo_arith['reward_std']:.4f}, Judge={ppo_arith['judge_mean']:.2f}")

    print(f"\nDetailed visualizations saved to: {output_dir}")
    print("- detailed_reward_histograms_[section].png")
    print("- detailed_judge_histograms_[section].png")
    print("- reward_evolution_[section].png")
    print("- detailed_statistics.csv")

if __name__ == "__main__":
    main()