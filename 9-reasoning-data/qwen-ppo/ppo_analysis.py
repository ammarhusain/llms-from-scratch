#!/usr/bin/env python3
"""
PPO Post-Training Analysis Script
Analyzes the performance of PPO post-training runs compared to baseline model
"""

import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def parse_filename(filename: str) -> Tuple[str, int]:
    """
    Parse filename to extract training type and epoch number
    Returns: (training_type, epoch_number)
    """
    if 'ppo-arith' in filename:
        match = re.search(r'ppo-arith_e(\d+)', filename)
        return ('ppo-arith', int(match.group(1)) if match else 0)
    elif 'ppo_e' in filename:
        match = re.search(r'ppo_e(\d+)', filename)
        return ('ppo', int(match.group(1)) if match else 0)
    else:
        return ('baseline', 0)

def load_results(data_dir: str) -> Dict:
    """Load all result files and organize by training type and epoch"""
    results = {'baseline': {}, 'ppo': {}, 'ppo-arith': {}}

    for filename in os.listdir(data_dir):
        if filename.endswith('_ca.json'):
            filepath = os.path.join(data_dir, filename)
            with open(filepath, 'r') as f:
                data = json.load(f)

            training_type, epoch = parse_filename(filename)
            if training_type == 'baseline':
                results[training_type] = data
            else:
                results[training_type][epoch] = data

    return results

def extract_metrics(results: Dict) -> pd.DataFrame:
    """Extract key metrics from all runs into a DataFrame"""
    rows = []

    # Process baseline
    if 'baseline' in results and results['baseline']:
        for section in ['test', 'validation', 'train_100']:
            if section in results['baseline']['section_summaries']:
                sec_data = results['baseline']['section_summaries'][section]
                rows.append({
                    'training_type': 'baseline',
                    'epoch': 0,
                    'section': section,
                    'accuracy': sec_data['accuracy'],
                    'average_reward': sec_data['average_reward'],
                    'min_reward': sec_data['min_reward'],
                    'max_reward': sec_data['max_reward'],
                    'correct_answers': sec_data['correct_answers'],
                    'total_entries': sec_data['total_entries']
                })

    # Process PPO runs
    for training_type in ['ppo', 'ppo-arith']:
        for epoch, data in results[training_type].items():
            for section in ['test', 'validation', 'train_100']:
                if section in data['section_summaries']:
                    sec_data = data['section_summaries'][section]
                    rows.append({
                        'training_type': training_type,
                        'epoch': epoch,
                        'section': section,
                        'accuracy': sec_data['accuracy'],
                        'average_reward': sec_data['average_reward'],
                        'min_reward': sec_data['min_reward'],
                        'max_reward': sec_data['max_reward'],
                        'correct_answers': sec_data['correct_answers'],
                        'total_entries': sec_data['total_entries']
                    })

    return pd.DataFrame(rows)

def extract_individual_scores(results: Dict) -> Dict:
    """Extract individual reward and judge scores for histogram analysis"""
    all_scores = {}

    # Process baseline
    if 'baseline' in results and results['baseline']:
        for section in ['test', 'validation', 'train_100']:
            if section in results['baseline']['detailed_results']:
                rewards = []
                judge_scores = []
                for item in results['baseline']['detailed_results'][section]:
                    rewards.append(item['s_reward'])
                    judge_scores.append(item['s_judge'])
                all_scores[('baseline', 0, section)] = {'rewards': rewards, 'judge_scores': judge_scores}

    # Process PPO runs
    for training_type in ['ppo', 'ppo-arith']:
        for epoch, data in results[training_type].items():
            for section in ['test', 'validation', 'train_100']:
                if section in data['detailed_results']:
                    rewards = []
                    judge_scores = []
                    for item in data['detailed_results'][section]:
                        rewards.append(item['s_reward'])
                        judge_scores.append(item['s_judge'])
                    all_scores[(training_type, epoch, section)] = {'rewards': rewards, 'judge_scores': judge_scores}

    return all_scores

def create_performance_plots(df: pd.DataFrame, output_dir: str):
    """Create performance trend plots"""

    # 1. Accuracy over epochs
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for i, section in enumerate(['test', 'validation', 'train_100']):
        section_df = df[df['section'] == section]

        # Plot baseline
        baseline_acc = section_df[section_df['training_type'] == 'baseline']['accuracy'].iloc[0] if len(section_df[section_df['training_type'] == 'baseline']) > 0 else None
        if baseline_acc is not None:
            axes[i].axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2, label='Baseline')

        # Plot PPO runs
        for training_type in ['ppo', 'ppo-arith']:
            type_df = section_df[section_df['training_type'] == training_type].sort_values('epoch')
            if len(type_df) > 0:
                axes[i].plot(type_df['epoch'], type_df['accuracy'], 'o-',
                           label=f'{training_type.upper()}', linewidth=2, markersize=8)

        axes[i].set_title(f'Accuracy - {section.title()}', fontsize=14)
        axes[i].set_xlabel('Epoch', fontsize=12)
        axes[i].set_ylabel('Accuracy', fontsize=12)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/accuracy_trends.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Average Reward over epochs
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for i, section in enumerate(['test', 'validation', 'train_100']):
        section_df = df[df['section'] == section]

        # Plot baseline
        baseline_reward = section_df[section_df['training_type'] == 'baseline']['average_reward'].iloc[0] if len(section_df[section_df['training_type'] == 'baseline']) > 0 else None
        if baseline_reward is not None:
            axes[i].axhline(y=baseline_reward, color='red', linestyle='--', linewidth=2, label='Baseline')

        # Plot PPO runs
        for training_type in ['ppo', 'ppo-arith']:
            type_df = section_df[section_df['training_type'] == training_type].sort_values('epoch')
            if len(type_df) > 0:
                axes[i].plot(type_df['epoch'], type_df['average_reward'], 'o-',
                           label=f'{training_type.upper()}', linewidth=2, markersize=8)

        axes[i].set_title(f'Average Reward - {section.title()}', fontsize=14)
        axes[i].set_xlabel('Epoch', fontsize=12)
        axes[i].set_ylabel('Average Reward', fontsize=12)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/reward_trends.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_histogram_plots(scores: Dict, output_dir: str):
    """Create histogram plots for rewards and judge scores"""

    # Get all available epochs for both training types
    ppo_epochs = set()
    ppo_arith_epochs = set()

    for key in scores.keys():
        training_type, epoch, section = key
        if training_type == 'ppo':
            ppo_epochs.add(epoch)
        elif training_type == 'ppo-arith':
            ppo_arith_epochs.add(epoch)

    ppo_epochs = sorted(list(ppo_epochs))
    ppo_arith_epochs = sorted(list(ppo_arith_epochs))

    # Create reward histograms for PPO
    sections = ['test', 'validation', 'train_100']
    n_epochs = len(ppo_epochs)

    fig, axes = plt.subplots(3, n_epochs + 1, figsize=(5 * (n_epochs + 1), 15))
    if n_epochs == 0:
        return

    for i, section in enumerate(sections):
        # Plot baseline
        baseline_rewards = None
        for key, data in scores.items():
            training_type, epoch, sec = key
            if training_type == 'baseline' and sec == section:
                baseline_rewards = data['rewards']
                break

        if baseline_rewards:
            axes[i, 0].hist(baseline_rewards, bins=20, alpha=0.7, color='red', edgecolor='black')
            axes[i, 0].set_title(f'{section.title()} - Baseline\nMean: {np.mean(baseline_rewards):.3f}')
            axes[i, 0].set_ylabel('Frequency')

        # Plot PPO epochs
        for j, epoch in enumerate(ppo_epochs):
            ppo_rewards = None
            for key, data in scores.items():
                training_type, ep, sec = key
                if training_type == 'ppo' and ep == epoch and sec == section:
                    ppo_rewards = data['rewards']
                    break

            if ppo_rewards:
                axes[i, j+1].hist(ppo_rewards, bins=20, alpha=0.7, color='blue', edgecolor='black')
                axes[i, j+1].set_title(f'{section.title()} - PPO Epoch {epoch}\nMean: {np.mean(ppo_rewards):.3f}')

        if i == 2:  # Bottom row
            for j in range(n_epochs + 1):
                axes[i, j].set_xlabel('Reward')

    plt.suptitle('Reward Distributions - PPO Training', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/reward_histograms_ppo.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Create reward histograms for PPO-Arith
    if ppo_arith_epochs:
        n_epochs_arith = len(ppo_arith_epochs)
        fig, axes = plt.subplots(3, n_epochs_arith + 1, figsize=(5 * (n_epochs_arith + 1), 15))

        for i, section in enumerate(sections):
            # Plot baseline
            if baseline_rewards:
                axes[i, 0].hist(baseline_rewards, bins=20, alpha=0.7, color='red', edgecolor='black')
                axes[i, 0].set_title(f'{section.title()} - Baseline\nMean: {np.mean(baseline_rewards):.3f}')
                axes[i, 0].set_ylabel('Frequency')

            # Plot PPO-Arith epochs
            for j, epoch in enumerate(ppo_arith_epochs):
                ppo_arith_rewards = None
                for key, data in scores.items():
                    training_type, ep, sec = key
                    if training_type == 'ppo-arith' and ep == epoch and sec == section:
                        ppo_arith_rewards = data['rewards']
                        break

                if ppo_arith_rewards:
                    axes[i, j+1].hist(ppo_arith_rewards, bins=20, alpha=0.7, color='green', edgecolor='black')
                    axes[i, j+1].set_title(f'{section.title()} - PPO-Arith Epoch {epoch}\nMean: {np.mean(ppo_arith_rewards):.3f}')

            if i == 2:  # Bottom row
                for j in range(n_epochs_arith + 1):
                    axes[i, j].set_xlabel('Reward')

        plt.suptitle('Reward Distributions - PPO-Arith Training', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/reward_histograms_ppo_arith.png', dpi=300, bbox_inches='tight')
        plt.close()

    # Judge Score histograms for PPO
    fig, axes = plt.subplots(3, n_epochs + 1, figsize=(5 * (n_epochs + 1), 15))

    for i, section in enumerate(sections):
        # Get baseline judge scores
        baseline_scores = None
        for key, data in scores.items():
            training_type, epoch, sec = key
            if training_type == 'baseline' and sec == section:
                baseline_scores = data['judge_scores']
                break

        # Plot baseline
        if baseline_scores:
            axes[i, 0].hist(baseline_scores, bins=20, alpha=0.7, color='red', edgecolor='black')
            axes[i, 0].set_title(f'{section.title()} - Baseline\nMean: {np.mean(baseline_scores):.1f}')
            axes[i, 0].set_ylabel('Frequency')

        # Plot PPO epochs
        for j, epoch in enumerate(ppo_epochs):
            ppo_scores = None
            for key, data in scores.items():
                training_type, ep, sec = key
                if training_type == 'ppo' and ep == epoch and sec == section:
                    ppo_scores = data['judge_scores']
                    break

            if ppo_scores:
                axes[i, j+1].hist(ppo_scores, bins=20, alpha=0.7, color='blue', edgecolor='black')
                axes[i, j+1].set_title(f'{section.title()} - PPO Epoch {epoch}\nMean: {np.mean(ppo_scores):.1f}')

        if i == 2:  # Bottom row
            for j in range(n_epochs + 1):
                axes[i, j].set_xlabel('Judge Score')

    plt.suptitle('Judge Score Distributions - PPO Training', fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/judge_score_histograms_ppo.png', dpi=300, bbox_inches='tight')
    plt.close()

def generate_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics table"""
    summary_rows = []

    for training_type in df['training_type'].unique():
        if training_type == 'baseline':
            subset = df[df['training_type'] == training_type]
            for _, row in subset.iterrows():
                summary_rows.append({
                    'Training Type': 'Baseline',
                    'Epoch': 0,
                    'Section': row['section'],
                    'Accuracy': f"{row['accuracy']:.3f}",
                    'Avg Reward': f"{row['average_reward']:.4f}",
                    'Reward Range': f"{row['min_reward']:.3f}-{row['max_reward']:.3f}"
                })
        else:
            subset = df[df['training_type'] == training_type]
            for epoch in sorted(subset['epoch'].unique()):
                epoch_data = subset[subset['epoch'] == epoch]
                for _, row in epoch_data.iterrows():
                    summary_rows.append({
                        'Training Type': training_type.upper(),
                        'Epoch': epoch,
                        'Section': row['section'],
                        'Accuracy': f"{row['accuracy']:.3f}",
                        'Avg Reward': f"{row['average_reward']:.4f}",
                        'Reward Range': f"{row['min_reward']:.3f}-{row['max_reward']:.3f}"
                    })

    return pd.DataFrame(summary_rows)

def main():
    # Configuration
    data_dir = '/Users/ammarh/Library/Mobile Documents/iCloud~md~obsidian/Documents/tech/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo'
    output_dir = data_dir

    print("Loading PPO training results...")
    results = load_results(data_dir)

    print("Extracting metrics...")
    df = extract_metrics(results)

    print("Extracting individual scores...")
    scores = extract_individual_scores(results)

    print("Creating performance plots...")
    create_performance_plots(df, output_dir)

    print("Creating histogram plots...")
    create_histogram_plots(scores, output_dir)

    print("Generating summary table...")
    summary_table = generate_summary_table(df)

    # Save summary table
    summary_table.to_csv(f'{output_dir}/summary_statistics.csv', index=False)

    # Print summary statistics
    print("\n" + "="*80)
    print("PPO POST-TRAINING ANALYSIS SUMMARY")
    print("="*80)

    print("\nBaseline Performance:")
    baseline_df = df[df['training_type'] == 'baseline']
    for _, row in baseline_df.iterrows():
        print(f"  {row['section']}: Accuracy={row['accuracy']:.3f}, Avg Reward={row['average_reward']:.4f}")

    print("\nPPO Training Progression (Test Set):")
    test_ppo = df[(df['training_type'] == 'ppo') & (df['section'] == 'test')].sort_values('epoch')
    for _, row in test_ppo.iterrows():
        print(f"  Epoch {row['epoch']}: Accuracy={row['accuracy']:.3f}, Avg Reward={row['average_reward']:.4f}")

    print("\nPPO-Arith Training Progression (Test Set):")
    test_ppo_arith = df[(df['training_type'] == 'ppo-arith') & (df['section'] == 'test')].sort_values('epoch')
    for _, row in test_ppo_arith.iterrows():
        print(f"  Epoch {row['epoch']}: Accuracy={row['accuracy']:.3f}, Avg Reward={row['average_reward']:.4f}")

    print(f"\nPlots saved to: {output_dir}")
    print("- accuracy_trends.png")
    print("- reward_trends.png")
    print("- reward_histograms_ppo.png")
    print("- reward_histograms_ppo_arith.png")
    print("- judge_score_histograms_ppo.png")
    print("- summary_statistics.csv")

if __name__ == "__main__":
    main()