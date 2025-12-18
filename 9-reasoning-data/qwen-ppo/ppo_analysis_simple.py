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

# Set style for better plots
try:
    plt.style.use('seaborn-v0_8')
except:
    plt.style.use('seaborn')

def parse_filename(filename):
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

def load_results(data_dir):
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

def extract_metrics(results):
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

def extract_individual_scores(results):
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

def create_performance_plots(df, output_dir):
    """Create performance trend plots"""

    # 1. Accuracy over epochs
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for i, section in enumerate(['test', 'validation', 'train_100']):
        section_df = df[df['section'] == section]

        # Plot baseline
        baseline_data = section_df[section_df['training_type'] == 'baseline']
        if len(baseline_data) > 0:
            baseline_acc = baseline_data['accuracy'].iloc[0]
            axes[i].axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2, label='Baseline')

        # Plot PPO runs
        for training_type in ['ppo', 'ppo-arith']:
            type_df = section_df[section_df['training_type'] == training_type].sort_values('epoch')
            if len(type_df) > 0:
                axes[i].plot(type_df['epoch'], type_df['accuracy'], 'o-',
                           label=training_type.upper(), linewidth=2, markersize=8)

        axes[i].set_title('Accuracy - {}'.format(section.title()), fontsize=14)
        axes[i].set_xlabel('Epoch', fontsize=12)
        axes[i].set_ylabel('Accuracy', fontsize=12)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('{}/accuracy_trends.png'.format(output_dir), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Average Reward over epochs
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for i, section in enumerate(['test', 'validation', 'train_100']):
        section_df = df[df['section'] == section]

        # Plot baseline
        baseline_data = section_df[section_df['training_type'] == 'baseline']
        if len(baseline_data) > 0:
            baseline_reward = baseline_data['average_reward'].iloc[0]
            axes[i].axhline(y=baseline_reward, color='red', linestyle='--', linewidth=2, label='Baseline')

        # Plot PPO runs
        for training_type in ['ppo', 'ppo-arith']:
            type_df = section_df[section_df['training_type'] == training_type].sort_values('epoch')
            if len(type_df) > 0:
                axes[i].plot(type_df['epoch'], type_df['average_reward'], 'o-',
                           label=training_type.upper(), linewidth=2, markersize=8)

        axes[i].set_title('Average Reward - {}'.format(section.title()), fontsize=14)
        axes[i].set_xlabel('Epoch', fontsize=12)
        axes[i].set_ylabel('Average Reward', fontsize=12)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('{}/reward_trends.png'.format(output_dir), dpi=300, bbox_inches='tight')
    plt.close()

def create_histogram_plots(scores, output_dir):
    """Create histogram plots for rewards and judge scores"""

    # Get all available epochs for PPO
    ppo_epochs = set()
    for key in scores.keys():
        training_type, epoch, section = key
        if training_type == 'ppo':
            ppo_epochs.add(epoch)

    ppo_epochs = sorted(list(ppo_epochs))
    sections = ['test', 'validation', 'train_100']

    if len(ppo_epochs) == 0:
        return

    # Create reward histograms for PPO (comparing key epochs)
    key_epochs = [1, 5, 20]  # Focus on these epochs
    available_key_epochs = [e for e in key_epochs if e in ppo_epochs]

    if available_key_epochs:
        fig, axes = plt.subplots(3, len(available_key_epochs) + 1, figsize=(5 * (len(available_key_epochs) + 1), 15))

        for i, section in enumerate(sections):
            # Get baseline data
            baseline_rewards = None
            for key, data in scores.items():
                training_type, epoch, sec = key
                if training_type == 'baseline' and sec == section:
                    baseline_rewards = data['rewards']
                    break

            # Plot baseline
            if baseline_rewards:
                if len(available_key_epochs) == 1:
                    ax = axes[i, 0] if len(sections) > 1 else axes[0]
                else:
                    ax = axes[i, 0]
                ax.hist(baseline_rewards, bins=20, alpha=0.7, color='red', edgecolor='black')
                ax.set_title('{} - Baseline\nMean: {:.3f}'.format(section.title(), np.mean(baseline_rewards)))
                ax.set_ylabel('Frequency')

            # Plot PPO epochs
            for j, epoch in enumerate(available_key_epochs):
                ppo_rewards = None
                for key, data in scores.items():
                    training_type, ep, sec = key
                    if training_type == 'ppo' and ep == epoch and sec == section:
                        ppo_rewards = data['rewards']
                        break

                if ppo_rewards:
                    if len(available_key_epochs) == 1:
                        ax = axes[i, j+1] if len(sections) > 1 else axes[j+1]
                    else:
                        ax = axes[i, j+1]
                    ax.hist(ppo_rewards, bins=20, alpha=0.7, color='blue', edgecolor='black')
                    ax.set_title('{} - PPO Epoch {}\nMean: {:.3f}'.format(section.title(), epoch, np.mean(ppo_rewards)))

            if i == 2:  # Bottom row
                for j in range(len(available_key_epochs) + 1):
                    if len(available_key_epochs) == 1:
                        ax = axes[i, j] if len(sections) > 1 else axes[j]
                    else:
                        ax = axes[i, j]
                    ax.set_xlabel('Reward')

        plt.suptitle('Reward Distributions - PPO Training', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.savefig('{}/reward_histograms_ppo.png'.format(output_dir), dpi=300, bbox_inches='tight')
        plt.close()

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

    # Save summary table
    df.to_csv('{}/detailed_metrics.csv'.format(output_dir), index=False)

    # Print summary statistics
    print("\n" + "="*80)
    print("PPO POST-TRAINING ANALYSIS SUMMARY")
    print("="*80)

    print("\nBaseline Performance:")
    baseline_df = df[df['training_type'] == 'baseline']
    for _, row in baseline_df.iterrows():
        print("  {}: Accuracy={:.3f}, Avg Reward={:.4f}".format(
            row['section'], row['accuracy'], row['average_reward']))

    print("\nPPO Training Progression (Test Set):")
    test_ppo = df[(df['training_type'] == 'ppo') & (df['section'] == 'test')].sort_values('epoch')
    for _, row in test_ppo.iterrows():
        print("  Epoch {}: Accuracy={:.3f}, Avg Reward={:.4f}".format(
            int(row['epoch']), row['accuracy'], row['average_reward']))

    print("\nPPO-Arith Training Progression (Test Set):")
    test_ppo_arith = df[(df['training_type'] == 'ppo-arith') & (df['section'] == 'test')].sort_values('epoch')
    for _, row in test_ppo_arith.iterrows():
        print("  Epoch {}: Accuracy={:.3f}, Avg Reward={:.4f}".format(
            int(row['epoch']), row['accuracy'], row['average_reward']))

    print("\nPlots saved to: {}".format(output_dir))
    print("- accuracy_trends.png")
    print("- reward_trends.png")
    print("- reward_histograms_ppo.png")
    print("- detailed_metrics.csv")

if __name__ == "__main__":
    main()