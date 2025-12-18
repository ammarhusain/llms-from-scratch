#!/usr/bin/env python3
import json
import os
from pathlib import Path

def parse_reason_results(directory):
    """Parse all JSON files in the reason-full directory and extract key metrics."""
    results = []

    files = sorted([f for f in os.listdir(directory) if f.endswith('.json')])

    for filename in files:
        filepath = os.path.join(directory, filename)

        with open(filepath, 'r') as f:
            data = json.load(f)

        model_name = data['model_name']

        # Extract learning rate and epoch
        if '1e5lr' in model_name:
            lr = '1e-5'
        elif '1e6lr' in model_name:
            lr = '1e-6'
        else:
            lr = 'unknown'

        if 'sft-reason_e1-ppo_e20' in model_name:
            epoch = 'baseline'
        else:
            # Extract epoch from the name
            import re
            epoch_match = re.search(r'ppo_e(\d+)', model_name)
            if epoch_match:
                epoch = int(epoch_match.group(1))
            else:
                epoch = 'unknown'

        # Extract metrics for test and validation sets
        for section in ['test', 'validation']:
            if section in data['section_summaries']:
                section_data = data['section_summaries'][section]

                result = {
                    'model_name': model_name,
                    'learning_rate': lr,
                    'epoch': epoch,
                    'section': section,
                    'total_entries': section_data['total_entries'],
                    'correct_answers': section_data['correct_answers'],
                    'accuracy': section_data['accuracy'],
                    'has_reasoning': section_data['has_reasoning'],
                    'proper_format': section_data['proper_format'],
                    'format_compliance': section_data['proper_format'] / section_data['total_entries'],
                    'reasoning_rate': section_data['has_reasoning'] / section_data['total_entries'],
                    'average_reward': section_data['average_reward'],
                    'min_reward': section_data['min_reward'],
                    'max_reward': section_data['max_reward']
                }
                results.append(result)

    return results

def format_results_table(results):
    """Format results into a readable table."""
    # Separate by learning rate
    lr_1e5_test = [r for r in results if r['learning_rate'] == '1e-5' and r['section'] == 'test' and r['epoch'] != 'baseline']
    lr_1e5_val = [r for r in results if r['learning_rate'] == '1e-5' and r['section'] == 'validation' and r['epoch'] != 'baseline']
    lr_1e6_test = [r for r in results if r['learning_rate'] == '1e-6' and r['section'] == 'test' and r['epoch'] != 'baseline']
    lr_1e6_val = [r for r in results if r['learning_rate'] == '1e-6' and r['section'] == 'validation' and r['epoch'] != 'baseline']
    baseline_test = [r for r in results if r['epoch'] == 'baseline' and r['section'] == 'test']
    baseline_val = [r for r in results if r['epoch'] == 'baseline' and r['section'] == 'validation']

    # Sort by epoch
    lr_1e5_test.sort(key=lambda x: x['epoch'])
    lr_1e5_val.sort(key=lambda x: x['epoch'])
    lr_1e6_test.sort(key=lambda x: x['epoch'])
    lr_1e6_val.sort(key=lambda x: x['epoch'])

    output = []

    # Baseline results
    if baseline_test:
        b = baseline_test[0]
        output.append("## Baseline Performance (SFT Model) - Generic Reasoning Dataset")
        output.append("")
        output.append("### Test Set")
        output.append(f"- **Accuracy**: {b['accuracy']:.3f} ({b['correct_answers']}/{b['total_entries']})")
        output.append(f"- **Reasoning Rate**: {b['reasoning_rate']:.3f}")
        output.append(f"- **Format Compliance**: {b['format_compliance']:.3f}")
        output.append(f"- **Average Reward**: {b['average_reward']:.3f}")
        output.append("")

    if baseline_val:
        b = baseline_val[0]
        output.append("### Validation Set")
        output.append(f"- **Accuracy**: {b['accuracy']:.3f} ({b['correct_answers']}/{b['total_entries']})")
        output.append(f"- **Reasoning Rate**: {b['reasoning_rate']:.3f}")
        output.append(f"- **Format Compliance**: {b['format_compliance']:.3f}")
        output.append(f"- **Average Reward**: {b['average_reward']:.3f}")
        output.append("")

    # Learning rate comparison tables
    output.append("## Learning Rate Comparison - Generic Reasoning Dataset")
    output.append("")
    output.append("### Test Set Results")
    output.append("")

    output.append("#### Learning Rate 1e-5")
    output.append("")
    output.append("| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |")
    output.append("|-------|----------|-----------|--------|------------|------------|------------|")
    for r in lr_1e5_test:
        output.append(f"| {r['epoch']:2d}    | {r['accuracy']:.3f}    | {r['reasoning_rate']:.3f}     | {r['format_compliance']:.3f}  | {r['average_reward']:.3f}      | {r['min_reward']:.3f}      | {r['max_reward']:.3f}      |")
    output.append("")

    output.append("#### Learning Rate 1e-6")
    output.append("")
    output.append("| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |")
    output.append("|-------|----------|-----------|--------|------------|------------|------------|")
    for r in lr_1e6_test:
        output.append(f"| {r['epoch']:2d}    | {r['accuracy']:.3f}    | {r['reasoning_rate']:.3f}     | {r['format_compliance']:.3f}  | {r['average_reward']:.3f}      | {r['min_reward']:.3f}      | {r['max_reward']:.3f}      |")
    output.append("")

    output.append("### Validation Set Results")
    output.append("")

    output.append("#### Learning Rate 1e-5")
    output.append("")
    output.append("| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |")
    output.append("|-------|----------|-----------|--------|------------|------------|------------|")
    for r in lr_1e5_val:
        output.append(f"| {r['epoch']:2d}    | {r['accuracy']:.3f}    | {r['reasoning_rate']:.3f}     | {r['format_compliance']:.3f}  | {r['average_reward']:.3f}      | {r['min_reward']:.3f}      | {r['max_reward']:.3f}      |")
    output.append("")

    output.append("#### Learning Rate 1e-6")
    output.append("")
    output.append("| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |")
    output.append("|-------|----------|-----------|--------|------------|------------|------------|")
    for r in lr_1e6_val:
        output.append(f"| {r['epoch']:2d}    | {r['accuracy']:.3f}    | {r['reasoning_rate']:.3f}     | {r['format_compliance']:.3f}  | {r['average_reward']:.3f}      | {r['min_reward']:.3f}      | {r['max_reward']:.3f}      |")
    output.append("")

    return '\n'.join(output)

if __name__ == "__main__":
    directory = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"
    results = parse_reason_results(directory)

    print("Raw results summary:")
    for r in results[:5]:  # Show first 5 results
        print(f"Model: {r['model_name']}, LR: {r['learning_rate']}, Epoch: {r['epoch']}, Section: {r['section']}")
        print(f"  Accuracy: {r['accuracy']:.3f}, Format: {r['format_compliance']:.3f}, Reward: {r['average_reward']:.3f}")

    print("\n" + "="*80)
    print("FORMATTED TABLE OUTPUT:")
    print("="*80)
    print(format_results_table(results))