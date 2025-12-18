#!/usr/bin/env python3
import json
import os
import re
from collections import Counter

def extract_detailed_analysis(directory):
    """Extract detailed reward distributions, judge scores, and rationale analysis."""
    results = {}
    files = sorted([f for f in os.listdir(directory) if f.endswith('.json')])

    for filename in files:
        filepath = os.path.join(directory, filename)
        with open(filepath, 'r') as f:
            data = json.load(f)

        model_name = data['model_name']

        # Parse model info
        if '1e5lr' in model_name:
            lr = '1e5'
        elif '1e6lr' in model_name:
            lr = '1e6'
        else:
            lr = 'unknown'

        if 'sft-reason_e1-ppo_e20' in model_name:
            epoch = 'baseline'
        else:
            epoch_match = re.search(r'ppo_e(\d+)', model_name)
            epoch = int(epoch_match.group(1)) if epoch_match else 'unknown'

        # Extract detailed results for test and validation
        for section in ['test', 'validation']:
            if section in data['detailed_results']:
                section_data = data['detailed_results'][section]

                # Extract rewards
                rewards = []
                judge_scores = []
                rationales = []

                for entry in section_data:
                    if 's_reward' in entry:
                        rewards.append(entry['s_reward'])
                    if 's_judge_score' in entry:
                        judge_scores.append(entry['s_judge_score'])
                    if 's_judge_rationale' in entry:
                        rationales.append(entry['s_judge_rationale'])

                # Store results
                key = f"{lr}_e{epoch}_{section}"
                results[key] = {
                    'model_name': model_name,
                    'lr': lr,
                    'epoch': epoch,
                    'section': section,
                    'rewards': rewards,
                    'judge_scores': judge_scores,
                    'rationales': rationales
                }

    return results

def create_histogram(values, title, bins=20):
    """Create ASCII histogram."""
    if not values:
        return f"{title}\nNo data available\n"

    min_val = min(values)
    max_val = max(values)

    # Create bins
    bin_width = (max_val - min_val) / bins
    bin_edges = [min_val + i * bin_width for i in range(bins + 1)]
    bin_counts = [0] * bins

    for val in values:
        bin_idx = min(int((val - min_val) / bin_width), bins - 1)
        bin_counts[bin_idx] += 1

    # Create ASCII histogram
    max_count = max(bin_counts) if bin_counts else 1
    width = 50

    histogram = [f"{title}"]
    histogram.append(f"Range: {min_val:.3f} to {max_val:.3f}, Count: {len(values)}")
    histogram.append(f"Global bins: {min_val:.3f} to {max_val:.3f}")

    for i, count in enumerate(bin_counts):
        start = bin_edges[i]
        end = bin_edges[i + 1]
        bar_length = int((count / max_count) * width) if max_count > 0 else 0
        bar = "█" * bar_length
        histogram.append(f"{start:.3f}-{end:.3f} |{bar:<{width}} {count}")

    # Statistics
    mean_val = sum(values) / len(values)
    sorted_vals = sorted(values)
    median_val = sorted_vals[len(sorted_vals) // 2]
    std_val = (sum((x - mean_val) ** 2 for x in values) / len(values)) ** 0.5

    histogram.append(f"\n**Statistics**: Mean={mean_val:.3f}, Median={median_val:.3f}, StdDev={std_val:.3f}")

    return "\n".join(histogram) + "\n\n"

def analyze_rationales(rationales):
    """Analyze judge rationales for common themes."""
    if not rationales:
        return "No rationales available"

    themes = {
        'correct answer': 0,
        'incorrect answer': 0,
        'format issues': 0,
        'reasoning issues': 0,
        'complete failure': 0
    }

    sample_rationales = []

    for i, rationale in enumerate(rationales):
        if rationale:
            rationale_lower = rationale.lower()

            # Theme detection
            if any(phrase in rationale_lower for phrase in ['correct', 'right answer', 'accurate']):
                themes['correct answer'] += 1
            if any(phrase in rationale_lower for phrase in ['incorrect', 'wrong', 'error']):
                themes['incorrect answer'] += 1
            if any(phrase in rationale_lower for phrase in ['format', 'structure', 'numbered']):
                themes['format issues'] += 1
            if any(phrase in rationale_lower for phrase in ['reasoning', 'steps', 'logic']):
                themes['reasoning issues'] += 1
            if any(phrase in rationale_lower for phrase in ['failure', 'failed', 'completely']):
                themes['complete failure'] += 1

            # Collect sample rationales
            if len(sample_rationales) < 2:
                sample_rationales.append(f"{i+1}. {rationale[:150]}...")

    # Format analysis
    total = len(rationales)
    analysis = [f"**Total samples**: {total}", ""]
    analysis.append("**Theme breakdown**:")

    for theme, count in themes.items():
        percentage = (count / total * 100) if total > 0 else 0
        analysis.append(f"- {theme.title()}: {count} ({percentage:.1f}%)")

    analysis.append("")
    analysis.append("**Sample rationales**:")
    for sample in sample_rationales:
        analysis.append(sample)
        analysis.append("")

    return "\n".join(analysis)

if __name__ == "__main__":
    directory = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"
    results = extract_detailed_analysis(directory)

    print("=== REWARD DISTRIBUTION ANALYSIS ===")

    # Baseline first
    for key in sorted(results.keys()):
        if 'baseline' in key:
            r = results[key]
            print(f"\nBaseline SFT - {r['section'].title()}")
            print("=" * 30)
            print(create_histogram(r['rewards'], f"Baseline SFT Rewards - {r['section'].title()}"))

    # Then by learning rate and epoch
    for lr in ['1e5', '1e6']:
        print(f"\n{'='*60}")
        print(f"LEARNING RATE {lr}")
        print(f"{'='*60}")

        for section in ['test', 'validation']:
            print(f"\n{section.upper()} SET:")

            for epoch in [1, 2, 3, 5, 10, 13, 15, 20]:
                key = f"{lr}_e{epoch}_{section}"
                if key in results:
                    r = results[key]
                    title = f"LR {lr} Epoch {epoch} - {section.title()}"
                    print(create_histogram(r['rewards'], title))

    print("\n" + "="*60)
    print("JUDGE SCORE ANALYSIS")
    print("="*60)

    # Judge scores analysis
    for key in sorted(results.keys()):
        if results[key]['judge_scores']:
            r = results[key]
            if 'baseline' in key:
                title = f"Baseline SFT Judge Scores - {r['section'].title()}"
            else:
                title = f"LR {r['lr']} Epoch {r['epoch']} Judge Scores - {r['section'].title()}"

            print(create_histogram(r['judge_scores'], title, bins=20))

            # Add rationale analysis
            print("**Judge Summary**: " + analyze_rationales(r['rationales']).replace('\n', ' ').replace('**', ''))
            print()