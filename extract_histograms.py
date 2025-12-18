#!/usr/bin/env python3
import json
import os
import re

def create_histogram(values, title, bins=20):
    """Create ASCII histogram matching the arithmetic reasoning format."""
    if not values:
        return f"{title}\nNo data available\n"

    min_val = min(values)
    max_val = max(values)

    # Use consistent global bins from 0.013 to 1.000 like arithmetic reasoning
    global_min = 0.013
    global_max = 1.000
    bin_width = (global_max - global_min) / bins
    bin_edges = [global_min + i * bin_width for i in range(bins + 1)]
    bin_counts = [0] * bins

    for val in values:
        if global_min <= val <= global_max:
            bin_idx = min(int((val - global_min) / bin_width), bins - 1)
            bin_counts[bin_idx] += 1

    # Create ASCII histogram
    max_count = max(bin_counts) if any(bin_counts) else 1
    width = 50

    histogram = [f"{title}"]
    histogram.append("=" * len(title))
    histogram.append(f"Range: {min_val:.3f} to {max_val:.3f}, Count: {len(values)}")
    histogram.append(f"Global bins: {global_min:.3f} to {global_max:.3f}")

    for i, count in enumerate(bin_counts):
        start = bin_edges[i]
        end = bin_edges[i + 1]
        bar_length = int((count / max_count) * width) if max_count > 0 else 0
        bar = "█" * bar_length
        histogram.append(f"{start:.3f}-{end:.3f} |{bar:<{width}} {count}")

    # Statistics
    if values:
        mean_val = sum(values) / len(values)
        sorted_vals = sorted(values)
        median_val = sorted_vals[len(sorted_vals) // 2]
        std_val = (sum((x - mean_val) ** 2 for x in values) / len(values)) ** 0.5
        histogram.append(f"\n**Statistics**: Mean={mean_val:.3f}, Median={median_val:.3f}, StdDev={std_val:.3f}")

    return "\n".join(histogram) + "\n\n"

def create_judge_histogram(values, title):
    """Create judge score histogram with 0-100 range."""
    if not values:
        return f"{title}\nNo data available\n"

    min_val = min(values) if values else 0
    max_val = max(values) if values else 100

    # Use 0-100 range with 20 bins
    bins = 20
    bin_width = 100.0 / bins
    bin_edges = [i * bin_width for i in range(bins + 1)]
    bin_counts = [0] * bins

    for val in values:
        if 0 <= val <= 100:
            bin_idx = min(int(val / bin_width), bins - 1)
            bin_counts[bin_idx] += 1

    # Create ASCII histogram
    max_count = max(bin_counts) if any(bin_counts) else 1
    width = 50

    histogram = [f"{title}"]
    histogram.append("=" * len(title))
    histogram.append(f"Range: {min_val:.3f} to {max_val:.3f}, Count: {len(values)}")
    histogram.append(f"Global bins: 0.000 to 100.000")

    for i, count in enumerate(bin_counts):
        start = bin_edges[i]
        end = bin_edges[i + 1]
        bar_length = int((count / max_count) * width) if max_count > 0 else 0
        bar = "█" * bar_length
        histogram.append(f"{start:.3f}-{end:.3f} |{bar:<{width}} {count}")

    # Statistics
    if values:
        mean_val = sum(values) / len(values)
        sorted_vals = sorted(values)
        median_val = sorted_vals[len(sorted_vals) // 2]
        std_val = (sum((x - mean_val) ** 2 for x in values) / len(values)) ** 0.5
        histogram.append(f"\n**Statistics**: Mean={mean_val:.1f}, Median={median_val:.1f}, StdDev={std_val:.1f}")

    return "\n".join(histogram) + "\n\n"

def extract_detailed_data(directory):
    """Extract reward and judge score data from all JSON files."""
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

                rewards = []
                judge_scores = []

                for entry in section_data:
                    if 's_reward' in entry and entry['s_reward'] is not None:
                        rewards.append(entry['s_reward'])
                    if 's_judge' in entry and entry['s_judge'] is not None:
                        judge_scores.append(entry['s_judge'])

                key = f"{lr}_e{epoch}_{section}"
                results[key] = {
                    'model_name': model_name,
                    'lr': lr,
                    'epoch': epoch,
                    'section': section,
                    'rewards': rewards,
                    'judge_scores': judge_scores
                }

    return results

if __name__ == "__main__":
    directory = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"
    results = extract_detailed_data(directory)

    print("## Reward Distribution Analysis - Generic Reasoning Dataset")
    print("\n### Test Set Distributions")
    print("\n**Note**: All histograms use consistent bins from 0.013 to 1.000 for easy comparison.\n")

    # Baseline first
    baseline_keys = [k for k in results.keys() if 'baseline' in k and 'test' in k]
    for key in baseline_keys:
        r = results[key]
        title = f"Baseline SFT - {r['section'].title()}"
        print(create_histogram(r['rewards'], title))

    # Learning rates
    for lr in ['1e5', '1e6']:
        print(f"\n{lr.upper()} Learning Rate - Test")
        print("=" * (len(lr) + 20))

        test_keys = [k for k in results.keys() if f"{lr}_e" in k and "test" in k and "baseline" not in k]
        # Sort by epoch
        test_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

        for key in test_keys:
            r = results[key]
            epoch = r['epoch']
            title = f"LR {lr.upper()} Epoch {epoch} - Test"
            print(create_histogram(r['rewards'], title))

    print("\n### Validation Set Distributions")
    print("\n**Note**: All histograms use consistent bins from 0.013 to 1.000 for easy comparison.\n")

    # Baseline validation
    baseline_val_keys = [k for k in results.keys() if 'baseline' in k and 'validation' in k]
    for key in baseline_val_keys:
        r = results[key]
        title = f"Baseline SFT - {r['section'].title()}"
        print(create_histogram(r['rewards'], title))

    # Learning rates validation
    for lr in ['1e5', '1e6']:
        print(f"\n{lr.upper()} Learning Rate - Validation")
        print("=" * (len(lr) + 25))

        val_keys = [k for k in results.keys() if f"{lr}_e" in k and "validation" in k and "baseline" not in k]
        val_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

        for key in val_keys:
            r = results[key]
            epoch = r['epoch']
            title = f"LR {lr.upper()} Epoch {epoch} - Validation"
            print(create_histogram(r['rewards'], title))

    print("\n## Judge Score Distribution Analysis - Generic Reasoning Dataset")
    print("\n### Test Set Judge Score Distributions")
    print("\n**Note**: All histograms use consistent bins from 0 to 100 for easy comparison.\n")

    # Judge scores - baseline first
    baseline_keys = [k for k in results.keys() if 'baseline' in k and 'test' in k]
    for key in baseline_keys:
        r = results[key]
        title = f"Baseline SFT Judge Scores - {r['section'].title()}"
        print(create_judge_histogram(r['judge_scores'], title))

    # Judge scores by learning rate
    for lr in ['1e5', '1e6']:
        test_keys = [k for k in results.keys() if f"{lr}_e" in k and "test" in k and "baseline" not in k]
        test_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

        for key in test_keys:
            r = results[key]
            epoch = r['epoch']
            title = f"LR {lr.upper()} Epoch {epoch} Judge Scores - Test"
            print(create_judge_histogram(r['judge_scores'], title))

    print("\n### Validation Set Judge Score Distributions")
    print("\n**Note**: All histograms use consistent bins from 0 to 100 for easy comparison.\n")

    # Validation judge scores
    baseline_val_keys = [k for k in results.keys() if 'baseline' in k and 'validation' in k]
    for key in baseline_val_keys:
        r = results[key]
        title = f"Baseline SFT Judge Scores - {r['section'].title()}"
        print(create_judge_histogram(r['judge_scores'], title))

    # Learning rates validation judge scores
    for lr in ['1e5', '1e6']:
        val_keys = [k for k in results.keys() if f"{lr}_e" in k and "validation" in k and "baseline" not in k]
        val_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

        for key in val_keys:
            r = results[key]
            epoch = r['epoch']
            title = f"LR {lr.upper()} Epoch {epoch} Judge Scores - Validation"
            print(create_judge_histogram(r['judge_scores'], title))