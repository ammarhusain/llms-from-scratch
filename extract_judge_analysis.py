#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import os
import re
from collections import defaultdict

def create_judge_histogram(values, title):
    """Create judge score histogram with 0-100 range matching arithmetic dataset format."""
    if not values:
        return "%s\nNo data available\n" % title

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

    histogram = [title]
    histogram.append("=" * len(title))
    histogram.append("Range: %.3f to %.3f, Count: %d" % (min_val, max_val, len(values)))
    histogram.append("Global bins: 0.000 to 100.000")

    for i, count in enumerate(bin_counts):
        start = bin_edges[i]
        end = bin_edges[i + 1]
        bar_length = int((count / max_count) * width) if max_count > 0 else 0
        bar = "#" * bar_length
        histogram.append("%.3f-%.3f |%s %d" % (start, end, bar.ljust(width), count))

    # Statistics
    if values:
        mean_val = sum(values) / len(values)
        sorted_vals = sorted(values)
        median_val = sorted_vals[len(sorted_vals) // 2]
        std_val = (sum((x - mean_val) ** 2 for x in values) / len(values)) ** 0.5
        histogram.append("\n**Statistics**: Mean=%.1f, Median=%.1f, StdDev=%.1f" % (mean_val, median_val, std_val))

    return "\n".join(histogram) + "\n\n"

def analyze_judge_rationales(rationales):
    """Analyze judge rationales and extract common themes."""
    if not rationales:
        return "No rationales available"

    themes = defaultdict(int)
    sample_rationales = []

    for rationale in rationales:
        if not rationale:
            continue

        rationale_lower = rationale.lower()
        sample_rationales.append(rationale)

        # Theme analysis based on arithmetic dataset patterns
        if any(word in rationale_lower for word in ['correct answer', 'right answer', 'accurate', 'mathematical']):
            themes['Correct Answer'] += 1
        if any(word in rationale_lower for word in ['incorrect answer', 'wrong answer', 'error', 'mistake']):
            themes['Incorrect Answer'] += 1
        if any(word in rationale_lower for word in ['format', 'structure', 'numbered', 'think', 'final:']):
            themes['Format Issues'] += 1
        if any(word in rationale_lower for word in ['reasoning', 'step', 'logic', 'explanation']):
            themes['Reasoning Issues'] += 1
        if any(word in rationale_lower for word in ['complete failure', 'total failure', 'fails completely']):
            themes['Complete Failure'] += 1

    # Build theme breakdown
    total = len(rationales)
    breakdown = []
    for theme, count in sorted(themes.items()):
        percentage = (count / total) * 100
        breakdown.append("- %s: %d (%.1f%%)" % (theme, count, percentage))

    # Get sample rationales (first 2)
    samples = []
    for i, rationale in enumerate(sample_rationales[:2], 1):
        # Truncate long rationales
        truncated = rationale[:150] + "..." if len(rationale) > 150 else rationale
        samples.append("%d. %s" % (i, truncated))

    result = []
    result.append("**Theme breakdown**:")
    result.extend(breakdown)
    result.append("\n**Sample rationales**:")
    result.extend(samples)

    return "\n".join(result)

def extract_detailed_data(directory):
    """Extract judge scores and rationales from all JSON files."""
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

                judge_scores = []
                rationales = []

                for entry in section_data:
                    if 's_judge' in entry and entry['s_judge'] is not None:
                        judge_scores.append(entry['s_judge'])
                    if 's_judge_rationale' in entry and entry['s_judge_rationale'] is not None:
                        rationales.append(entry['s_judge_rationale'])

                key = "%s_e%s_%s" % (lr, epoch, section)
                results[key] = {
                    'model_name': model_name,
                    'lr': lr,
                    'epoch': epoch,
                    'section': section,
                    'judge_scores': judge_scores,
                    'rationales': rationales
                }

    return results

if __name__ == "__main__":
    directory = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"
    results = extract_detailed_data(directory)

    print("## Judge Score Distribution Analysis - Generic Reasoning Dataset")
    print("\n### Test Set Judge Score Distributions")
    print("\n**Note**: All histograms use consistent bins from 0 to 100 for easy comparison.\n")

    # Baseline first
    baseline_keys = [k for k in results.keys() if 'baseline' in k and 'test' in k]
    for key in baseline_keys:
        r = results[key]
        title = "Baseline SFT Judge Scores - %s" % r['section'].title()
        print(create_judge_histogram(r['judge_scores'], title))

        # Add rationale analysis
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        print("**Judge Summary**: %s\n" % rationale_analysis)

    # Learning rates
    for lr in ['1e5', '1e6']:
        test_keys = [k for k in results.keys() if "%s_e" % lr in k and "test" in k and "baseline" not in k]
        # Sort by epoch
        test_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

        for key in test_keys:
            r = results[key]
            epoch = r['epoch']
            title = "LR %s Epoch %s Judge Scores - Test" % (lr.upper(), epoch)
            print(create_judge_histogram(r['judge_scores'], title))

            # Add rationale analysis
            rationale_analysis = analyze_judge_rationales(r['rationales'])
            print("**Judge Summary**: %s\n" % rationale_analysis)

    print("### Validation Set Judge Score Distributions")
    print("\n**Note**: All histograms use consistent bins from 0 to 100 for easy comparison.\n")

    # Baseline validation
    baseline_val_keys = [k for k in results.keys() if 'baseline' in k and 'validation' in k]
    for key in baseline_val_keys:
        r = results[key]
        title = "Baseline SFT Judge Scores - %s" % r['section'].title()
        print(create_judge_histogram(r['judge_scores'], title))

        # Add rationale analysis
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        print("**Judge Summary**: %s\n" % rationale_analysis)

    # Learning rates validation
    for lr in ['1e5', '1e6']:
        val_keys = [k for k in results.keys() if "%s_e" % lr in k and "validation" in k and "baseline" not in k]
        val_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

        for key in val_keys:
            r = results[key]
            epoch = r['epoch']
            title = "LR %s Epoch %s Judge Scores - Validation" % (lr.upper(), epoch)
            print(create_judge_histogram(r['judge_scores'], title))

            # Add rationale analysis
            rationale_analysis = analyze_judge_rationales(r['rationales'])
            print("**Judge Summary**: %s\n" % rationale_analysis)

    print("\n## Judge Rationale Analysis - Generic Reasoning Dataset")
    print("\nThis section analyzes the common themes in judge rationales to understand what issues the model faces.")

    print("\n### Test Set Rationale Themes")

    # Detailed breakdown for each experiment
    baseline_test_keys = [k for k in results.keys() if 'baseline' in k and 'test' in k]
    for key in baseline_test_keys:
        r = results[key]
        print("\n#### Baseline SFT - Test")
        print("**Total samples**: %d\n" % len(r['rationales']))
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        print(rationale_analysis)

    # Learning rate sections
    print("\n#### Learning Rate 1e5 - Test")
    lr1e5_test_keys = [k for k in results.keys() if "1e5_e" in k and "test" in k and "baseline" not in k]
    lr1e5_test_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

    for key in lr1e5_test_keys:
        r = results[key]
        epoch = r['epoch']
        print("\n**Epoch %s** (%d samples):" % (epoch, len(r['rationales'])))
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        # Extract just the theme percentages for compact display
        themes_only = []
        for line in rationale_analysis.split('\n'):
            if line.startswith('- ') and '(' in line:
                theme_name = line.split(':')[0].replace('- ', '').lower()
                percentage = line.split('(')[1].split('%')[0]
                themes_only.append("%s: %s%%" % (theme_name, percentage))
        print("- %s" % ", ".join(themes_only))

    print("\n#### Learning Rate 1e6 - Test")
    lr1e6_test_keys = [k for k in results.keys() if "1e6_e" in k and "test" in k and "baseline" not in k]
    lr1e6_test_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

    for key in lr1e6_test_keys:
        r = results[key]
        epoch = r['epoch']
        print("\n**Epoch %s** (%d samples):" % (epoch, len(r['rationales'])))
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        # Extract just the theme percentages for compact display
        themes_only = []
        for line in rationale_analysis.split('\n'):
            if line.startswith('- ') and '(' in line:
                theme_name = line.split(':')[0].replace('- ', '').lower()
                percentage = line.split('(')[1].split('%')[0]
                themes_only.append("%s: %s%%" % (theme_name, percentage))
        print("- %s" % ", ".join(themes_only))

    print("\n### Validation Set Rationale Themes")

    # Similar breakdown for validation
    baseline_val_keys = [k for k in results.keys() if 'baseline' in k and 'validation' in k]
    for key in baseline_val_keys:
        r = results[key]
        print("\n#### Baseline SFT - Validation")
        print("**Total samples**: %d\n" % len(r['rationales']))
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        print(rationale_analysis)

    # Learning rates validation
    print("\n#### Learning Rate 1e5 - Validation")
    lr1e5_val_keys = [k for k in results.keys() if "1e5_e" in k and "validation" in k and "baseline" not in k]
    lr1e5_val_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

    for key in lr1e5_val_keys:
        r = results[key]
        epoch = r['epoch']
        print("\n**Epoch %s** (%d samples):" % (epoch, len(r['rationales'])))
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        themes_only = []
        for line in rationale_analysis.split('\n'):
            if line.startswith('- ') and '(' in line:
                theme_name = line.split(':')[0].replace('- ', '').lower()
                percentage = line.split('(')[1].split('%')[0]
                themes_only.append("%s: %s%%" % (theme_name, percentage))
        print("- %s" % ", ".join(themes_only))

    print("\n#### Learning Rate 1e6 - Validation")
    lr1e6_val_keys = [k for k in results.keys() if "1e6_e" in k and "validation" in k and "baseline" not in k]
    lr1e6_val_keys.sort(key=lambda x: int(x.split('_e')[1].split('_')[0]))

    for key in lr1e6_val_keys:
        r = results[key]
        epoch = r['epoch']
        print("\n**Epoch %s** (%d samples):" % (epoch, len(r['rationales'])))
        rationale_analysis = analyze_judge_rationales(r['rationales'])
        themes_only = []
        for line in rationale_analysis.split('\n'):
            if line.startswith('- ') and '(' in line:
                theme_name = line.split(':')[0].replace('- ', '').lower()
                percentage = line.split('(')[1].split('%')[0]
                themes_only.append("%s: %s%%" % (theme_name, percentage))
        print("- %s" % ", ".join(themes_only))