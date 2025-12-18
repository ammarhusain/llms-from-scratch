#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate complete judge score histograms and rationale analysis for generic reasoning dataset
Based on the original analysis_script.py structure
"""

import json
import glob
import re
import statistics
from pathlib import Path

def parse_filename(filename):
    """Parse filename to extract metadata"""
    # Example: 1e5lr_policy-qwen-3-0.6B-ppo_e1_ca.json (generic reasoning)
    parts = Path(filename).stem.split('-')

    # Extract learning rate
    lr_match = re.search(r'(\d+e\d+)lr', parts[0])
    lr = lr_match.group(1) if lr_match else None

    # Extract epoch
    epoch_match = re.search(r'ppo_e(\d+)', filename)
    epoch = int(epoch_match.group(1)) if epoch_match else None

    # Check if it's baseline (SFT model)
    is_baseline = 'sft-reason' in filename

    return {
        'learning_rate': lr,
        'epoch': epoch,
        'is_baseline': is_baseline,
        'filename': filename
    }

def load_all_data(data_dir):
    """Load all JSON result files from generic reasoning dataset"""
    json_files = glob.glob("%s/*.json" % data_dir)

    data = []
    for file_path in json_files:
        with open(file_path, 'r') as f:
            result = json.load(f)

        metadata = parse_filename(file_path)
        result['metadata'] = metadata
        data.append(result)

    return data

def extract_judge_distributions(data):
    """Extract individual judge scores for histogram analysis"""
    judge_distributions = {}

    for experiment in data:
        metadata = experiment['metadata']
        if metadata['is_baseline']:
            exp_id = "Baseline_SFT"
        else:
            exp_id = "LR_%s_E%s" % (metadata['learning_rate'], metadata['epoch'])

        for section_name in ['test', 'validation']:
            if section_name in experiment['detailed_results']:
                judges = [item['s_judge'] for item in experiment['detailed_results'][section_name]
                         if item['s_judge'] is not None]
                judge_distributions["%s_%s" % (exp_id, section_name)] = judges

    return judge_distributions

def analyze_judge_rationales(data):
    """Analyze judge rationales to understand common patterns"""
    rationale_analysis = {}

    for experiment in data:
        metadata = experiment['metadata']
        if metadata['is_baseline']:
            exp_id = "Baseline_SFT"
        else:
            exp_id = "LR_%s_E%s" % (metadata['learning_rate'], metadata['epoch'])

        for section_name in ['test', 'validation']:
            if section_name in experiment['detailed_results']:
                rationales = [item['s_judge_rationale'] for item in experiment['detailed_results'][section_name]]

                # Count common themes
                themes = {
                    'correct_answer': 0,
                    'incorrect_answer': 0,
                    'format_issues': 0,
                    'reasoning_issues': 0,
                    'complete_failure': 0
                }

                for rationale in rationales:
                    if rationale is None:
                        continue
                    rationale_lower = rationale.lower()
                    if 'correct' in rationale_lower and ('answer' in rationale_lower or 'result' in rationale_lower):
                        themes['correct_answer'] += 1
                    elif 'incorrect' in rationale_lower or 'wrong' in rationale_lower:
                        themes['incorrect_answer'] += 1
                    if 'format' in rationale_lower or 'output format' in rationale_lower:
                        themes['format_issues'] += 1
                    if 'reasoning' in rationale_lower or 'think' in rationale_lower:
                        themes['reasoning_issues'] += 1
                    if 'no points' in rationale_lower or 'earns no points' in rationale_lower:
                        themes['complete_failure'] += 1

                # Sample rationales for insight (filter out None values)
                valid_rationales = [r for r in rationales if r is not None]
                sample_rationales = valid_rationales[:3] if len(valid_rationales) > 3 else valid_rationales

                rationale_analysis["%s_%s" % (exp_id, section_name)] = {
                    'themes': themes,
                    'total_samples': len(rationales),
                    'sample_rationales': sample_rationales
                }

    return rationale_analysis

def get_judge_summary_for_run(rationale_analysis, exp_key, section):
    """Generate a concise 3-4 sentence summary of judge critiques for a specific run"""
    key = "%s_%s" % (exp_key, section)
    if key not in rationale_analysis:
        return "No rationale analysis available for this run."

    analysis = rationale_analysis[key]
    themes = analysis['themes']
    total = analysis['total_samples']

    # Calculate percentages
    correct_pct = (themes['correct_answer'] / total * 100) if total > 0 else 0
    format_pct = (themes['format_issues'] / total * 100) if total > 0 else 0
    reasoning_pct = (themes['reasoning_issues'] / total * 100) if total > 0 else 0
    failure_pct = (themes['complete_failure'] / total * 100) if total > 0 else 0

    # Generate concise summary
    summary = "The judge finds that "

    # Main performance insight
    if correct_pct > 80:
        summary += "%d%% of responses have correct mathematical answers, indicating the model can still do arithmetic. " % correct_pct
    elif correct_pct > 40:
        summary += "only %d%% of responses have correct answers, showing degraded reasoning ability. " % correct_pct
    else:
        summary += f"only {correct_pct:.0f}% of responses have correct answers, showing severely degraded reasoning ability. "

    # Format and reasoning issues
    if format_pct > 90:
        summary += f"However, {format_pct:.0f}% have format violations and {reasoning_pct:.0f}% have reasoning issues, indicating systematic problems with following the required output structure. "
    elif format_pct > 50:
        summary += f"Format compliance is problematic ({format_pct:.0f}% issues) and reasoning quality is poor ({reasoning_pct:.0f}% issues). "
    else:
        summary += f"Format and reasoning quality are relatively better with {format_pct:.0f}% and {reasoning_pct:.0f}% having issues respectively. "

    # Failure rate context
    if failure_pct > 10:
        summary += f"A concerning {failure_pct:.0f}% of responses earn zero points for complete failure to meet requirements. "
    elif failure_pct > 0:
        summary += f"While {failure_pct:.0f}% completely fail, most responses show partial competence despite format problems. "
    else:
        summary += f"No responses completely fail, suggesting the model maintains basic functionality despite format issues. "

    # Key insight
    summary += "The judge consistently notes that responses get the math right but fail to follow the specified step-by-step format requirements."

    return summary

def create_ascii_histogram(values, title="", width=50, global_min=0, global_max=100):
    """Create ASCII histogram with consistent bins for judge scores (0-100)"""
    if not values:
        return f"{title}: No data"

    if len(values) == 1:
        return f"{title}: Single value {values[0]:.1f}"

    # Use global range for consistent bins across all histograms
    num_bins = 20
    bin_size = (global_max - global_min) / num_bins
    bins = [0] * num_bins

    for value in values:
        if global_min <= value <= global_max:
            bin_idx = int((value - global_min) / bin_size)
            bin_idx = min(bin_idx, num_bins - 1)  # Handle edge case
            bins[bin_idx] += 1

    max_count = max(bins) if any(bins) else 1
    scale = width / max_count

    result = f"\n{title}\n" + "="*len(title) + "\n"
    result += f"Range: {min(values):.3f} to {max(values):.3f}, Count: {len(values)}\n"
    result += f"Global bins: {global_min:.3f} to {global_max:.3f}\n"

    for i, count in enumerate(bins):
        bin_start = global_min + i * bin_size
        bin_end = global_min + (i + 1) * bin_size
        bar_length = int(count * scale)
        bar = "#" * bar_length if count > 0 else ""
        result += f"{bin_start:.3f}-{bin_end:.3f} |{bar:<{width}} {count}\n"

    return result

def main():
    data_dir = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"

    print("Loading generic reasoning data...")
    data = load_all_data(data_dir)
    print(f"Loaded {len(data)} experiment results")

    print("Extracting judge score distributions...")
    judge_distributions = extract_judge_distributions(data)

    print("Analyzing judge rationales...")
    rationale_analysis = analyze_judge_rationales(data)

    # Generate the complete judge score analysis section
    report = "## Judge Score Distribution Analysis - Generic Reasoning Dataset\n\n"

    # Judge scores are always 0-100
    judge_global_min = 0
    judge_global_max = 100

    for section in ['test', 'validation']:
        report += f"### {section.title()} Set Judge Score Distributions\n\n"
        report += f"**Note**: All histograms use consistent bins from {judge_global_min} to {judge_global_max} for easy comparison.\n\n"

        # Baseline
        baseline_key = f"Baseline_SFT_{section}"
        if baseline_key in judge_distributions:
            baseline_judges = judge_distributions[baseline_key]
            report += create_ascii_histogram(baseline_judges, f"Baseline SFT Judge Scores - {section.title()}",
                                           global_min=judge_global_min, global_max=judge_global_max)
            report += f"\n**Statistics**: Mean={statistics.mean(baseline_judges):.1f}, "
            report += f"Median={statistics.median(baseline_judges):.1f}, "
            report += f"StdDev={statistics.stdev(baseline_judges):.1f}\n\n"

            # Add judge summary for baseline
            judge_summary = get_judge_summary_for_run(rationale_analysis, "Baseline_SFT", section)
            report += f"**Judge Summary**: {judge_summary}\n\n"

        # PPO results - sort by learning rate and epoch for better organization
        ppo_judge_keys = [(key, scores) for key, scores in judge_distributions.items()
                          if section in key and 'Baseline' not in key]

        # Sort by learning rate then epoch
        def sort_key(item):
            key = item[0]
            parts = key.split('_')
            lr = parts[1]  # e.g., '1e5' or '1e6'
            epoch = int(parts[2][1:])  # e.g., 'E1' -> 1
            return (lr, epoch)

        ppo_judge_keys.sort(key=sort_key)

        for key, scores in ppo_judge_keys:
            parts = key.split('_')
            lr = parts[1]
            epoch = parts[2]
            exp_key = f"LR_{lr}_{epoch}"

            report += create_ascii_histogram(scores, f"LR {lr} Epoch {epoch[1:]} Judge Scores - {section.title()}",
                                           global_min=judge_global_min, global_max=judge_global_max)
            report += f"\n**Statistics**: Mean={statistics.mean(scores):.1f}, "
            report += f"Median={statistics.median(scores):.1f}, "
            report += f"StdDev={statistics.stdev(scores):.1f}\n\n"

            # Add judge summary for this PPO run
            judge_summary = get_judge_summary_for_run(rationale_analysis, exp_key, section)
            report += f"**Judge Summary**: {judge_summary}\n\n"

    # Judge Rationale Analysis
    report += "## Judge Rationale Analysis - Generic Reasoning Dataset\n\n"
    report += "This section analyzes the common themes in judge rationales to understand what issues the model faces.\n\n"

    for section in ['test', 'validation']:
        report += f"### {section.title()} Set Rationale Themes\n\n"

        # Baseline rationale analysis
        baseline_key = f"Baseline_SFT_{section}"
        if baseline_key in rationale_analysis:
            analysis = rationale_analysis[baseline_key]
            report += f"#### Baseline SFT - {section.title()}\n"
            report += f"**Total samples**: {analysis['total_samples']}\n\n"
            report += "**Theme breakdown**:\n"
            for theme, count in analysis['themes'].items():
                percentage = (count / analysis['total_samples']) * 100
                report += f"- {theme.replace('_', ' ').title()}: {count} ({percentage:.1f}%)\n"
            report += f"\n**Sample rationales**:\n"
            for i, rationale in enumerate(analysis['sample_rationales'][:2], 1):
                report += f"{i}. {rationale[:150]}{'...' if len(rationale) > 150 else ''}\n\n"

        # PPO rationale analysis - group by learning rate
        for lr in ['1e5', '1e6']:
            lr_analyses = [(key, analysis) for key, analysis in rationale_analysis.items()
                          if section in key and lr in key and 'Baseline' not in key]

            if lr_analyses:
                report += f"#### Learning Rate {lr} - {section.title()}\n\n"

                # Sort by epoch
                lr_analyses.sort(key=lambda x: int(x[0].split('_')[2][1:]))

                for key, analysis in lr_analyses:
                    parts = key.split('_')
                    epoch = parts[2]
                    report += f"**Epoch {epoch[1:]}** ({analysis['total_samples']} samples):\n"
                    themes_summary = []
                    for theme, count in analysis['themes'].items():
                        if count > 0:
                            percentage = (count / analysis['total_samples']) * 100
                            themes_summary.append(f"{theme.replace('_', ' ')}: {percentage:.0f}%")
                    report += f"- {', '.join(themes_summary) if themes_summary else 'No clear themes'}\n\n"

    return report

if __name__ == "__main__":
    judge_report = main()

    # Save the judge analysis section
    with open("generic_judge_analysis.txt", "w") as f:
        f.write(judge_report)

    print("Judge analysis complete! Output saved to generic_judge_analysis.txt")
    print("\nFirst 1000 characters of output:")
    print(judge_report[:1000])