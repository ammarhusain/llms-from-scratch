#!/usr/bin/env python3
"""
PPO Training Analysis Script (Pure Python)
Analyzes results from PPO post-training experiments with different learning rates
"""

import json
import glob
import re
import statistics
from pathlib import Path
from collections import defaultdict

def parse_filename(filename):
    """Parse filename to extract metadata"""
    # Example: 1e5lr_policy-qwen-3-0.6B-ppo_e1-darith_ca.json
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
    """Load all JSON result files"""
    json_files = glob.glob(f"{data_dir}/*-darith_ca.json")

    data = []
    for file_path in json_files:
        with open(file_path, 'r') as f:
            result = json.load(f)

        metadata = parse_filename(file_path)
        result['metadata'] = metadata
        data.append(result)

    return data

def extract_metrics(data):
    """Extract key metrics from all experiments"""
    metrics = []

    for experiment in data:
        metadata = experiment['metadata']

        for section_name in ['test', 'validation']:
            if section_name in experiment['section_summaries']:
                section = experiment['section_summaries'][section_name]

                metrics.append({
                    'learning_rate': metadata['learning_rate'],
                    'epoch': metadata['epoch'],
                    'is_baseline': metadata['is_baseline'],
                    'section': section_name,
                    'accuracy': section['accuracy'],
                    'has_reasoning': section['has_reasoning'] / section['total_entries'],
                    'proper_format': section['proper_format'] / section['total_entries'],
                    'average_reward': section['average_reward'],
                    'min_reward': section['min_reward'],
                    'max_reward': section['max_reward'],
                    'total_entries': section['total_entries'],
                    'correct_answers': section['correct_answers']
                })

    return metrics

def extract_reward_distributions(data):
    """Extract individual reward values for histogram analysis"""
    distributions = {}

    for experiment in data:
        metadata = experiment['metadata']
        if metadata['is_baseline']:
            exp_id = "Baseline_SFT"
        else:
            exp_id = f"LR_{metadata['learning_rate']}_E{metadata['epoch']}"

        for section_name in ['test', 'validation']:
            if section_name in experiment['detailed_results']:
                rewards = [item['s_reward'] for item in experiment['detailed_results'][section_name]]
                distributions[f"{exp_id}_{section_name}"] = rewards

    return distributions

def extract_judge_distributions(data):
    """Extract individual judge scores for histogram analysis"""
    judge_distributions = {}

    for experiment in data:
        metadata = experiment['metadata']
        if metadata['is_baseline']:
            exp_id = "Baseline_SFT"
        else:
            exp_id = f"LR_{metadata['learning_rate']}_E{metadata['epoch']}"

        for section_name in ['test', 'validation']:
            if section_name in experiment['detailed_results']:
                judges = [item['s_judge'] for item in experiment['detailed_results'][section_name]
                         if item['s_judge'] is not None]
                judge_distributions[f"{exp_id}_{section_name}"] = judges

    return judge_distributions

def analyze_judge_rationales(data):
    """Analyze judge rationales to understand common patterns"""
    rationale_analysis = {}

    for experiment in data:
        metadata = experiment['metadata']
        if metadata['is_baseline']:
            exp_id = "Baseline_SFT"
        else:
            exp_id = f"LR_{metadata['learning_rate']}_E{metadata['epoch']}"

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

                rationale_analysis[f"{exp_id}_{section_name}"] = {
                    'themes': themes,
                    'total_samples': len(rationales),
                    'sample_rationales': sample_rationales
                }

    return rationale_analysis

def get_judge_summary_for_run(rationale_analysis, exp_key, section):
    """Generate a concise 3-4 sentence summary of judge critiques for a specific run"""
    key = f"{exp_key}_{section}"
    if key not in rationale_analysis:
        return "No rationale analysis available for this run."

    analysis = rationale_analysis[key]
    themes = analysis['themes']
    total = analysis['total_samples']
    sample_rationales = analysis['sample_rationales']

    # Calculate percentages
    correct_pct = (themes['correct_answer'] / total * 100) if total > 0 else 0
    format_pct = (themes['format_issues'] / total * 100) if total > 0 else 0
    reasoning_pct = (themes['reasoning_issues'] / total * 100) if total > 0 else 0
    failure_pct = (themes['complete_failure'] / total * 100) if total > 0 else 0

    # Generate concise summary
    summary = f"**Judge Summary**: "

    # Main performance insight
    if correct_pct > 80:
        summary += f"The judge finds that {correct_pct:.0f}% of responses have correct mathematical answers, indicating the model can still do arithmetic. "
    elif correct_pct > 40:
        summary += f"Mathematical accuracy is mixed with only {correct_pct:.0f}% correct answers, showing degraded computational ability. "
    else:
        summary += f"Mathematical competence has severely declined with only {correct_pct:.0f}% correct answers. "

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

    # Key insight from sample rationales
    if sample_rationales:
        first_rationale = sample_rationales[0].lower()
        if 'format' in first_rationale and 'correct' in first_rationale:
            summary += "The judge consistently notes that responses get the math right but fail to follow the specified step-by-step format requirements."
        elif 'incorrect' in first_rationale or 'wrong' in first_rationale:
            summary += "The judge identifies both computational errors and format violations as primary issues."
        elif 'format' in first_rationale:
            summary += "Format compliance appears to be the primary concern, with models struggling to follow structured output requirements."
        else:
            summary += "The judge's critiques focus on multiple aspects of response quality including accuracy and presentation."

    return summary

def create_ascii_histogram(values, title="", width=50, global_min=0.0, global_max=1.0):
    """Create ASCII histogram with consistent bins"""
    if not values:
        return f"{title}: No data"

    if len(values) == 1:
        return f"{title}: Single value {values[0]:.3f}"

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
        bar = "█" * bar_length if count > 0 else ""
        result += f"{bin_start:.3f}-{bin_end:.3f} |{bar:<{width}} {count}\n"

    return result

def analyze_trends(metrics):
    """Analyze trends in metrics over epochs"""
    # Group data by learning rate and section
    grouped = defaultdict(list)
    baseline_data = {}

    for metric in metrics:
        if metric['is_baseline']:
            baseline_data[metric['section']] = metric
        else:
            key = (metric['learning_rate'], metric['section'])
            grouped[key].append(metric)

    # Sort by epoch
    for key in grouped:
        grouped[key].sort(key=lambda x: x['epoch'])

    return grouped, baseline_data

def generate_summary_stats(metrics):
    """Generate comprehensive summary statistics"""
    baseline_stats = {}
    ppo_stats = defaultdict(list)

    # Separate baseline and PPO data
    for metric in metrics:
        if metric['is_baseline']:
            baseline_stats[metric['section']] = metric
        else:
            key = (metric['learning_rate'], metric['section'])
            ppo_stats[key].append(metric)

    return baseline_stats, dict(ppo_stats)

def format_metric_table(metrics_list, title):
    """Format metrics as a table string"""
    if not metrics_list:
        return f"\n{title}: No data available\n"

    result = f"\n{title}\n" + "="*len(title) + "\n"
    result += f"{'Epoch':<6} {'Accuracy':<9} {'Reasoning':<10} {'Format':<8} {'Avg Reward':<11} {'Min Reward':<11} {'Max Reward':<11}\n"
    result += "-" * 80 + "\n"

    for m in metrics_list:
        result += f"{m['epoch']:<6} {m['accuracy']:<9.3f} {m['has_reasoning']:<10.3f} {m['proper_format']:<8.3f} {m['average_reward']:<11.3f} {m['min_reward']:<11.3f} {m['max_reward']:<11.3f}\n"

    return result

def main():
    data_dir = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base"

    print("Loading data...")
    data = load_all_data(data_dir)
    print(f"Loaded {len(data)} experiment results")

    print("Extracting metrics...")
    metrics = extract_metrics(data)

    print("Extracting reward distributions...")
    distributions = extract_reward_distributions(data)

    print("Extracting judge score distributions...")
    judge_distributions = extract_judge_distributions(data)

    print("Analyzing judge rationales...")
    rationale_analysis = analyze_judge_rationales(data)

    print("Analyzing trends...")
    grouped_metrics, baseline_data = analyze_trends(metrics)
    baseline_stats, ppo_stats = generate_summary_stats(metrics)

    # Create analysis report
    report = "# PPO Training Analysis Report\n\n"

    # Executive Summary
    report += "## Executive Summary\n\n"
    report += f"This report analyzes {len(data)} PPO training experiments with two learning rates (1e-5 and 1e-6) "
    report += "compared against an SFT baseline. The analysis covers accuracy, reasoning quality, format compliance, "
    report += "and reward distributions across training epochs.\n\n"

    # Baseline Performance
    report += "## Baseline Performance (SFT Model)\n\n"
    for section, stats in baseline_stats.items():
        report += f"### {section.title()} Set\n"
        report += f"- **Accuracy**: {stats['accuracy']:.3f} ({stats['correct_answers']}/{stats['total_entries']})\n"
        report += f"- **Reasoning Rate**: {stats['has_reasoning']:.3f}\n"
        report += f"- **Format Compliance**: {stats['proper_format']:.3f}\n"
        report += f"- **Average Reward**: {stats['average_reward']:.3f}\n\n"

    # Learning Rate Comparison
    report += "## Learning Rate Comparison\n\n"

    for section in ['test', 'validation']:
        report += f"### {section.title()} Set Results\n\n"

        # 1e-5 learning rate
        lr_1e5_key = ('1e5', section)
        if lr_1e5_key in ppo_stats:
            # Sort by epoch number
            sorted_data = sorted(ppo_stats[lr_1e5_key], key=lambda x: x['epoch'])
            report += "#### Learning Rate 1e-5\n"
            report += format_metric_table(sorted_data, "")
            report += "\n"

        # 1e-6 learning rate
        lr_1e6_key = ('1e6', section)
        if lr_1e6_key in ppo_stats:
            # Sort by epoch number
            sorted_data = sorted(ppo_stats[lr_1e6_key], key=lambda x: x['epoch'])
            report += "#### Learning Rate 1e-6\n"
            report += format_metric_table(sorted_data, "")
            report += "\n"

    # Reward Distribution Analysis
    report += "## Reward Distribution Analysis\n\n"

    # Calculate global min/max for consistent binning
    all_rewards = []
    for rewards in distributions.values():
        all_rewards.extend(rewards)

    global_min = min(all_rewards) if all_rewards else 0.0
    global_max = max(all_rewards) if all_rewards else 1.0

    # Round to nice boundaries
    global_min = max(0.0, global_min - 0.01)  # Add small buffer
    global_max = min(1.0, global_max + 0.01)  # Add small buffer

    for section in ['test', 'validation']:
        report += f"### {section.title()} Set Distributions\n\n"
        report += f"**Note**: All histograms use consistent bins from {global_min:.3f} to {global_max:.3f} for easy comparison.\n\n"

        # Baseline
        baseline_key = f"Baseline_SFT_{section}"
        if baseline_key in distributions:
            baseline_rewards = distributions[baseline_key]
            report += create_ascii_histogram(baseline_rewards, f"Baseline SFT - {section.title()}",
                                           global_min=global_min, global_max=global_max)
            report += f"\n**Statistics**: Mean={statistics.mean(baseline_rewards):.3f}, "
            report += f"Median={statistics.median(baseline_rewards):.3f}, "
            report += f"StdDev={statistics.stdev(baseline_rewards):.3f}\n\n"

        # PPO results - sort by learning rate and epoch for better organization
        ppo_keys = [(key, rewards) for key, rewards in distributions.items()
                    if section in key and 'Baseline' not in key]

        # Sort by learning rate then epoch
        def sort_key(item):
            key = item[0]
            parts = key.split('_')
            lr = parts[1]  # e.g., '1e5' or '1e6'
            epoch = int(parts[2][1:])  # e.g., 'E1' -> 1
            return (lr, epoch)

        ppo_keys.sort(key=sort_key)

        for key, rewards in ppo_keys:
            parts = key.split('_')
            lr = parts[1]
            epoch = parts[2]
            report += create_ascii_histogram(rewards, f"LR {lr} Epoch {epoch[1:]} - {section.title()}",
                                           global_min=global_min, global_max=global_max)
            report += f"\n**Statistics**: Mean={statistics.mean(rewards):.3f}, "
            report += f"Median={statistics.median(rewards):.3f}, "
            report += f"StdDev={statistics.stdev(rewards):.3f}\n\n"

    # Judge Score Distribution Analysis
    report += "## Judge Score Distribution Analysis\n\n"

    # Calculate global min/max for consistent binning (judge scores are 0-100)
    all_judge_scores = []
    for scores in judge_distributions.values():
        all_judge_scores.extend(scores)

    judge_global_min = 0  # Judge scores are always 0-100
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
            report += judge_summary + "\n"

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
            report += judge_summary + "\n"

    # Judge Rationale Analysis
    report += "## Judge Rationale Analysis\n\n"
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
                report += f"{i}. {rationale[:200]}{'...' if len(rationale) > 200 else ''}\n\n"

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

    # Key Findings
    report += "## Key Findings\n\n"

    # Find best performing configurations
    best_configs = {}
    for section in ['test', 'validation']:
        section_metrics = [m for m in metrics if m['section'] == section and not m['is_baseline']]

        if section_metrics:
            best_acc = max(section_metrics, key=lambda x: x['accuracy'])
            best_reward = max(section_metrics, key=lambda x: x['average_reward'])

            best_configs[f'{section}_accuracy'] = best_acc
            best_configs[f'{section}_reward'] = best_reward

    for key, config in best_configs.items():
        section, metric = key.split('_')
        report += f"- **Best {metric} on {section}**: LR {config['learning_rate']}, Epoch {config['epoch']} "
        report += f"(Accuracy: {config['accuracy']:.3f}, Reward: {config['average_reward']:.3f})\n"

    report += "\n"

    # Recommendations
    report += "## Recommendations\n\n"
    report += "1. **Learning Rate Analysis**: Compare performance trajectories between 1e-5 and 1e-6\n"
    report += "2. **Epoch Selection**: Identify optimal stopping points to prevent overfitting\n"
    report += "3. **Format vs Accuracy Trade-offs**: Analyze correlation between format compliance and accuracy\n"
    report += "4. **Reward Distribution Insights**: Use reward patterns to understand model behavior\n\n"

    # Technical Details
    report += "## Technical Details\n\n"
    report += f"- **Total Experiments**: {len(data)}\n"
    report += f"- **Learning Rates Tested**: 1e-5, 1e-6\n"
    report += f"- **Baseline Model**: SFT model (sft-reason_e1-ppo_e20)\n"
    report += f"- **Evaluation Sets**: Test (100 samples), Validation (50 samples)\n"
    report += f"- **Metrics Tracked**: Accuracy, Reasoning Rate, Format Compliance, Reward Values\n\n"

    # Save report
    report_path = f"{data_dir}/PPO_Analysis_Report.md"
    with open(report_path, 'w') as f:
        f.write(report)

    # Save raw data
    with open(f"{data_dir}/analysis_data.json", 'w') as f:
        # Convert tuple keys to strings for JSON serialization
        ppo_stats_serializable = {f"{lr}_{section}": data for (lr, section), data in ppo_stats.items()}

        json.dump({
            'metrics': metrics,
            'baseline_stats': baseline_stats,
            'ppo_stats': ppo_stats_serializable,
            'distributions_stats': {
                key: {
                    'mean': statistics.mean(values),
                    'median': statistics.median(values),
                    'stdev': statistics.stdev(values) if len(values) > 1 else 0,
                    'min': min(values),
                    'max': max(values),
                    'count': len(values)
                } for key, values in distributions.items()
            }
        }, f, indent=2)

    print(f"\nAnalysis complete! Report saved to: {report_path}")

    return metrics, distributions, judge_distributions, rationale_analysis

if __name__ == "__main__":
    metrics, distributions, judge_distributions, rationale_analysis = main()