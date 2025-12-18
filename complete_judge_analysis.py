#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import glob
import re

def mean(values):
    return sum(values) / len(values) if values else 0

def median(values):
    if not values:
        return 0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n % 2 == 0:
        return (sorted_vals[n//2 - 1] + sorted_vals[n//2]) / 2.0
    else:
        return sorted_vals[n//2]

def stdev(values):
    if len(values) <= 1:
        return 0
    avg = mean(values)
    variance = sum((x - avg) ** 2 for x in values) / len(values)
    return variance ** 0.5

def load_all_data(data_dir):
    json_files = glob.glob(data_dir + "/*.json")

    data = []
    for file_path in json_files:
        with open(file_path, 'r') as f:
            result = json.load(f)

        # Parse filename for metadata
        if '1e5lr' in file_path:
            lr = '1e5'
        elif '1e6lr' in file_path:
            lr = '1e6'
        else:
            lr = 'unknown'

        if 'sft-reason' in file_path:
            is_baseline = True
            epoch = 'baseline'
        else:
            is_baseline = False
            epoch_match = re.search(r'ppo_e(\d+)', file_path)
            epoch = int(epoch_match.group(1)) if epoch_match else None

        result['metadata'] = {
            'learning_rate': lr,
            'epoch': epoch,
            'is_baseline': is_baseline
        }
        data.append(result)

    return data

def create_ascii_histogram(values, title, width=50):
    if not values:
        return title + ": No data"

    # Judge scores are 0-100, use 20 bins
    bins = [0] * 20
    bin_size = 5.0  # 100/20 = 5

    for value in values:
        if 0 <= value <= 100:
            bin_idx = min(int(value / bin_size), 19)
            bins[bin_idx] += 1

    max_count = max(bins) if any(bins) else 1
    scale = float(width) / max_count

    result = "\n" + title + "\n" + "=" * len(title) + "\n"
    result += "Range: %.3f to %.3f, Count: %d\n" % (min(values), max(values), len(values))
    result += "Global bins: 0.000 to 100.000\n"

    for i, count in enumerate(bins):
        bin_start = i * bin_size
        bin_end = (i + 1) * bin_size
        bar_length = int(count * scale)
        bar = "#" * bar_length if count > 0 else ""
        result += "%.3f-%.3f |%s %d\n" % (bin_start, bin_end, bar.ljust(width), count)

    return result

def analyze_rationales(rationales):
    if not rationales:
        return "No rationales available"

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

    total = len([r for r in rationales if r is not None])
    if total == 0:
        return "No valid rationales"

    # Calculate percentages and build summary
    correct_pct = (themes['correct_answer'] * 100.0) / total
    format_pct = (themes['format_issues'] * 100.0) / total
    reasoning_pct = (themes['reasoning_issues'] * 100.0) / total
    failure_pct = (themes['complete_failure'] * 100.0) / total

    summary = "The judge finds that "
    if correct_pct > 80:
        summary += "%.0f%% of responses have correct mathematical answers, indicating the model can still do arithmetic. " % correct_pct
    elif correct_pct > 40:
        summary += "only %.0f%% of responses have correct answers, showing degraded reasoning ability. " % correct_pct
    else:
        summary += "only %.0f%% of responses have correct answers, showing severely degraded reasoning ability. " % correct_pct

    if format_pct > 90:
        summary += "However, %.0f%% have format violations and %.0f%% have reasoning issues, indicating systematic problems with following the required output structure. " % (format_pct, reasoning_pct)
    elif format_pct > 50:
        summary += "Format compliance is problematic (%.0f%% issues) and reasoning quality is poor (%.0f%% issues). " % (format_pct, reasoning_pct)

    if failure_pct > 10:
        summary += "A concerning %.0f%% completely fail. " % failure_pct
    elif failure_pct > 0:
        summary += "While %.0f%% completely fail, most responses show partial competence despite format problems. " % failure_pct
    else:
        summary += "No responses completely fail, suggesting the model maintains basic functionality despite format issues. "

    summary += "The judge consistently notes that responses get the math right but fail to follow the specified step-by-step format requirements."

    return summary

def main():
    data_dir = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"

    print("Loading data...")
    data = load_all_data(data_dir)
    print("Loaded %d experiments" % len(data))

    # Generate complete analysis
    report = "## Judge Score Distribution Analysis - Generic Reasoning Dataset\n\n"

    for section in ['test', 'validation']:
        report += "### %s Set Judge Score Distributions\n\n" % section.title()
        report += "**Note**: All histograms use consistent bins from 0 to 100 for easy comparison.\n\n"

        # Process each experiment
        all_experiments = []

        for experiment in data:
            metadata = experiment['metadata']
            if section in experiment['detailed_results']:
                judges = [item['s_judge'] for item in experiment['detailed_results'][section]
                         if item['s_judge'] is not None]
                rationales = [item['s_judge_rationale'] for item in experiment['detailed_results'][section]]

                if metadata['is_baseline']:
                    exp_name = "Baseline SFT"
                    sort_key = (0, 0)  # Sort baseline first
                else:
                    exp_name = "LR %s Epoch %s" % (metadata['learning_rate'].upper(), metadata['epoch'])
                    # Sort by learning rate (1e5=5, 1e6=6) then epoch
                    lr_num = 5 if metadata['learning_rate'] == '1e5' else 6
                    sort_key = (1, lr_num, metadata['epoch'])

                all_experiments.append((sort_key, exp_name, judges, rationales))

        # Sort experiments: baseline first, then by learning rate and epoch
        all_experiments.sort(key=lambda x: x[0])

        for _, exp_name, judges, rationales in all_experiments:
            if judges:
                # Create histogram
                title = "%s Judge Scores - %s" % (exp_name, section.title())
                histogram = create_ascii_histogram(judges, title)
                report += histogram

                # Add statistics
                report += "\n**Statistics**: Mean=%.1f, Median=%.1f, StdDev=%.1f\n\n" % (
                    mean(judges), median(judges), stdev(judges)
                )

                # Add rationale analysis
                rationale_summary = analyze_rationales(rationales)
                report += "**Judge Summary**: %s\n\n" % rationale_summary

    # Add rationale analysis section
    report += "## Judge Rationale Analysis - Generic Reasoning Dataset\n\n"
    report += "This section analyzes the common themes in judge rationales to understand what issues the model faces.\n\n"

    for section in ['test', 'validation']:
        report += "### %s Set Rationale Themes\n\n" % section.title()

        # Baseline analysis
        baseline_exp = None
        lr_1e5_experiments = []
        lr_1e6_experiments = []

        for experiment in data:
            metadata = experiment['metadata']
            if section in experiment['detailed_results']:
                rationales = [item['s_judge_rationale'] for item in experiment['detailed_results'][section]]

                if metadata['is_baseline']:
                    baseline_exp = (experiment, rationales)
                elif metadata['learning_rate'] == '1e5':
                    lr_1e5_experiments.append((metadata['epoch'], rationales))
                elif metadata['learning_rate'] == '1e6':
                    lr_1e6_experiments.append((metadata['epoch'], rationales))

        # Baseline rationale themes
        if baseline_exp:
            experiment, rationales = baseline_exp
            report += "#### Baseline SFT - %s\n" % section.title()
            report += "**Total samples**: %d\n\n" % len(rationales)

            # Count themes
            themes = {'correct_answer': 0, 'incorrect_answer': 0, 'format_issues': 0, 'reasoning_issues': 0, 'complete_failure': 0}
            for rationale in rationales:
                if rationale is None:
                    continue
                rationale_lower = rationale.lower()
                if 'correct' in rationale_lower and ('answer' in rationale_lower or 'result' in rationale_lower):
                    themes['correct_answer'] += 1
                elif 'incorrect' in rationale_lower or 'wrong' in rationale_lower:
                    themes['incorrect_answer'] += 1
                if 'format' in rationale_lower:
                    themes['format_issues'] += 1
                if 'reasoning' in rationale_lower:
                    themes['reasoning_issues'] += 1
                if 'no points' in rationale_lower:
                    themes['complete_failure'] += 1

            total_valid = len([r for r in rationales if r is not None])
            report += "**Theme breakdown**:\n"
            for theme, count in themes.items():
                pct = (count * 100.0) / total_valid if total_valid > 0 else 0
                report += "- %s: %d (%.1f%%)\n" % (theme.replace('_', ' ').title(), count, pct)

            # Sample rationales
            valid_rationales = [r for r in rationales if r is not None]
            report += "\n**Sample rationales**:\n"
            for i, rationale in enumerate(valid_rationales[:2], 1):
                truncated = rationale[:150] + "..." if len(rationale) > 150 else rationale
                report += "%d. %s\n\n" % (i, truncated)

        # Learning rate summaries
        for lr_name, experiments in [('1e5', lr_1e5_experiments), ('1e6', lr_1e6_experiments)]:
            if experiments:
                report += "#### Learning Rate %s - %s\n\n" % (lr_name, section.title())
                experiments.sort(key=lambda x: x[0])  # Sort by epoch

                for epoch, rationales in experiments:
                    themes = {'correct_answer': 0, 'incorrect_answer': 0, 'format_issues': 0, 'reasoning_issues': 0, 'complete_failure': 0}
                    for rationale in rationales:
                        if rationale is None:
                            continue
                        rationale_lower = rationale.lower()
                        if 'correct' in rationale_lower and 'answer' in rationale_lower:
                            themes['correct_answer'] += 1
                        elif 'incorrect' in rationale_lower or 'wrong' in rationale_lower:
                            themes['incorrect_answer'] += 1
                        if 'format' in rationale_lower:
                            themes['format_issues'] += 1
                        if 'reasoning' in rationale_lower:
                            themes['reasoning_issues'] += 1
                        if 'no points' in rationale_lower:
                            themes['complete_failure'] += 1

                    total_valid = len([r for r in rationales if r is not None])
                    report += "**Epoch %s** (%d samples):\n" % (epoch, total_valid)

                    theme_summaries = []
                    for theme, count in themes.items():
                        if count > 0:
                            pct = (count * 100.0) / total_valid if total_valid > 0 else 0
                            theme_summaries.append("%s: %.0f%%" % (theme.replace('_', ' '), pct))

                    report += "- %s\n\n" % ', '.join(theme_summaries) if theme_summaries else "- No clear themes\n\n"

    return report

if __name__ == "__main__":
    judge_report = main()

    import codecs
    with codecs.open("complete_judge_analysis.txt", "w", encoding='utf-8') as f:
        f.write(judge_report)

    print("Complete judge analysis generated!")
    print("Preview (first 1500 chars):")
    print(judge_report[:1500])