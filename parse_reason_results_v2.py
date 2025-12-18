#!/usr/bin/env python3
import json
import os

def parse_reason_results(directory):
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

if __name__ == "__main__":
    directory = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full"
    results = parse_reason_results(directory)

    print("Parsed results:")
    for r in results:
        acc = r['accuracy']
        fmt = r['format_compliance']
        rew = r['average_reward']
        lr = r['learning_rate']
        ep = r['epoch']
        sec = r['section']
        print("%s | E%s | %s | Acc:%.3f | Fmt:%.3f | Rew:%.3f" % (lr, ep, sec, acc, fmt, rew))