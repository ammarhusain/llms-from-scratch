#!/usr/bin/env python3
import json
import os

# Get one example file to understand the judge score structure
filepath = "/Users/ammarh/Documents/code-junkyard/llms-from-scratch/9-reasoning-data/qwen-ppo-base/reason-full/1e6lr_policy-qwen-3-0.6B-sft-reason_e1-ppo_e20_ca.json"

with open(filepath, 'r') as f:
    data = json.load(f)

print("Sample entry structure:")
if 'detailed_results' in data and 'test' in data['detailed_results']:
    sample_entry = data['detailed_results']['test'][0]
    for key in sample_entry.keys():
        if 'judge' in key.lower():
            print("  %s: %s" % (key, sample_entry[key]))
        if 'reward' in key.lower():
            print("  %s: %s" % (key, sample_entry[key]))