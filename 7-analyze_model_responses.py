#!/usr/bin/env python3
"""
Analyze model responses using LLM judge via Ollama.

Usage:
    python 7-generate_model_responses.py test_data_with_gpt2-medium-355M-lora-default_responses.json
    python 7-generate_model_responses.py test_data_with_gpt2-medium-355M-lora-default_responses.json --judge-model llama3:8b
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm

from llms_from_scratch_utils import (
    PATH_PREFIX,
    query_ollama,
)


def load_file(file_path):
    """Load JSON data from file."""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data


def format_input(entry):
    """Format instruction data entry into prompt format."""
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def analyze_model_responses(json_data, judge_model="gpt-oss:20b", ollama_url="http://localhost:11434/api/chat"):
    """
    Analyze model responses by section using an LLM judge via Ollama.
    Expects consolidated format with detailed_results containing sections.
    """
    section_analyses = {}

    # Extract sections from consolidated format
    sections_data = json_data["detailed_results"]

    for section_name, section_data in sections_data.items():
        print(f"\nAnalyzing {section_name} section ({len(section_data)} entries)...")

        scores = []
        detailed_results = []

        for entry in tqdm(section_data, desc=f"Analyzing {section_name}"):
            prompt = (
                f"Given the input `{format_input(entry)}` "
                f"and correct output `{entry['output']}` "
                f"score the model's response `{entry['model_response']}` "
                f"on a scale of 0 to 100, where 0 is the worst and 100 is the best score. "
                f"Your output should be in the following format: Score: <integer> \nRationale: <explanation>"
            )

            try:
                judge_response = query_ollama(prompt, model=judge_model, url=ollama_url)

            except Exception as e:
                print(f"Unable to query ollama: {e}")
                judge_response = f"Error: {str(e)}"

            try:
                # Extract score from response
                score_str = judge_response.split("Score: ")[1].split("Rationale:")[0].strip()
                # Handle various formats like "Score: 85" or "Score: 85."
                score = int(score_str.rstrip('.'))

                rationale = judge_response.split("Rationale:")[1].strip() if "Rationale:" in judge_response else ""

                scores.append(score)
                detailed_results.append({
                    "instruction": entry["instruction"],
                    "input": entry.get("input", ""),
                    "expected_output": entry["output"],
                    "model_response": entry["model_response"],
                    "score": score,
                    "rationale": rationale
                })

            except Exception as e:
                print(f"\nError parsing score for entry: {entry['instruction'][:50]}...")
                print(f"Judge response: {judge_response[:200]}...")
                print(f"Error: {e}")
                # Add a failure entry
                detailed_results.append({
                    "instruction": entry["instruction"],
                    "input": entry.get("input", ""),
                    "expected_output": entry["output"],
                    "model_response": entry["model_response"],
                    "score": None,
                    "rationale": f"Error: {str(e)}",
                    "raw_judge_response": judge_response
                })

        # Calculate statistics for this section
        valid_scores = [s for s in scores if s is not None]
        if valid_scores:
            avg_score = sum(valid_scores) / len(valid_scores)
            min_score = min(valid_scores)
            max_score = max(valid_scores)
        else:
            avg_score = min_score = max_score = 0

        section_analyses[section_name] = {
            "summary": {
                "total_entries": len(section_data),
                "successful_scores": len(valid_scores),
                "failed_scores": len(section_data) - len(valid_scores),
                "average_score": avg_score,
                "min_score": min_score,
                "max_score": max_score
            },
            "detailed_results": detailed_results
        }

    return section_analyses


def main():
    parser = argparse.ArgumentParser(
        description="Analyze model responses using LLM judge"
    )
    parser.add_argument(
        "json_filename",
        type=str,
        help="JSON filename with model responses (e.g., test_data_with_gpt2-medium-355M-lora-default_responses.json)"
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-oss:20b",
        help="Ollama model to use as judge (default: gpt-oss:20b)"
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434/api/chat",
        help="Ollama API URL (default: http://localhost:11434/api/chat)"
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=PATH_PREFIX,
        help="Directory to store results (default: PATH_PREFIX)"
    )
    args = parser.parse_args()

    # Construct full JSON path using PATH_PREFIX
    json_path = Path(args.out_dir) / args.json_filename
    if not json_path.exists():
        print(f"Error: JSON file not found: {json_path}")
        print(f"Looking in directory: {args.out_dir}")
        return

    print(f"{'='*60}")
    print(f"Analyzing Model Responses")
    print(f"{'='*60}")
    print(f"JSON file: {json_path.name}")
    print(f"Judge model: {args.judge_model}")
    print(f"Ollama URL: {args.ollama_url}")

    # Load JSON data with responses
    print(f"\nLoading data from {json_path}...")
    json_data = load_file(json_path)

    # Calculate total entries from consolidated format
    if "detailed_results" in json_data:
        total_entries_to_analyze = sum(len(section_data) for section_data in json_data["detailed_results"].values())
        sections = list(json_data["detailed_results"].keys())
        print(f"Detected consolidated format with sections: {', '.join(sections)}")
        print(f"Total entries to analyze: {total_entries_to_analyze}")
    else:
        print("Error: Expected consolidated format with 'detailed_results' key")
        return

    # Analyze responses
    print(f"\nAnalyzing responses using {args.judge_model}...")
    section_analyses = analyze_model_responses(
        json_data,
        judge_model=args.judge_model,
        ollama_url=args.ollama_url
    )

    # Calculate overall statistics across all sections
    all_scores = []
    total_entries = 0
    total_successful = 0
    all_detailed_results = []

    for section_name, section_analysis in section_analyses.items():
        section_summary = section_analysis["summary"]
        total_entries += section_summary["total_entries"]
        total_successful += section_summary["successful_scores"]

        # Collect all scores for overall stats
        section_scores = [result["score"] for result in section_analysis["detailed_results"]
                         if result["score"] is not None]
        all_scores.extend(section_scores)

        # Add section identifier to detailed results
        for result in section_analysis["detailed_results"]:
            result["section"] = section_name
            all_detailed_results.append(result)

    # Calculate overall statistics
    if all_scores:
        overall_avg = sum(all_scores) / len(all_scores)
        overall_min = min(all_scores)
        overall_max = max(all_scores)
    else:
        overall_avg = overall_min = overall_max = 0

    # Save analysis results
    json_name = json_path.stem
    output_file = f"{args.out_dir}/{json_name}_ca.json"

    print(f"\nSaving analysis to {output_file}...")
    analysis_output = {
        "model_info": json_data.get("model_name", "unknown"),
        "training_params": json_data.get("training_params", {}),
        "overall_summary": {
            "total_entries": total_entries,
            "successful_scores": len(all_scores),
            "failed_scores": total_entries - len(all_scores),
            "overall_average_score": overall_avg,
            "overall_min_score": overall_min,
            "overall_max_score": overall_max,
            "judge_model": args.judge_model,
            "sections_analyzed": list(section_analyses.keys())
        },
        "section_summaries": {
            section_name: section_analysis["summary"]
            for section_name, section_analysis in section_analyses.items()
        },
        "detailed_results": {
            section_name: section_analysis["detailed_results"]
            for section_name, section_analysis in section_analyses.items()
        }
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(analysis_output, f, indent=4, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")
    print(f"Total entries analyzed: {total_entries}")
    print(f"Sections: {', '.join(section_analyses.keys())}")
    print(f"Successful scores: {len(all_scores)}")
    print(f"Failed scores: {total_entries - len(all_scores)}")
    print(f"Overall average score: {overall_avg:.2f}")
    print(f"Overall min score: {overall_min}")
    print(f"Overall max score: {overall_max}")

    print(f"\nSection Breakdown:")
    for section_name, section_analysis in section_analyses.items():
        summary = section_analysis["summary"]
        print(f"  {section_name}: {summary['average_score']:.2f} avg "
              f"({summary['successful_scores']}/{summary['total_entries']} successful)")

    print(f"\nDetailed results saved to: {output_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
