"""
Generate synthetic reasoning dataset for GRPO training.

This script creates 650 reasoning examples across 4 categories:
- 40% Chain-of-thought arithmetic (260 examples)
- 30% Word problems (195 examples)
- 20% Logic puzzles (130 examples)
- 10% Pattern completion (65 examples)
"""

import random
import json
from typing import Dict, List

# Set seed for reproducibility
random.seed(42)

def generate_arithmetic_problem(max_num=50) -> Dict:
    """Generate multi-step arithmetic with ground truth."""
    # Choose number of operations (2-3)
    num_ops = random.choice([2, 3])

    # Generate random numbers
    numbers = [random.randint(1, max_num) for _ in range(num_ops + 1)]
    operations = random.choices(['+', '-', '*'], k=num_ops)

    # Build expression
    expr_parts = []
    for i, num in enumerate(numbers):
        expr_parts.append(str(num))
        if i < len(operations):
            expr_parts.append(operations[i])

    expression = ' '.join(expr_parts)

    # Compute ground truth
    result = eval(expression)

    # Build reasoning trace
    steps = []
    current_val = numbers[0]
    step_num = 1

    for i, op in enumerate(operations):
        next_num = numbers[i + 1]
        if op == '+':
            new_val = current_val + next_num
            steps.append(f"Step {step_num}: {current_val} + {next_num} = {new_val}")
        elif op == '-':
            new_val = current_val - next_num
            steps.append(f"Step {step_num}: {current_val} - {next_num} = {new_val}")
        else:  # *
            new_val = current_val * next_num
            steps.append(f"Step {step_num}: {current_val} × {next_num} = {new_val}")
        current_val = new_val
        step_num += 1

    reasoning_trace = '\n'.join(steps)

    return {
        "instruction": "Solve this problem step by step:",
        "input": f"What is {expression}?",
        "reasoning_trace": reasoning_trace,
        "reasoning_steps": num_ops,
        "final_answer": str(result)
    }


def generate_word_problem() -> Dict:
    """Generate story-based math problems."""
    templates = [
        {
            "template": "{name} has {n1} boxes with {n2} {items} each. {pronoun_subject} gives {n3} {items} to {pronoun_possessive} friend. How many {items} does {pronoun_subject} have left?",
            "compute": lambda n1, n2, n3: n1 * n2 - n3,
            "steps": lambda n1, n2, n3, total, items: [
                f"Step 1: Calculate total {items}: {n1} boxes × {n2} {items} = {total} {items}",
                f"Step 2: Subtract {items} given away: {total} - {n3} = {total - n3} {items}"
            ]
        },
        {
            "template": "{name} earned ${n1} per hour for {n2} hours. {pronoun_subject} spent ${n3} on food. How much money does {pronoun_subject} have left?",
            "compute": lambda n1, n2, n3: n1 * n2 - n3,
            "steps": lambda n1, n2, n3, total, items: [
                f"Step 1: Calculate total earnings: ${n1} × {n2} hours = ${total}",
                f"Step 2: Subtract money spent: ${total} - ${n3} = ${total - n3}"
            ]
        },
        {
            "template": "A store has {n1} shelves with {n2} books on each shelf. They add {n3} more books. How many books are there in total?",
            "compute": lambda n1, n2, n3: n1 * n2 + n3,
            "steps": lambda n1, n2, n3, total, items: [
                f"Step 1: Calculate books on shelves: {n1} shelves × {n2} books = {total} books",
                f"Step 2: Add new books: {total} + {n3} = {total + n3} books"
            ]
        }
    ]

    names = ["Sarah", "John", "Maria", "Alex", "Emily", "David", "Lisa", "Michael"]
    items_list = ["cookies", "apples", "toys", "pencils", "books", "candies"]

    template_data = random.choice(templates)
    name = random.choice(names)
    items = random.choice(items_list)

    # Generate numbers
    n1 = random.randint(2, 10)
    n2 = random.randint(3, 12)
    n3 = random.randint(1, min(15, n1 * n2 - 1))

    # Determine pronouns based on name
    if name in ["Sarah", "Maria", "Emily", "Lisa"]:
        pronoun_subject = "she"
        pronoun_possessive = "her"
    else:
        pronoun_subject = "he"
        pronoun_possessive = "his"

    # Compute answer
    intermediate = n1 * n2
    answer = template_data["compute"](n1, n2, n3)

    # Build problem text
    problem_text = template_data["template"].format(
        name=name, n1=n1, n2=n2, n3=n3, items=items,
        pronoun_subject=pronoun_subject, pronoun_possessive=pronoun_possessive
    )

    # Build reasoning steps
    steps = template_data["steps"](n1, n2, n3, intermediate, items)
    reasoning_trace = '\n'.join(steps)

    return {
        "instruction": "Solve this word problem with clear reasoning:",
        "input": problem_text,
        "reasoning_trace": reasoning_trace,
        "reasoning_steps": 2,
        "final_answer": str(answer)
    }


def generate_logic_puzzle() -> Dict:
    """Generate simple deduction problems."""
    # Categorical logic examples
    categorical_data = [
        ("cats", "animals", "Fluffy"),
        ("dogs", "mammals", "Buddy"),
        ("roses", "flowers", "the red rose"),
        ("cars", "vehicles", "the sedan"),
        ("squares", "rectangles", "this shape")
    ]

    # Conditional logic examples
    conditional_data = [
        ("raining", "cloudy"),
        ("sunny", "warm"),
        ("winter", "cold"),
        ("a weekday", "a work day")
    ]

    # Choose puzzle type
    puzzle_type = random.choice(["categorical", "conditional"])

    if puzzle_type == "categorical":
        category1, category2, instance = random.choice(categorical_data)

        premises = [
            f"All {category1} are {category2}",
            f"{instance} is a {category1}"
        ]
        question = f"what can we conclude about {instance}?"

        steps = [
            f"Step 1: Given: All {category1} are {category2} (universal rule)",
            f"Step 2: Given: {instance} is a {category1} (specific instance)",
            f"Step 3: Apply rule: Since {instance} is a {category1}, and all {category1} are {category2}, {instance} must be a {category2}"
        ]

        answer = f"{instance} is a {category2}"

    else:  # conditional
        condition1, condition2 = random.choice(conditional_data)

        premises = [
            f"If it is {condition1}, then it is {condition2}",
            f"It is {condition1}"
        ]
        question = "what can we conclude?"

        steps = [
            f"Step 1: Given: If it is {condition1}, then it is {condition2} (conditional rule)",
            f"Step 2: Given: It is {condition1} (antecedent is true)",
            f"Step 3: Apply modus ponens: Since the condition is met, we conclude it is {condition2}"
        ]

        answer = f"It is {condition2}"

    # Build problem
    premises_text = " ".join(premises)
    problem_text = f"{premises_text}. {question}"

    # Build reasoning
    reasoning_trace = '\n'.join(steps)

    return {
        "instruction": "Solve this logic puzzle step by step:",
        "input": problem_text.capitalize(),
        "reasoning_trace": reasoning_trace,
        "reasoning_steps": 3,
        "final_answer": answer
    }


def generate_pattern_problem() -> Dict:
    """Generate pattern completion problems."""
    pattern_types = [
        {
            "name": "arithmetic",
            "generate": lambda: random.randint(2, 5),
            "next": lambda seq, diff: seq[-1] + diff,
            "describe": lambda diff: f"Each number is {diff} more than the previous" if diff > 0 else f"Each number is {-diff} less than the previous"
        },
        {
            "name": "geometric",
            "generate": lambda: random.randint(2, 3),
            "next": lambda seq, mult: seq[-1] * mult,
            "describe": lambda mult: f"Each number is {mult} times the previous"
        }
    ]

    pattern_type = random.choice(pattern_types)

    if pattern_type["name"] == "arithmetic":
        start = random.randint(1, 20)
        diff = pattern_type["generate"]()
        sequence = [start]
        for _ in range(3):
            sequence.append(sequence[-1] + diff)
        next_val = pattern_type["next"](sequence, diff)
        description = pattern_type["describe"](diff)

        # Verification steps
        verify_steps = [f"{sequence[i]}+{diff}={sequence[i+1]}" for i in range(len(sequence)-1)]
    else:  # geometric
        start = random.randint(2, 10)
        mult = pattern_type["generate"]()
        sequence = [start]
        for _ in range(3):
            sequence.append(sequence[-1] * mult)
        next_val = pattern_type["next"](sequence, mult)
        description = pattern_type["describe"](mult)

        # Verification steps
        verify_steps = [f"{sequence[i]}×{mult}={sequence[i+1]}" for i in range(len(sequence)-1)]

    sequence_str = ', '.join(map(str, sequence)) + ', ?'

    reasoning_trace = f"Step 1: Find the pattern: {description}\n"
    reasoning_trace += f"Step 2: Verify: {', '.join(verify_steps)}\n"
    reasoning_trace += f"Step 3: Apply pattern: {sequence[-1]}{'×' if pattern_type['name']=='geometric' else '+'}{diff if pattern_type['name']=='arithmetic' else mult}={next_val}"

    return {
        "instruction": "Complete the pattern and explain your reasoning:",
        "input": sequence_str,
        "reasoning_trace": reasoning_trace,
        "reasoning_steps": 3,
        "final_answer": str(next_val)
    }


def create_reasoning_dataset(total_examples=500) -> List[Dict]:
    """
    Create complete dataset with balanced categories.

    Distribution:
    - 40% Chain-of-thought arithmetic
    - 30% Word problems
    - 20% Logic puzzles
    - 10% Pattern completion
    """
    # Calculate number of examples per category based on total_examples
    # num_arithmetic = int(total_examples * 0.40)
    # num_word = int(total_examples * 0.30)
    # num_logic = int(total_examples * 0.20)
    # num_pattern = int(total_examples * 0.10)
    num_arithmetic = int(total_examples)
    num_word = int(total_examples * 0.0)
    num_logic = int(total_examples * 0.0)
    num_pattern = int(total_examples * 0.0)

    dataset = []

    print("Generating arithmetic problems...")
    for i in range(num_arithmetic):
        dataset.append(generate_arithmetic_problem())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{num_arithmetic} arithmetic problems generated")

    print("Generating word problems...")
    for i in range(num_word):
        dataset.append(generate_word_problem())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{num_word} word problems generated")

    print("Generating logic puzzles...")
    for i in range(num_logic):
        dataset.append(generate_logic_puzzle())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{num_logic} logic puzzles generated")

    print("Generating pattern problems...")
    for i in range(num_pattern):
        dataset.append(generate_pattern_problem())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{num_pattern} pattern problems generated")

    # create an output field
    for d in dataset:
        d['output'] = f"<think> {d['reasoning_trace']} </think>\n### Final: {d['final_answer']}"

    # Shuffle for random distribution
    random.shuffle(dataset)

    print(f"\nTotal examples generated: {len(dataset)}")
    return dataset


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Reasoning Dataset for GRPO Training")
    print("=" * 60)

    # Generate dataset
    data = create_reasoning_dataset(total_examples=1500)

    # Save to file
    output_path = "reasoning-sft-data-med-arith.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nDataset saved to: {output_path}")

    # Print sample
    print("\n" + "=" * 60)
    print("Sample Examples:")
    print("=" * 60)
    for i, example in enumerate(data[:3]):
        print(f"\nExample {i + 1}:")
        print(f"Instruction: {example['instruction']}")
        print(f"Input: {example['input']}")
        print(f"Reasoning Trace:\n{example['reasoning_trace']}")
        print(f"Final Answer: {example['final_answer']}")
        print("-" * 60)
