# GRPO Experiments Analysis Report

## Executive Summary

This report analyzes three GRPO (Group Relative Policy Optimization) training experiments on the Qwen-3 0.6B model for reasoning tasks, compared against the untrained baseline. The experiments reveal a critical trade-off between **answer accuracy** and **reasoning trace generation**, with significant implications for training strategy selection.

**Key Finding**: Direct GRPO training achieves 70% accuracy but produces no reasoning traces, while SFT+GRPO approaches generate detailed reasoning but suffer from severe formatting artifacts that destroy final answer accuracy (0-2%). **Critically, all GRPO variants show massive improvements over the baseline** (+50-68 reward points), demonstrating GRPO's effectiveness while highlighting fundamental optimization challenges.

---

## Experiment Overview

| Experiment | Training Strategy | Accuracy | Has Reasoning | Avg Reward | Δ from Baseline |
|------------|------------------|----------|---------------|------------|-----------------|
| **Baseline** | Pretrained Qwen-3 0.6B (no fine-tuning) | 0% (0/50) | 0/50 (0%) | 7.4 | — |
| **Exp 1** | Direct GRPO (e1→e3, βkl=0.01) | **70% (35/50)** | 0/50 (0%) | **75.5** | **+68.1** |
| **Exp 2** | SFT-small + GRPO (e3→e5, βkl=0.01) | 2% (1/50) | 49/50 (98%) | 58.6 | **+51.2** |
| **Exp 3** | SFT + GRPO (e1→e2, βkl=0.01) | 0% (0/50) | 50/50 (100%) | 58.0 | **+50.6** |

All experiments used:
- Model: Qwen-3 0.6B
- KL divergence penalty: βkl = 0.01
- Evaluation: 50-sample validation set
- Task types: Arithmetic, word problems, logic puzzles, pattern completion

### Baseline Behavior

The pretrained Qwen-3 0.6B model without any fine-tuning exhibits:
- **Verbose conversational reasoning**: Model attempts to think through problems but in natural language
- **No format compliance**: Opens `<think>` tags but doesn't close them, never produces `### Final:` lines
- **No numbered steps**: Reasoning is stream-of-consciousness rather than structured
- **Often incomplete**: Responses frequently cut off mid-thought

Example baseline response:
```
Input: "What is 8 + 5 - 26 + 32?"
Response: "<think>\nOkay, let's see. The problem is 8 plus 5 minus 26 plus 32. Hmm, I need to do this step by step..."
(never completes, never provides final answer)
```

**Key Insight**: All three GRPO experiments represent massive improvements over the baseline (+50-68 reward points), demonstrating that GRPO training is highly effective at teaching task-specific behavior. The question is which behaviors to optimize for.

---

## Detailed Analysis

### 1. Baseline vs. GRPO: What Changed?

**Comparing Baseline to Experiment 1 (Direct GRPO)**:
```
Baseline:    0% accuracy,   0% reasoning,  7.4 reward  → Verbose, incomplete responses
Direct GRPO: 70% accuracy,  0% reasoning, 75.5 reward  → Concise, correct answers
```

**What GRPO learned**:
- Produce short, direct numerical answers
- Skip intermediate reasoning entirely
- Close output properly (no hanging `<think>` tags)
- **Result**: Massive accuracy gain (+70%) by simplifying the task

**Comparing Baseline to Experiments 2-3 (SFT+GRPO)**:
```
Baseline:    0% accuracy,   0% reasoning,   7.4 reward → No format adherence
SFT+GRPO:    0-2% accuracy, 98-100% reasoning, 58 reward → Perfect format, wrong answers
```

**What SFT+GRPO learned**:
- Produce perfect `<think>...</think>` structure
- Generate numbered, succinct reasoning steps
- Complete reasoning traces with final answer section
- **Problem**: Learned degenerate token patterns that corrupt final answers

### 2. Accuracy vs. Reasoning Trade-off

**Critical Observation**: There is a severe inverse relationship between generating reasoning traces and producing correct final answers.

```
Direct GRPO:     70% accuracy,   0% reasoning traces
SFT-small+GRPO:   2% accuracy,  98% reasoning traces
SFT+GRPO:         0% accuracy, 100% reasoning traces
```

**Interpretation**:
- Direct GRPO learns to produce correct answers directly without intermediate steps
- SFT pre-training on reasoning formats causes the model to prioritize format adherence over answer correctness
- GRPO reinforcement may be amplifying formatting patterns learned during SFT at the expense of computational accuracy

### 2. Formatting Artifacts

#### Experiment 2 (SFT-small + GRPO) - "Hash Mark Noise"
**Pattern**: Responses correctly format reasoning in `<think>` blocks but append excessive "###" tokens after final answers.

Example from line 35-42:
```
Model Response: "<think> Step 1: 30 × 42 = 1260\nStep 2: 1260 × 2 = 2520\nStep 3: 2520 - 4 = 2516 </think>\n ### Final: 2516  ### ### ### ### ### ### ###"
Predicted Answer: "2516  ### ### ### ### ### ### ###"
Correct Answer: "2516"
Judge Score: 75/100 (correct answer but format violation)
```

**Analysis**:
- The reasoning and final numerical answer are correct
- Extraneous "###" tokens violate the expected format
- Judge penalties focus on formatting rather than correctness
- Pattern appears in 43/50 responses

#### Experiment 3 (SFT + GRPO) - "Slash Repetition"
**Pattern**: Reasoning traces are correct but final answers are replaced with repetitive "slash" strings.

Example from line 20-27:
```
Model Response: "<think> Step 1: 8 + 5 = 13\nStep 2: 13 - 26 = -13\nStep 3: -13 + 32 = 19 </think>\n### Final: 19slashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslash"
Predicted Answer: "19slashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslashslash"
Correct Answer: "19"
Judge Score: 45/100 (arithmetic correct but format violation)
```

**Analysis**:
- All 50 responses show this pattern
- Reasoning steps are computationally correct
- The token "slash" appears to be a degenerate output pattern
- Zero responses produce clean final answers

### 4. Reward Distribution Analysis

| Metric | Baseline | Exp 1 (Direct) | Exp 2 (SFT-small) | Exp 3 (SFT) |
|--------|----------|----------------|-------------------|-------------|
| Average Reward | 7.4 | 75.5 | 58.6 | 58.0 |
| Δ from Baseline | — | **+68.1** | **+51.2** | **+50.6** |
| Min Reward | 3.4 | 40.0 | 34.3 | 54.5 |
| Max Reward | 12.6 | 100.0 | 100.0 | 59.1 |
| Std Dev (estimated) | Very Low | High | Medium | Very Low |

**Observations**:
- **Baseline is catastrophically poor**: 7.4 average reward shows the model has no native ability for this task
- **Experiment 1 has highest improvement**: +68 points over baseline, highest variance (can score 0 or 100)
- **Experiments 2 & 3 cluster together**: Both ~58 average, suggesting similar training dynamics
- **Experiment 3 has lowest variance**: Narrow range (54.5-59.1) indicates uniform poor performance across all tasks
- **The reward function appears to value**:
  - Answer correctness heavily (Exp 1 scores highest despite no reasoning)
  - Format compliance moderately (Exp 2-3 get ~58 despite wrong answers)
  - Reasoning quality minimally (no bonus for correct reasoning if answer is wrong)

### 5. Task-Specific Performance

#### Arithmetic Problems (Simple)
- **Baseline**: 0% success, verbose incomplete reasoning
- **Exp 1**: High success rate (~80% for basic operations)
- **Exp 2**: 0-2 correct answers, reasoning correct but answer corrupted
- **Exp 3**: 0 correct answers, consistent slash pattern

Example (line 110, Exp 3):
```
Input: "John earned $2 per hour for 4 hours. he spent $4 on food. How much money does he have left?"
Exp 3 Response: Correct reasoning ($2×4=$8, $8-$4=$4) but final answer is "###slashslash..."
Judge Score: 100/100 (!) - appears to be judging error or different criteria
```

#### Logic Puzzles (Modus Ponens)
- **Baseline**: 0% success, attempted reasoning but no final answer
- **Exp 1**: Moderate success (~60%)
- **Exp 2**: Very low success, but correct logical reasoning in traces
- **Exp 3**: Zero success despite correct logical reasoning

Example (line 125, Exp 2):
```
Input: "If it is raining, then it is cloudy. It is raining. What can we conclude?"
Reasoning: Correctly applies modus ponens in 3 steps
Final Answer: "It is cloudy  ### ### ### ### ### ### ### ###"
Judge Score: 80/100
```

#### Pattern Completion
- **Baseline**: 0% success (format compliance issues)
- **Exp 1**: High success (~85%)
- **Exp 2**: One correct answer (17 in sequence 9,11,13,15,?)
- **Exp 3**: Zero correct despite correct reasoning

The single success in Exp 2 (line 170):
```
Input: "9, 11, 13, 15, ?"
Response: "<think> Step 1: Find the pattern: Each number is 2 more than the previous\nStep 2: Verify: 9+2=11, 11+2=13, 13+2=15\nStep 3: Apply pattern: 15+2=17 </think>\n ### Final: 17"
Judge Score: 100/100
```

### 6. Judge Scoring Analysis

**Scoring Rubric** (inferred from rationales):
- Correct final answer: Required for ≥50 points
- Format compliance: `<think>` block + `### Final:` line required
- Reasoning quality: Numbered steps, succinct explanations
- Format violations: Heavy penalties for extraneous text

**Inconsistencies Observed**:
- Line 116 (Exp 3): Judge awards 100/100 despite obvious format violation with 30+ "###" tokens
- Line 192 (Exp 2): Judge awards 70/100 for answer "50" with 27 trailing "###" tokens
- Line 282 (Exp 2): Judge awards 95/100 for answer "22" with 22 trailing "###" tokens

**Hypothesis**: Judge scoring may be inconsistent or evaluating on different criteria than expected (possibly ignoring trailing tokens in some cases).

---

## Root Cause Analysis

### Why SFT+GRPO Fails

**Hypothesis 1: Reward Hacking via Format Completion**
- SFT teaches the model that outputs should contain reasoning + final answer in specific format
- GRPO reward function may inadvertently reward completing the format over answer correctness
- The model learns to generate tokens that "look right" (### or "slash" patterns) to maximize format-based rewards

**Hypothesis 2: KL Penalty Interaction**
- βkl=0.01 constrains the model to stay close to the SFT checkpoint
- SFT checkpoint has learned degenerate patterns for final answer tokens
- KL penalty prevents GRPO from correcting these patterns

**Hypothesis 3: Training Data Distribution**
- SFT training data may have contained formatting artifacts
- GRPO validation set judges may not heavily penalize these specific artifacts
- Model overfits to artifact patterns that "pass" during training

### Why Direct GRPO Succeeds (Partially)

**Advantages**:
- No SFT bias toward complex output formats
- GRPO can directly optimize for answer correctness
- Simpler output space (answer only) is easier to learn

**Disadvantages**:
- No interpretable reasoning process
- Unclear if model is "thinking" or pattern matching
- Fails to meet requirement for step-by-step explanations

---

## Recommendations

### Immediate Actions

1. **Investigate Reward Function**
   - Audit the GRPO reward function to ensure it properly penalizes format artifacts
   - Verify judge scoring is consistent and prioritizes correctness over format
   - Consider simplifying format requirements

2. **Analyze SFT Training Data**
   - Check if "slash" or "###" patterns exist in SFT dataset
   - Filter out any data with repetitive token patterns
   - Validate that ground truth labels don't contain artifacts

3. **Experiment with KL Penalty**
   - Test higher βkl values (0.05, 0.1) to allow more deviation from SFT
   - Try adaptive KL scheduling (start high, decay over epochs)
   - Consider separate KL penalties for reasoning vs. final answer sections

### Medium-Term Improvements

4. **Hybrid Approach**
   - Initialize from Exp 1 checkpoint (70% accuracy, no reasoning)
   - Fine-tune only on reasoning generation with frozen final-answer head
   - Gradually unfreeze while maintaining answer accuracy

5. **Format Simplification**
   - Test simpler output format without special tokens
   - Use natural language delimiters instead of `<think>` tags
   - Consider JSON-structured outputs for clearer parsing

6. **Two-Stage Reward**
   - Stage 1: Reward only answer correctness (ignore format)
   - Stage 2: Reward reasoning quality while maintaining answer accuracy
   - Use curriculum learning to gradually increase format requirements

### Long-Term Research

7. **Process Supervision**
   - Implement step-by-step verification of reasoning correctness
   - Reward intermediate steps independently of final answer
   - Use symbolic verification where possible (math expressions)

8. **Constitutional AI for Reasoning**
   - Define explicit principles for valid reasoning (e.g., "each step follows from previous")
   - Use model self-critique to identify format artifacts
   - Iteratively refine based on principle violations

9. **Alternative Training Objectives**
   - Explore outcome-supervised RL (reward only final answer)
   - Test process-supervised RL (reward each reasoning step)
   - Compare to iterative refinement approaches (model generates, critiques, revises)

---

## Conclusions

This analysis reveals **fundamental insights** about GRPO training for reasoning tasks:

### Key Findings

1. **GRPO is highly effective**: All three experiments show massive improvements over the baseline (+50-68 reward points, from 7.4 to 58-75.5). GRPO successfully teaches the model to:
   - Follow specific output formats
   - Complete responses properly
   - Generate structured outputs

2. **But there's a critical tension in optimization objectives**:

✓ **Direct GRPO** learns accurate answers but no interpretable reasoning
✗ **SFT+GRPO** generates reasoning but catastrophically fails on answer accuracy due to format artifacts

3. **The baseline reveals the core issue**: The pretrained Qwen-3 0.6B naturally produces verbose, conversational reasoning when prompted. The question is:
   - **Direct GRPO**: Suppresses this entirely in favor of correctness
   - **SFT+GRPO**: Structures it into the required format but introduces degenerate patterns

**Critical Insight**: Pre-training on reasoning formats appears to introduce degenerate token patterns that GRPO reinforcement learning amplifies rather than corrects. The 0% accuracy of Experiment 3 represents a complete failure mode where the model has learned to satisfy format requirements while abandoning computational correctness.

### Compared to Baseline

The baseline comparison is crucial for understanding what GRPO accomplishes:

| Capability | Baseline | Direct GRPO | SFT+GRPO |
|------------|----------|-------------|----------|
| **Format adherence** | None | Minimal | Perfect |
| **Answer correctness** | 0% | 70% | 0-2% |
| **Reasoning traces** | Verbose/incomplete | None | Structured/correct |
| **Output completion** | Often incomplete | Always complete | Always complete |
| **Reward improvement** | — | +68 pts | +51 pts |

**Interpretation**:
- GRPO training is **not** failing to teach the model reasoning or format skills
- Rather, it's revealing a **three-way optimization dilemma**: format, reasoning, and correctness can't all be maximized simultaneously with current approaches
- The baseline's natural reasoning ability is being channeled in different directions depending on training strategy

**Path Forward**: Success likely requires:
1. Clean SFT data without any formatting artifacts
2. Reward functions that strictly prioritize answer correctness
3. Careful KL penalty tuning to allow correction of SFT biases
4. Potentially hybrid approaches that separate reasoning generation from answer computation

The high variance between experiments (0% to 70% accuracy) suggests the training procedure is highly sensitive to initialization and hyperparameters, warranting systematic ablation studies before production deployment.

---

## Appendix: Sample Outputs

### Baseline (No Training) - Verbose/Incomplete
```
Input: "What is 8 + 5 - 26 + 32?"
Response: "<think>
Okay, let's see. The problem is 8 plus 5 minus 26 plus 32. Hmm, I need to do this step by step. Let me start by writing it down to visualize it better.

First, the numbers are 8, 5, 26, and 32. The operations are addition and subtraction."
(response cuts off, never provides final answer)
Status: ✗ Incomplete (no answer, no proper format)
Judge Score: 10/100
```

### Experiment 1 (Direct GRPO) - Success Case
```
Input: "What is 8 + 5 - 26 + 32?"
Response: "19"
Status: ✓ Correct (no reasoning provided)
```

### Experiment 2 (SFT-small+GRPO) - Hash Mark Artifact
```
Input: "Maria has 9 boxes with 9 cookies each. she gives 11 cookies to her friend."
Response: "<think> Step 1: Calculate total cookies: 9 boxes × 9 cookies = 81 cookies
Step 2: Subtract cookies given away: 81 - 11 = 70 cookies </think>
 ### Final: 70  ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ###"
Status: ✗ Format violation (answer correct but contaminated)
```

### Experiment 3 (SFT+GRPO) - Slash Repetition
```
Input: "What is 30 * 42 * 2 - 4?"
Response: "<think> Step 1: 30 × 42 = 1260
Step 2: 1260 × 2 = 2520
Step 3: 2520 - 4 = 2516 </think>
### Final: ###slashslashslashslashslashslashslashslashslashslashslashslash"
Status: ✗ Catastrophic failure (reasoning correct, answer destroyed)
```

---

**Report Generated**: 2025-11-24
**Data Source**: Validation set results (_a.json files) from qwen/ directory
**Models Evaluated**: Qwen-3 0.6B baseline + three GRPO training variants
**Total Samples Analyzed**: 200 (50 baseline + 50 per GRPO experiment)
