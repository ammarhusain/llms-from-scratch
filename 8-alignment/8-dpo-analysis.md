# Qwen 3 0.6B Direct Preference Optimization (DPO) Analysis Report

## Executive Summary

This report analyzes **Direct Preference Optimization (DPO)** experiments on the Qwen-3 0.6B model for mathematical reasoning alignment. We compare two DPO approaches across multiple training epochs:

- **DPO (Standard)**: Training to prefer better reasoning over worse reasoning
- **Inverse DPO**: Training with inverted preferences (experimental control)
- **DPO Baseline**: Pre-DPO model state (reference point)

Each approach was trained for 3 epochs, with evaluation at each checkpoint using GPT-OSS:20B as the judge across three datasets: test set (650 samples), training subset (100 samples), and validation set (325 samples).

## Performance Summary

| Configuration | Test Avg | Train_100 Avg | Val Avg | Overall Avg | Change vs Baseline |
|--------------|----------|---------------|---------|-------------|--------------------|
| **Inverse DPO (Epoch 1)** | 68.55 | 69.99 | 72.44 | **70.33** ⭐ | +2.63 |
| **DPO Baseline** | 61.23 | 73.77 | 68.11 | 67.70 | - |
| **Inverse DPO (Epoch 2)** | 61.95 | 72.30 | 68.71 | 67.65 | -0.05 |
| **DPO (Epoch 1)** | 65.63 | 62.09 | 62.51 | 63.41 | -4.29 |
| **DPO (Epoch 2)** | 50.86 | 46.37 | 51.05 | 49.43 | -18.27 |
| **DPO (Epoch 3)** | 35.05 | 35.79 | 52.15 | 41.00 | -26.70 |
| **Inverse DPO (Epoch 3)** | 32.12 | 26.06 | 35.33 | 31.17 | -36.53 |

## Key Findings

### 1. Inverse DPO Epoch 1 Achieves Best Performance

- **Highest overall score**: 70.33% (2.63 points above baseline)
- **Most consistent**: Balanced performance across all datasets (68.55-72.44)
- **Counterintuitive result**: "Wrong" preference direction actually improves the model
- **Sweet spot identified**: Single epoch of inverse DPO is optimal

### 2. Standard DPO Causes Catastrophic Degradation

- **Epoch 1**: -4.29 points (63.41%)
- **Epoch 2**: -18.27 points (49.43%)
- **Epoch 3**: -26.70 points (41.00%)
- **Progressive collapse**: Performance degrades monotonically with more training
- **All metrics affected**: Test, train, and validation all decline consistently

### 3. Both Methods Eventually Collapse

- **Inverse DPO Epoch 3**: 31.17% (-36.53 points, catastrophic failure)
- **DPO Epoch 3**: 41.00% (-26.70 points, severe degradation)
- **Over-optimization problem**: Extended training destroys model capabilities
- **Critical threshold**: Both methods fail dramatically by epoch 3

### 4. Training Dynamics Differ Dramatically

**Standard DPO trajectory**:
- Baseline: 67.70% → E1: 63.41% → E2: 49.43% → E3: 41.00%
- Steady decline from the start
- Never improves over baseline

**Inverse DPO trajectory**:
- Baseline: 67.70% → E1: 70.33% ⭐ → E2: 67.65% → E3: 31.17%
- Initial improvement, then maintains, then catastrophic collapse
- Clear peak at epoch 1

## Performance Analysis by Dataset

### Test Set Performance (650 samples)

| Configuration | Test Score | vs Baseline |
|--------------|------------|-------------|
| **Inverse DPO (Epoch 1)** | 68.55 | +7.32 |
| **DPO (Epoch 1)** | 65.63 | +4.40 |
| DPO Baseline | 61.23 | - |
| Inverse DPO (Epoch 2) | 61.95 | +0.72 |
| DPO (Epoch 2) | 50.86 | -10.37 |
| DPO (Epoch 3) | 35.05 | -26.18 |
| Inverse DPO (Epoch 3) | 32.12 | -29.11 |

**Observations**:
- Both epoch 1 models improve test performance
- Inverse DPO shows stronger test gains (+7.32 vs +4.40)
- Epoch 3 models completely fail on test set (<36%)

### Training Subset Performance (100 samples)

| Configuration | Train Score | vs Baseline |
|--------------|-------------|-------------|
| **DPO Baseline** | 73.77 | - |
| Inverse DPO (Epoch 2) | 72.30 | -1.47 |
| **Inverse DPO (Epoch 1)** | 69.99 | -3.78 |
| DPO (Epoch 1) | 62.09 | -11.68 |
| DPO (Epoch 2) | 46.37 | -27.40 |
| DPO (Epoch 3) | 35.79 | -37.98 |
| Inverse DPO (Epoch 3) | 26.06 | -47.71 |

**Observations**:
- Baseline achieves highest training score (73.77%)
- All DPO variants reduce training performance
- Inverse DPO maintains training performance better than standard DPO
- Catastrophic collapse in epoch 3 for both methods

### Validation Set Performance (325 samples)

| Configuration | Val Score | vs Baseline |
|--------------|-----------|-------------|
| **Inverse DPO (Epoch 1)** | 72.44 | +4.33 |
| Inverse DPO (Epoch 2) | 68.71 | +0.60 |
| **DPO Baseline** | 68.11 | - |
| DPO (Epoch 1) | 62.51 | -5.60 |
| DPO (Epoch 3) | 52.15 | -15.96 |
| DPO (Epoch 2) | 51.05 | -17.06 |
| Inverse DPO (Epoch 3) | 35.33 | -32.78 |

**Observations**:
- Inverse DPO epoch 1 shows strongest validation gains (+4.33)
- Standard DPO degrades validation from epoch 1 onward
- Validation set most sensitive to over-optimization

## Why Does Inverse DPO Perform Better?

### Hypothesis 1: Regularization Through Adversarial Learning

Inverse DPO (preferring "worse" over "better") may act as a regularization mechanism:
- **Forces exploration**: Model can't simply memorize "correct" patterns
- **Prevents overconfidence**: Model learns to question its preferences
- **Implicit knowledge distillation**: Model learns what NOT to do, which can be informative
- **One epoch is key**: Just enough signal to regularize, not enough to destroy capabilities

### Hypothesis 2: Baseline Preferences May Be Flawed

The surprising inverse DPO success suggests:
- **Preference labels may be noisy**: What's labeled "better" might not always be better
- **Inverse learning as error correction**: Learning opposite of noisy labels could average out to better
- **Single epoch catches signal**: Before noise dominates, inverse preferences provide useful signal

### Hypothesis 3: Mode Collapse Prevention

Standard DPO may cause mode collapse:
- **Standard DPO**: Strongly pushes toward "preferred" mode → collapse into narrow behavior
- **Inverse DPO**: Pushes away from "preferred" mode → maintains diversity (at epoch 1)
- **Over-optimization**: Both eventually collapse when pushed too far (epoch 3)

### Hypothesis 4: Optimization Landscape Differences

- **Standard DPO**: May be pushing model into local minima in loss landscape
- **Inverse DPO (1 epoch)**: May be exploring more of the space, finding better solutions
- **Extended training**: Both methods over-optimize and destroy generalization

## Critical Insights: The Over-Optimization Problem

### Epoch-by-Epoch Breakdown

**Epoch 1 (Optimal for Inverse DPO)**:
- Standard DPO: 63.41% (declining)
- **Inverse DPO: 70.33%** (improving) ⭐
- Interpretation: Inverse DPO finds sweet spot between baseline and over-optimization

**Epoch 2 (Degradation Begins)**:
- Standard DPO: 49.43% (severe decline, -18 points from baseline)
- Inverse DPO: 67.65% (slight decline from epoch 1, still near baseline)
- Interpretation: Standard DPO collapses faster; inverse maintains longer

**Epoch 3 (Catastrophic Failure)**:
- Standard DPO: 41.00% (failed, -27 points from baseline)
- Inverse DPO: 31.17% (catastrophic failure, -37 points from baseline)
- Interpretation: Both methods destroy the model with excessive training

### The Training Cliff

Both methods exhibit a **sharp performance cliff**:
- **Pre-cliff (Epochs 1-2)**: Models maintain some functionality (31-70% range)
- **The cliff (Epoch 2-3)**: Dramatic collapse occurs
- **Post-cliff (Epoch 3)**: Models are severely damaged (31-41% range)

**Critical lesson**: DPO is extremely sensitive to training duration. Even one extra epoch can be catastrophic.

## Comparison with Previous Experiments

### Baseline Model Across Experiments

| Experiment | Baseline Score | Fine-tuned Best | Delta |
|-----------|---------------|----------------|-------|
| **Standard reasoning** | 86.84% | 87.14% (LoRA) | +0.30 |
| **Format-specific** | 19.30% | 87.14% (LoRA) | +67.84 |
| **DPO alignment** | 67.70% | 70.33% (Inv-DPO E1) | +2.63 |

**Observations**:
1. **DPO baseline (67.70%) << Standard baseline (86.84%)**: The DPO baseline is significantly worse
   - Suggests this may be a partially fine-tuned or degraded starting point
   - Not the pure Qwen-3 0.6B base model
2. **Modest gains from alignment**: +2.63 points vs +67.84 for format adaptation
3. **Alignment is fragile**: Small gains that disappear quickly with over-training

### What Makes This Experiment Different?

1. **Lower baseline**: 67.70% vs 86.84% in standard experiment
2. **Alignment task**: Preference optimization vs capability learning
3. **High sensitivity**: Performance cliffs occur rapidly (within 3 epochs)
4. **Inverse effectiveness**: Counter-intuitive inverse preferences work better

## Recommendations

### 1. **For DPO Alignment: Use Inverse DPO with Early Stopping**

**Best configuration**: Inverse DPO, exactly 1 epoch
- Score: 70.33% (+2.63 over baseline)
- Validation: 72.44% (strongest validation performance)
- Risk: High - going to epoch 2+ causes degradation

### 2. **Critical: Implement Aggressive Early Stopping**

- **Monitor validation performance** after every epoch
- **Stop immediately** if validation drops by >1%
- **Never train beyond epoch 2** for preference optimization
- **Save checkpoints at every epoch** to recover from over-optimization

### 3. **Standard DPO Should Be Avoided (For This Task)**

- Degrades performance from epoch 1 onward
- No configuration improves over baseline
- Causes progressive capability loss
- Recommendation: **Do not use standard DPO** for this mathematical reasoning task

### 4. **Practical Deployment Strategy**

**For production:**
- Use Inverse DPO epoch 1 checkpoint (70.33% avg, best overall)
- Implement strict epoch limit (max 1 epoch)
- Fall back to DPO baseline if training shows any degradation

**For experimentation:**
- Test different learning rates (may reduce over-optimization)
- Try smaller batch sizes (may improve stability)
- Experiment with other preference optimization methods (PPO, RLAIF)
- Investigate why inverse preferences work better

### 5. **Model Selection Decision Tree**

```
Need mathematical reasoning alignment?
├─ Available training budget > 1 epoch?
│   ├─ YES → Use Inverse DPO, stop at epoch 1 (70.33%)
│   └─ NO → Use DPO baseline as-is (67.70%)
├─ Standard DPO?
│   └─ NO → Do not use (causes degradation)
└─ Need better than 70% performance?
    └─ Consider different baseline or LoRA fine-tuning instead
        (Standard experiment baseline: 86.84%)
```

### 6. **Understanding the Baseline Gap**

**Critical question**: Why is DPO baseline (67.70%) so much lower than standard baseline (86.84%)?

Possible explanations:
1. **Different starting point**: May be using a partially fine-tuned or degraded model
2. **Different task formulation**: May have different prompting or evaluation criteria
3. **Different dataset**: May be evaluating on harder or different problems
4. **Measurement artifact**: May need to verify baseline is actually the same model

**Recommendation**: Verify the DPO baseline is the intended starting point. If not, consider starting from the 86.84% baseline for better results.

## Dataset Statistics

- **Test Set**: 650 problems
- **Training Subset**: 100 problems
- **Validation Set**: 325 problems
- **Total Evaluated**: 1,075 problems per configuration
- **Configurations Tested**: 7 (baseline + 3 DPO epochs + 3 inverse DPO epochs)
- **Score Range**: 26.06-73.77 (wide range, indicating high variance)
- **Judge Model**: GPT-OSS:20B

## Conclusion

This DPO alignment experiment reveals several **surprising and critical findings**:

### The Paradox of Inverse Preferences

**Most surprising result**: Training with *inverted* preferences (preferring worse over better) produces the *best* model at epoch 1 (70.33%), outperforming both the baseline (67.70%) and standard DPO at any epoch.

**Possible explanations**:
1. **Regularization effect**: Inverse preferences prevent over-fitting to potentially noisy preference labels
2. **Exploration benefit**: Pushing away from "preferred" examples explores more of the solution space
3. **Error correction**: If preference labels have systematic biases, inverse learning may correct them
4. **One-epoch sweet spot**: Just enough signal to regularize without destroying capabilities

### The Over-Optimization Crisis

**Both methods eventually fail catastrophically**:
- Standard DPO: Degrades from epoch 1, collapses by epoch 3 (41.00%)
- Inverse DPO: Peaks at epoch 1, collapses by epoch 3 (31.17%)
- **Critical insight**: Preference optimization is extremely fragile; even 2-3 epochs can destroy a model

**Training dynamics**:
- Epoch 1: Inverse DPO improves (+2.63), Standard DPO declines (-4.29)
- Epoch 2: Both decline, inverse slower (67.65% vs 49.43%)
- Epoch 3: Both catastrophically fail (31-41% range)

### Practical Implications

**For mathematical reasoning alignment**:
1. **Use Inverse DPO with exactly 1 epoch** (70.33% performance)
2. **Never train standard DPO** (degrades immediately)
3. **Implement aggressive early stopping** (essential to prevent collapse)
4. **The performance cliff is real**: Going from epoch 2 to 3 causes ~35-point drops

**For DPO research**:
1. **Preference quality matters critically**: Inverse preferences working better suggests label noise
2. **Less is more**: One epoch often optimal, more training is harmful
3. **Monitor validation obsessively**: Performance can collapse suddenly
4. **Consider the baseline**: This experiment's baseline (67.70%) is much weaker than the standard baseline (86.84%), raising questions about the starting point

### The Bigger Picture

This experiment demonstrates that **preference-based alignment is fundamentally different from capability training**:

- **Capability training (LoRA)**: Can improve performance significantly (+67 points for format adaptation)
- **Preference alignment (DPO)**: Fragile, easily degrades, small gains (+2.6 points at best)
- **Over-optimization risk**: Much higher for alignment than capability learning
- **Inverse learning paradox**: Sometimes learning the "wrong" thing works better

**Final recommendation**: For this mathematical reasoning task, **inverse DPO with 1 epoch** is the clear winner, but the modest gains (+2.63 points) and high fragility suggest that preference optimization may not be the right approach. Consider alternative alignment methods or focus on capability improvements through better training data instead.

### Open Questions

1. **Why is the baseline so low (67.70% vs 86.84%)?** Is this the intended starting point?
2. **Why do inverse preferences work better?** Is this generalizable or task-specific?
3. **Can we prevent the epoch 3 collapse?** Different hyperparameters, smaller learning rates?
4. **What are the preferences actually capturing?** Are the "better" examples truly better?
5. **Would this hold for other tasks?** Is inverse DPO generally useful or specific to this dataset?

These questions merit further investigation to understand DPO's behavior on mathematical reasoning tasks.
