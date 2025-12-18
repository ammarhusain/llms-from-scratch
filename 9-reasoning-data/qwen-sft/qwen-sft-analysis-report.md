# Qwen 0.6B Reasoning Analysis Report

## Overview
This report analyzes the performance of three Qwen 0.6B model variants on reasoning tasks:

1. **qwen-3-0.6B** - Base model (no fine-tuning)
2. **qwen-3-0.6B-sft-reason_e1** - Fine-tuned on reasoning data (1 epoch)
3. **qwen-3-0.6B-sft-reason-sm_e3** - Fine-tuned on small reasoning dataset (3 epochs)

## Performance Summary

### Overall Accuracy Comparison

| Model | Test Accuracy | Validation Accuracy | Train_100 Accuracy |
|-------|---------------|-------------------|-------------------|
| Base Model | **0.0%** | **0.0%** | **0.0%** |
| SFT Reason E1 | **76.0%** | **86.0%** | **80.0%** |
| SFT Reason SM E3 | **78.0%** | **84.0%** | **82.0%** |

### Key Findings

#### 1. Base Model Performance
- **Complete Failure**: 0% accuracy across all sections
- **Format Issues**: Only 20% proper format adherence on test set
- **No Reasoning**: 0 instances of proper reasoning structure
- **Low Rewards**: Average reward ~10-11 points (very poor)

#### 2. Fine-Tuned Model Performance
Both fine-tuned models show dramatic improvements:

**SFT Reason E1 (1 epoch):**
- Test: 76% accuracy, 100% proper format, 100% reasoning
- Validation: 86% accuracy (best validation performance)
- Average reward: 88-93 points

**SFT Reason SM E3 (3 epochs):**
- Test: 78% accuracy (best test performance)
- Validation: 84% accuracy
- Train_100: 82% accuracy (best train performance)
- Average reward: 90-92 points

## Detailed Analysis

### Format Adherence
- **Base Model**: Fails to follow `<think>...</think>` format consistently
- **Fine-tuned Models**: Perfect 100% format adherence across all sections

### Reasoning Quality
- **Base Model**: No structured reasoning detected
- **Fine-tuned Models**: 100% of responses include proper reasoning steps

### Reward Scores (Quality Metrics)
- **Base Model**: 9.6-11.3 average reward (very low quality)
- **SFT E1**: 88.9-93.2 average reward (high quality)
- **SFT SM E3**: 90.3-92.8 average reward (highest quality)

## Section-wise Performance Comparison

### Test Section (100 entries)
```
Base:     0% accuracy,  20% format,   0% reasoning,  10.98 reward
SFT E1:  76% accuracy, 100% format, 100% reasoning,  88.91 reward
SFT SM: 78% accuracy, 100% format, 100% reasoning,  90.30 reward
```

### Validation Section (50 entries)
```
Base:     0% accuracy,  16% format,   0% reasoning,  11.25 reward
SFT E1:  86% accuracy, 100% format, 100% reasoning,  93.25 reward
SFT SM:  84% accuracy, 100% format, 100% reasoning,  92.77 reward
```

### Train_100 Section (50 entries)
```
Base:     0% accuracy,  14% format,   0% reasoning,   9.57 reward
SFT E1:  80% accuracy, 100% format, 100% reasoning,  90.62 reward
SFT SM:  82% accuracy, 100% format, 100% reasoning,  91.82 reward
```

## Model Comparison

### Training Effectiveness
1. **Dramatic Improvement**: Fine-tuning transforms a completely non-functional model into a highly capable reasoning system
2. **Format Learning**: Perfect format adherence achieved through SFT
3. **Reasoning Structure**: Models learn to properly decompose problems into steps

### Epoch vs Performance
- **1 Epoch (E1)**: Already achieves excellent performance (76-86% accuracy)
- **3 Epochs (SM E3)**: Marginal improvement (78-84% accuracy)
- **Diminishing Returns**: Additional training shows small gains

### Generalization
- **Validation > Test**: Both models perform slightly better on validation data
- **Consistent Performance**: Similar accuracy across different data splits
- **No Overfitting**: Train_100 performance aligns with test/validation

## Recommendations

### 1. Fine-tuning is Essential
The base model is completely unusable for reasoning tasks. Fine-tuning on reasoning data is absolutely necessary.

### 2. Optimal Training Duration
1 epoch appears sufficient for most gains. Additional epochs provide minimal improvement.

### 3. Dataset Size Impact
The "small" dataset (SM) with more epochs (3) slightly outperforms the larger dataset with fewer epochs (1).

### 4. Quality Metrics
Both accuracy and reward scores show strong correlation, indicating consistent model improvements.

## Technical Observations

### Response Quality Examples
**Base Model Response (Incomplete, No Format):**
```
<think>
Okay, let's see. I need to solve 34 plus 29 minus 8 minus 16. Hmm, let me start by adding the first two numbers, 34 and 29. Let me do that. 34 plus 29... Well, 30 plus 20 is 50, and then 4 plus 9 is 13, so total is 50 + 13 = 63. So far, the sum is 63.

Now I have to subtract 8 and then subtract 16. So after adding 34 and 29, which gives me 63, I need to subtract 8 first. 63 minus 8... Let me think. 60 minus 8 is 52, and then 3 minus 0 is 3, so total is 55. Wait, no, wait. Wait,
```

**Fine-tuned Model Response (Perfect Format):**
```
<think> Step 1: 34 + 29 = 63
Step 2: 63 - 8 = 55
Step 3: 55 - 16 = 39 </think>
### Final: 39
```

## Conclusion

The results demonstrate the critical importance of supervised fine-tuning for reasoning tasks. The base Qwen 0.6B model, while capable of generating text, completely fails at structured reasoning without specific training. However, even minimal fine-tuning (1 epoch) transforms it into a highly capable reasoning system with:

- **76-86% accuracy** on reasoning problems
- **Perfect format adherence**
- **Structured thinking** with proper step decomposition
- **High-quality responses** with 88-93 reward scores

The small additional improvement from extended training suggests that reasoning capabilities can be acquired efficiently with focused fine-tuning data.