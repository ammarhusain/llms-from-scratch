# Generic Reasoning Dataset Analysis

Based on the parsed results from the generic-reasoning dataset, I'll create a comprehensive analysis section to add to your PPO Analysis Report.

## Baseline Performance (SFT Model) - Generic Reasoning Dataset

### Test Set
- **Accuracy**: 0.770 (77/100)
- **Reasoning Rate**: 1.000
- **Format Compliance**: 1.000
- **Average Reward**: 0.951

### Validation Set
- **Accuracy**: 0.880 (44/50)
- **Reasoning Rate**: 1.000
- **Format Compliance**: 1.000
- **Average Reward**: 0.964

## Learning Rate Comparison - Generic Reasoning Dataset

### Test Set Results

#### Learning Rate 1e-5

| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |
|-------|----------|-----------|--------|------------|------------|------------|
| 1     | 0.000    | 0.000     | 0.100  | 0.106      | 0.036      | 0.280      |
| 2     | 0.000    | 0.000     | 0.000  | 0.123      | 0.041      | 0.267      |
| 5     | 0.000    | 0.000     | 0.000  | 0.207      | 0.071      | 0.286      |
| 10    | 0.000    | 0.000     | 0.000  | 0.198      | 0.078      | 0.276      |
| 13    | 0.000    | 0.000     | 0.000  | 0.206      | 0.097      | 0.281      |

#### Learning Rate 1e-6

| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |
|-------|----------|-----------|--------|------------|------------|------------|
| 1     | 0.000    | 0.000     | 0.100  | 0.094      | 0.025      | 0.276      |
| 2     | 0.000    | 0.000     | 0.110  | 0.100      | 0.032      | 0.267      |
| 3     | 0.000    | 0.000     | 0.210  | 0.112      | 0.037      | 0.280      |
| 5     | 0.000    | 0.000     | 0.270  | 0.124      | 0.040      | 0.281      |
| 10    | 0.000    | 0.000     | 0.410  | 0.151      | 0.032      | 0.295      |
| 15    | 0.000    | 0.000     | 0.490  | 0.166      | 0.038      | 0.298      |
| 20    | 0.000    | 0.000     | 0.500  | 0.168      | 0.041      | 0.295      |

### Validation Set Results

#### Learning Rate 1e-5

| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |
|-------|----------|-----------|--------|------------|------------|------------|
| 1     | 0.000    | 0.000     | 0.100  | 0.119      | 0.046      | 0.292      |
| 2     | 0.000    | 0.000     | 0.000  | 0.131      | 0.035      | 0.266      |
| 5     | 0.000    | 0.000     | 0.000  | 0.210      | 0.088      | 0.285      |
| 10    | 0.000    | 0.000     | 0.000  | 0.199      | 0.100      | 0.276      |
| 13    | 0.000    | 0.000     | 0.000  | 0.204      | 0.138      | 0.277      |

#### Learning Rate 1e-6

| Epoch | Accuracy | Reasoning | Format | Avg Reward | Min Reward | Max Reward |
|-------|----------|-----------|--------|------------|------------|------------|
| 1     | 0.000    | 0.000     | 0.180  | 0.109      | 0.034      | 0.286      |
| 2     | 0.000    | 0.000     | 0.140  | 0.112      | 0.043      | 0.259      |
| 3     | 0.000    | 0.000     | 0.200  | 0.120      | 0.038      | 0.291      |
| 5     | 0.000    | 0.000     | 0.280  | 0.129      | 0.048      | 0.280      |
| 10    | 0.020    | 0.000     | 0.380  | 0.158      | 0.041      | 0.290      |
| 15    | 0.000    | 0.000     | 0.540  | 0.169      | 0.042      | 0.306      |
| 20    | 0.000    | 0.000     | 0.460  | 0.163      | 0.041      | 0.297      |

## Key Findings - Generic Reasoning Dataset

### Comparison with Arithmetic Reasoning Dataset

1. **Baseline Performance Contrast**:
   - Generic Reasoning: 77% accuracy (test), 88% (validation)
   - Arithmetic Reasoning: 62% accuracy (both test and validation)
   - The generic reasoning dataset appears more challenging for the baseline model

2. **PPO Training Impact**:
   - Similar complete collapse pattern in both datasets
   - All PPO-trained models show 0% accuracy on generic reasoning
   - Format compliance shows slight improvement with 1e-6 learning rate

3. **Learning Rate Comparison**:
   - **1e-6 learning rate** shows better format compliance retention (up to 50% vs 0% for 1e-5)
   - **1e-5 learning rate** shows complete format collapse after epoch 1
   - Reward progression follows similar patterns to arithmetic reasoning

### Notable Observations

1. **Format Compliance**:
   - 1e-6 learning rate maintains some format compliance (up to 54% on validation at epoch 15)
   - 1e-5 learning rate loses all format compliance after epoch 1

2. **Reward Distribution**:
   - Similar reward ranges to arithmetic dataset (0.025-0.306)
   - Gradual reward improvement with training epochs
   - Peak rewards around epochs 15-20 for 1e-6

3. **Validation vs Test Performance**:
   - Validation set shows slightly better format compliance
   - Single instance of non-zero accuracy (2%) at epoch 10 with 1e-6
   - Similar reward patterns between test and validation

## Dataset Comparison Summary

| Metric | Arithmetic (Baseline) | Generic (Baseline) | PPO Impact |
|--------|----------------------|-------------------|------------|
| Test Accuracy | 62% | 77% | Complete collapse in both |
| Validation Accuracy | 62% | 88% | Complete collapse in both |
| Format Compliance | 100% | 100% | Severe degradation in both |
| Reasoning Rate | 100% | 100% | Complete loss in both |

The generic reasoning dataset results confirm the systematic issues observed in the arithmetic reasoning experiments, with PPO training causing similar catastrophic degradation across both datasets.