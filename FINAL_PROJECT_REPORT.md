# MalCL: Malware Classification Using Continual Learning and GAN-Based Replay

## 1. Abstract

MalCL investigates malware-family classification using a Convolutional Neural Network (CNN) and the use of Generative Adversarial Networks (GANs) for replay in a continual-learning setting. The objective is to study whether generated samples from previously learned malware families can help a classifier learn newly introduced families while retaining its earlier knowledge.

The project uses the EMBER 2018 dataset and evaluates an initial learning stage involving 27 malware families, followed by an incremental learning task involving five additional families. A no-replay approach is compared with a GAN-replay approach.

The initial CNN achieved a validation accuracy of 70.69% and a macro F1-score of 67.74%. After incremental learning, both approaches experienced severe forgetting of the original families. GAN replay produced a modest improvement in overall macro F1-score, from 5.50% to 6.39%, but did not prevent forgetting.

## 2. Introduction

Malware classification is an important cybersecurity task. Machine-learning models can classify malware samples into different families based on extracted features.

However, malware families evolve, and new families may appear after a classifier has already been trained. Retraining a model using all historical data can be expensive or impractical.

Continual learning addresses this problem by allowing a model to learn new classes over time. A major challenge is catastrophic forgetting, where learning new classes reduces performance on previously learned classes.

This project investigates GAN-based generative replay as a possible approach to retaining knowledge of previously learned malware families.

## 3. Objectives

1. Develop a CNN-based malware-family classifier.
2. Train the initial classifier on 27 malware families.
3. Introduce additional malware families incrementally.
4. Measure catastrophic forgetting without replay.
5. Train a GAN using only the initial malware families.
6. Generate synthetic samples for replay.
7. Compare incremental learning with and without GAN replay.
8. Analyse the limitations of the replay strategy.

## 4. Dataset and preprocessing

The project uses the EMBER 2018 malware dataset.

The feature extraction pipeline uses the EMBER PE feature extractor with feature version 2.

- Number of extracted features: 2,381.
- Number of malware families considered: 57.
- Training samples: 56,849.
- Original train-validation split: stratified, with random state 42.
- Original test set: held out from the continual-learning experiments.

For continual learning, the training data was divided into an initial group and six incremental groups.

A separate StandardScaler was fitted using only the initial 27-family training data. The same scaler was then used to transform subsequent training and validation samples. This avoids using future-task data to fit the preprocessing scaler.

## 5. Model architecture

### 5.1 Convolutional Neural Network

The malware classifier uses a one-dimensional CNN.

The architecture contains:

1. Input layer with 2,381 features.
2. First Conv1D layer with 32 filters and kernel size 5.
3. Batch normalization, ReLU activation and max pooling.
4. Second Conv1D layer with 64 filters and kernel size 5.
5. Batch normalization, ReLU activation and max pooling.
6. Third Conv1D layer with 128 filters and kernel size 3.
7. Batch normalization and ReLU activation.
8. Adaptive average pooling.
9. Flattening layer.
10. Fully connected layer with 128 neurons.
11. ReLU activation and dropout of 0.3.
12. Output layer with 57 class logits.

The network accepts input in the shape (batch size, 1, 2381).

### 5.2 Generative Adversarial Network

A GAN consists of two neural networks:

- Generator: produces synthetic feature vectors.
- Discriminator: distinguishes real feature vectors from generated feature vectors.

The project uses a Wasserstein GAN with gradient penalty (WGAN-GP) for the initial-family generator.

The initial GAN was trained using samples from the initial 27 malware families only. This prevents the generator from accessing future incremental-task families during this experiment.

## 6. Continual-learning design

The experiment begins with 27 initial malware families.

The remaining 30 families are arranged into six incremental tasks, each containing five families.

The first incremental task introduces five new families:

- kovter
- vittalia
- icloader
- razy
- downloadguide

The initial CNN is trained on the first 27 families. Task 1 then introduces 4,000 real training samples from the five new families.

Three experimental stages are compared:

### 6.1 Initial CNN

The classifier is trained on the initial 27 families. This model provides the starting point for incremental learning.

### 6.2 Task 1 without replay

The classifier starts from the initial CNN checkpoint and is trained using only the 4,000 real samples from the five new families.

No samples from the initial families are included during this incremental training stage.

### 6.3 Task 1 with GAN replay

The classifier again starts from the same initial CNN checkpoint.

The initial-only GAN generates 20 synthetic samples for each of the 27 previously learned families:

27 × 20 = 540 synthetic replay samples.

These 540 generated samples are combined with the 4,000 real samples from Task 1, giving 4,540 training samples.

The resulting classifier is evaluated on validation samples from the 32 families seen so far.

## 7. Experimental results

### 7.1 Initial CNN

| Metric | Result |
|---|---:|
| Validation accuracy | 70.69% |
| Validation macro F1-score | 67.74% |

### 7.2 Incremental learning comparison

| Experiment | Overall accuracy | Overall macro F1 | Old-family macro F1 | New-family macro F1 |
|---|---:|---:|---:|---:|
| Initial CNN (27 families) | 70.69% | 67.74% | 67.74% | N/A |
| Task 1 - No Replay | 11.28% | 5.50% | 0.00% | 66.73% |
| Task 1 - GAN Replay | 12.90% | 6.39% | 0.00% | 81.80% |

### 7.3 GAN quality assessment

The initial-only GAN generated 2,700 samples for evaluation.

| Evaluation metric | Result |
|---|---:|
| CNN accuracy on generated samples | 22.48% |
| CNN macro F1 on generated samples | 16.17% |
| Mean absolute feature-mean difference | 0.0359 |
| Mean absolute feature-standard-deviation difference | 0.3682 |
| Diversity ratio | 0.6611 |

The CNN proxy results indicate limited label fidelity. The generated feature distributions also differ from the real validation distributions. These measurements provide preliminary quality indicators, not definitive proof of sample realism.

## 8. Results and discussion

The initial CNN achieved a validation macro F1-score of 67.74% on the initial 27 malware families.

After learning Task 1 without replay, the classifier achieved an overall macro F1-score of 5.50%. Its old-family macro F1-score fell to zero, demonstrating severe catastrophic forgetting.

GAN replay increased the overall macro F1-score to 6.39% and the new-family macro F1-score to 81.80%.

However, the old-family macro F1-score remained zero. Therefore, the tested GAN replay strategy did not successfully preserve the classifier's earlier knowledge.

The improvement in overall macro F1-score was 0.89 percentage points compared with no replay.

These findings suggest that replay sample quality, replay quantity and the incremental training strategy need further improvement.

## 9. Limitations

1. Only the first incremental task has been evaluated using the no-replay and GAN-replay approaches.
2. Tasks 2 to 6 have not yet been experimentally evaluated.
3. The GAN-generated samples show limited CNN label fidelity.
4. The replay experiment did not preserve old-family performance.
5. Only one continual-learning task order was evaluated.
6. The five GAN evaluation seeds represent different generation-noise seeds, not independent GAN training runs.
7. Results reported here are validation results. The held-out test set has not been used for these continual-learning comparisons.

## 10. Future work

1. Improve GAN training and synthetic sample quality.
2. Investigate class-conditional generation and better class balancing.
3. Evaluate different replay quantities and sampling strategies.
4. Explore knowledge-distillation and regularization methods to reduce forgetting.
5. Evaluate all six incremental tasks.
6. Test multiple task orders and independent training runs.
7. Perform final evaluation on the untouched held-out test set.

## 11. Conclusion

This project investigates CNN-based malware classification and GAN-based generative replay for continual learning.

The initial CNN achieved a validation accuracy of 70.69% and macro F1-score of 67.74% on 27 malware families.

The first incremental-learning experiment demonstrated severe catastrophic forgetting when the classifier learned five new families without access to old samples.

GAN replay produced a modest improvement in overall and new-family macro F1-scores. However, it did not retain performance on previously learned families.

The results establish a preliminary experimental baseline for studying GAN-based replay in malware continual learning. Further work is required to improve synthetic sample quality and develop more effective replay strategies.

## 12. Project implementation status

| Component | Status |
|---|---|
| EMBER feature preprocessing | Completed |
| Initial 27-family CNN | Completed |
| Initial-only 27-family GAN | Completed |
| Task 1 without replay | Completed |
| Task 1 with GAN replay | Completed |
| GAN quality assessment | Completed |
| Task 1 comparison report | Completed |
| Incremental Tasks 2–6 | Pending |
| Final held-out test evaluation | Pending |
