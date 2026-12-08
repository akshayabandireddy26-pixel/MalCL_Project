# MalCL Project — Task 1 Experimental Results

## Experimental setup

- Initial learning stage: 27 malware families.
- Incremental Task 1: 5 additional malware families.
- Total families after Task 1: 32.
- Training data for Task 1: 4,000 real samples from the five new families.
- No-replay experiment: trained without old-family samples.
- GAN-replay experiment: added 540 generated samples (20 per initial family).
- Evaluation: validation data only. The held-out test set has not been used here.

## Results

| Experiment                |   Overall Accuracy |   Overall Macro F1 |   Old Family Macro F1 |   New Family Macro F1 |
|:--------------------------|-------------------:|-------------------:|----------------------:|----------------------:|
| Initial CNN (27 families) |             0.7069 |             0.6774 |                0.6774 |              nan      |
| Task 1 - No Replay        |             0.1128 |             0.0550 |                0.0000 |                0.6673 |
| Task 1 - GAN Replay       |             0.1290 |             0.0639 |                0.0000 |                0.8180 |

## GAN quality assessment

The initial-only GAN generated 2,700 samples.

- CNN accuracy on generated samples: 0.2248
- CNN macro F1 on generated samples: 0.1617
- Mean absolute feature-mean difference: 0.0359
- Mean absolute feature-standard-deviation difference: 0.3682
- Diversity ratio: 0.6611

## Interpretation

The Task 1 GAN-replay experiment achieved a higher overall macro F1 than the no-replay experiment. It also achieved a higher macro F1 on the five newly introduced families.

However, both experiments recorded zero old-family accuracy and zero old-family macro F1 at their selected best epochs. Therefore, this replay configuration did not prevent catastrophic forgetting.

The GAN-generated samples also showed limited CNN label fidelity. The replay result should consequently be treated as a preliminary experiment, not evidence that GAN replay has solved catastrophic forgetting.

## Limitations

1. Only the first incremental task has been evaluated with no replay and GAN replay.
2. GAN-generated sample quality remains limited.
3. The experiments use one continual-learning task order.
4. The five GAN evaluation seeds vary generation noise, not independent GAN training runs.
5. Final held-out test evaluation remains pending.

## Conclusion

The experiments demonstrate severe catastrophic forgetting when new malware families are learned without retaining old training data. The small GAN-replay experiment produced a modest improvement in overall and new-family macro F1, but did not preserve performance on previously learned families. Further improvement in replay quality and replay strategy is required.
