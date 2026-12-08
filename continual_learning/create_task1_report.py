import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CL = ROOT / "continual_learning"
RESULTS = CL / "results"
OUT = RESULTS / "final_task1_comparison"
OUT.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with open(path) as f:
        return json.load(f)

def best_epoch(path):
    history = load_json(path)
    return max(history, key=lambda x: x["overall_macro_f1"])

no_replay = best_epoch(RESULTS / "task1_no_replay_history.json")
gan_replay = best_epoch(RESULTS / "gan_replay" / "task1_gan_replay_history.json")
gan_eval = load_json(RESULTS / "gan_initial_27" / "evaluation_summary.json")

rows = [
    {
        "Experiment": "Initial CNN (27 families)",
        "Overall Accuracy": 0.7069,
        "Overall Macro F1": 0.6774,
        "Old Family Macro F1": 0.6774,
        "New Family Macro F1": None
    },
    {
        "Experiment": "Task 1 - No Replay",
        "Overall Accuracy": no_replay["overall_accuracy"],
        "Overall Macro F1": no_replay["overall_macro_f1"],
        "Old Family Macro F1": no_replay["old_macro_f1"],
        "New Family Macro F1": no_replay["new_macro_f1"]
    },
    {
        "Experiment": "Task 1 - GAN Replay",
        "Overall Accuracy": gan_replay["overall_accuracy"],
        "Overall Macro F1": gan_replay["overall_macro_f1"],
        "Old Family Macro F1": gan_replay["old_macro_f1"],
        "New Family Macro F1": gan_replay["new_macro_f1"]
    }
]

df = pd.DataFrame(rows)
df.to_csv(OUT / "task1_comparison.csv", index=False)

# Plot the macro F1 comparison.
plot_df = df.set_index("Experiment")[
    ["Overall Macro F1", "Old Family Macro F1", "New Family Macro F1"]
]
ax = (plot_df * 100).plot(kind="bar", figsize=(10, 6))
ax.set_ylabel("Macro F1 (%)")
ax.set_title("Task 1 Continual Learning: No Replay vs GAN Replay")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=15)
ax.legend(title="Metric")
plt.tight_layout()
plt.savefig(OUT / "task1_macro_f1_comparison.png", dpi=300)
plt.close()

report = f"""# MalCL Project — Task 1 Experimental Results

## Experimental setup

- Initial learning stage: 27 malware families.
- Incremental Task 1: 5 additional malware families.
- Total families after Task 1: 32.
- Training data for Task 1: 4,000 real samples from the five new families.
- No-replay experiment: trained without old-family samples.
- GAN-replay experiment: added 540 generated samples (20 per initial family).
- Evaluation: validation data only. The held-out test set has not been used here.

## Results

{df.to_markdown(index=False, floatfmt=".4f")}

## GAN quality assessment

The initial-only GAN generated 2,700 samples.

- CNN accuracy on generated samples: {gan_eval['generated_sample_metrics']['accuracy']:.4f}
- CNN macro F1 on generated samples: {gan_eval['generated_sample_metrics']['macro_f1']:.4f}
- Mean absolute feature-mean difference: {gan_eval['distribution_metrics']['mean_absolute_feature_mean_difference']:.4f}
- Mean absolute feature-standard-deviation difference: {gan_eval['distribution_metrics']['mean_absolute_feature_std_difference']:.4f}
- Diversity ratio: {gan_eval['distribution_metrics']['diversity_ratio']:.4f}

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
"""

(OUT / "task1_experimental_report.md").write_text(report)

print("\n========== TASK 1 REPORT CREATED ==========")
print(df.to_string(index=False))
print("\nFiles saved in:", OUT)
print("1. task1_comparison.csv")
print("2. task1_macro_f1_comparison.png")
print("3. task1_experimental_report.md")
