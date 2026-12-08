import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "continual_learning" / "config"

with open(DATA_DIR / "family_mapping.json") as f:
    family_mapping = json.load(f)

with open(DATA_DIR / "selected_families.txt") as f:
    selected_families = [line.strip() for line in f if line.strip()]

initial_families = [
    "chapak", "gamarue", "istartsurf", "sivis", "upatre",
    "gandcrab", "cerber", "swisyn", "nanocore", "filetour",
    "emotet", "linkury", "qhost", "tiggre", "autoit",
    "gepys", "vtflooder", "wannacry", "ursu", "zbot",
    "installcore", "high", "virut", "lethic", "vobfus",
    "virlock", "xtrat"
]

incremental_tasks = [
    ["kovter", "vittalia", "icloader", "razy", "downloadguide"],
    ["triusor", "ursnif", "flystudio", "zpevdo", "dotdo"],
    ["ribaj", "wapomi", "wabot", "unruy", "zusy"],
    ["prepscram", "tinba", "ramnit", "gamehack", "agen"],
    ["fareit", "spigot", "adposhel", "startsurf", "dealply"],
    ["bladabindi", "moderate", "installmonster", "sality", "delf"]
]

all_task_families = initial_families + [
    family for task in incremental_tasks for family in task
]

# Validate the task configuration.
assert len(initial_families) == 27
assert all(len(task) == 5 for task in incremental_tasks)
assert len(all_task_families) == 57
assert len(set(all_task_families)) == 57

missing = set(selected_families) - set(all_task_families)
extra = set(all_task_families) - set(selected_families)

if missing or extra:
    raise ValueError(f"Family mismatch. Missing: {missing}, Extra: {extra}")

if set(family_mapping) != set(selected_families):
    raise ValueError("Family mapping and selected family list do not match.")

tasks = [
    {
        "task_id": 0,
        "task_name": "initial_training",
        "families": initial_families,
        "class_ids": [family_mapping[name] for name in initial_families]
    }
]

for i, families in enumerate(incremental_tasks, start=1):
    tasks.append({
        "task_id": i,
        "task_name": f"task_{i}",
        "families": families,
        "class_ids": [family_mapping[name] for name in families]
    })

config = {
    "experiment": "MalCL",
    "number_of_families": 57,
    "number_of_tasks": 7,
    "initial_family_count": 27,
    "families_per_incremental_task": 5,
    "task_order_type": "fixed",
    "family_mapping": family_mapping,
    "tasks": tasks
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "task_config.json"

with open(output_file, "w") as f:
    json.dump(config, f, indent=4)

print("\nTASK CONFIGURATION CREATED")
print("==========================")

for task in tasks:
    print(
        f"\n{task['task_name']}: "
        f"{len(task['families'])} families"
    )
    print(", ".join(task["families"]))

print("\nTotal families:", len(all_task_families))
print("Total tasks:", len(tasks))
print("Unique families:", len(set(all_task_families)))
print("\nSaved to:", output_file)
print("\nValidation successful!")
