import json
import pandas as pd
from pathlib import Path

dataDir = Path("./Synthetic Data")
outputDir = Path("output")
outputDir.mkdir(exist_ok=True)

files = {
    "train_empty_room.jsonl": "empty",
    "train_sitting_still.jsonl": "sitting_still",
    "train_walking.jsonl": "walking",
    "train_active.jsonl": "active"
}

records = []

for fileName, label in files.items():
    filePath = dataDir / fileName

    print(f"Processing {fileName}...")

    with open(filePath, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            frame = json.loads(line)

            row = {
                "label": label,
                "timestamp": frame.get("timestamp"),
                "source": frame.get("source"),
                "tick": frame.get("tick"),
                "estimated_persons": frame.get("estimated_persons")
            }

            # Extract numerical features
            features = frame.get("features", {})
            for key, value in features.items():
                row[f"feature_{key}"] = value

            # Extract RuView classification
            classification = frame.get("classification", {})
            for key, value in classification.items():
                row[f"classification_{key}"] = value

            # Extract node information
            nodes = frame.get("nodes", [])

            for nodeIndex, node in enumerate(nodes):
                prefix = f"node_{nodeIndex}"

                row[f"{prefix}_id"] = node.get("node_id")
                row[f"{prefix}_rssi_dbm"] = node.get("rssi_dbm")
                row[f"{prefix}_subcarrier_count"] = node.get("subcarrier_count")

                position = node.get("position", [])
                for i, value in enumerate(position):
                    row[f"{prefix}_position_{i}"] = value

                amplitudes = node.get("amplitude", [])
                for i, value in enumerate(amplitudes):
                    row[f"{prefix}_amplitude_{i}"] = value

            # Extract signal field
            signalField = frame.get("signal_field", {})

            gridSize = signalField.get("grid_size", [])
            for i, value in enumerate(gridSize):
                row[f"signal_grid_size_{i}"] = value

            signalValues = signalField.get("values", [])
            for i, value in enumerate(signalValues):
                row[f"signal_value_{i}"] = value

            # Extract person information
            persons = frame.get("persons", [])

            row["person_count"] = len(persons)

            for personIndex, person in enumerate(persons):
                prefix = f"person_{personIndex}"

                row[f"{prefix}_id"] = person.get("id")
                row[f"{prefix}_confidence"] = person.get("confidence")
                row[f"{prefix}_zone"] = person.get("zone")
                row[f"{prefix}_motion_score"] = person.get("motion_score")

                bbox = person.get("bbox", {})
                for key, value in bbox.items():
                    row[f"{prefix}_bbox_{key}"] = value

                position = person.get("position", [])
                for i, value in enumerate(position):
                    row[f"{prefix}_position_{i}"] = value

                # Extract body keypoints
                keypoints = person.get("keypoints", [])

                for keypoint in keypoints:
                    keypointName = keypoint.get("name")

                    for coordinate in ["x", "y", "z", "confidence"]:
                        value = keypoint.get(coordinate)
                        row[f"{prefix}_{keypointName}_{coordinate}"] = value

            records.append(row)

    print(f"Finished {fileName}")

# Create combined DataFrame
df = pd.DataFrame(records)

# Export
outputPath = outputDir / "ruview_dataset.csv"
df.to_csv(outputPath, index=False)

print("\nConversion completed!")
print(f"Dataset shape: {df.shape}")
print(f"Output: {outputPath}")
print("\nClass distribution:")
print(df["label"].value_counts())