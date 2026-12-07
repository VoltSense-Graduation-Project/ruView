# RuView – Wi-Fi Human Activity Recognition

RuView is a graduation project exploring **Wi-Fi-based human activity recognition** using Channel State Information (CSI).

The goal is to investigate how changes in Wi-Fi signals caused by human movement can be collected, processed, and used to recognize different activities without cameras or wearable devices.

## Project Overview

The project uses the RuView framework to collect and process Wi-Fi sensing data.

Our workflow consists of:

1. Collecting Wi-Fi sensing data.
2. Recording and labeling different human activities.
3. Converting the collected data into structured datasets.
4. Exploring machine learning techniques for activity recognition.
5. Moving from simulated data to real-world measurements using an ESP32-S3.

## Current Progress

- Set up RuView using Docker.
- Explored the sensing API and recording functionality.
- Collected synthetic data for four classes:
  - Empty Room
  - Sitting Still
  - Walking
  - Active Movement
- Converted the recorded JSONL data into CSV for further analysis.

**Note:** The current dataset contains simulated measurements. Real-world data collection using ESP32-S3 hardware is a planned next step.

## Repository Structure

```text
ruView/
├── Scripts/          # Data processing scripts
├── Synthetic Data/   # Collected synthetic recordings
├── output/           # Processed datasets and outputs
└── README.md
```

## Technology Stack

- Python
- Pandas
- Docker
- RuView
- ESP32-S3 (planned hardware integration)
- Machine Learning

## Future Work

- Integrate ESP32-S3 hardware for real Wi-Fi CSI collection.
- Record real human activities and assign labels.
- Build a real-world dataset.
- Perform exploratory data analysis and feature engineering.
- Train and evaluate machine learning models.

## Goal

Build a system that can recognize human activities through Wi-Fi signal changes, without relying on cameras or wearable sensors.
