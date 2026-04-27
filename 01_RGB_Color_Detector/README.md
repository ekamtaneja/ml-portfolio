# RGB Color Detector

An end-to-end embedded machine learning project that classifies the color of a surface by analyzing how it reflects red, green, and blue light.

## How it works

A small rig built around an Arduino contains a red LED, a green LED, a blue LED, and a photoresistor. To take a reading, the Arduino blinks each LED in turn while the photoresistor records how much of that color was reflected back from the object placed in front of it. Each measurement is a 4-tuple — the response under red light, under green light, under blue light, and under all three lit together.

The Python host on the laptop drives the data pipeline. It opens a serial connection to the board, performs a handshake to confirm the link is live, then requests measurements one at a time. For each of 11 target colors, 100 readings are captured and labelled, producing a small but clean dataset of 1,100 rows.

That dataset is then used to train two scikit-learn classifiers — a Support Vector Machine and a Multi-Layer Perceptron — both wrapped in a pipeline that standardizes the features before fitting. The trained model can then identify the color of an unseen surface from a single live reading.

## Files

| File | Purpose |
|---|---|
| `data_collection.py` | Drives the Arduino over serial, walks through 11 colors collecting 100 samples each, and writes the labelled dataset to `df_color.csv` |
| `arduino_test.py` | Minimal sanity-check script that opens the serial port, performs the handshake, and prints 100 raw measurements |
| `train.py` | Loads the dataset, trains an SVM and an MLP inside a `StandardScaler` pipeline, and reports train/test accuracy, a confusion matrix, and a classification report |
| `df_color.csv` | The collected dataset — 1,100 rows × (R, G, B, RGB, label index, color name) |

## Classes

Blue, Purple, Pink, Green, Yellow, Red, Brown, Orange, White, Gray, Black — 11 classes total.

## Hardware protocol

The host and the Arduino communicate over a 115200-baud serial link using a tiny one-byte command protocol:

- `0` — handshake (host asks the board to identify itself)
- `1` — measure (host requests a single 4-tuple reading)

The Arduino responds with a comma-separated `R,G,B,RGB\n` line per measurement.

## Why this project

Most introductory machine learning projects use a dataset that someone else collected. This one does not — the dataset, the labels, the sensor calibration, and the training pipeline are all part of the project. It demonstrates the full loop: define the problem, build the hardware, design the protocol, gather the data, train the model, and evaluate it.
