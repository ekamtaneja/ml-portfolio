# Machine Learning Portfolio

A collection of machine learning projects and coursework completed during a machine learning program in Mexico, plus a hardware-meets-ML capstone project built independently.

The work spans Python fundamentals, classical machine learning, deep learning, reinforcement learning, and an end-to-end embedded ML project that collects sensor data from an Arduino and trains a model to classify colors in real time.

---

## Headline project

### [01 — RGB Color Detector](01_RGB_Color_Detector/)
An end-to-end embedded machine learning project. An Arduino cycles red, green, and blue LEDs over a target object while a photoresistor measures reflected light. The Python host establishes a serial handshake with the board, collects 100 readings per color across 11 colors, and trains an SVM and an MLP on the captured data to classify the surface in front of the sensor.

This is the most complete project in the portfolio — it owns the full pipeline: hardware protocol, dataset construction, model training, and evaluation.

See [01_RGB_Color_Detector/README.md](01_RGB_Color_Detector/README.md) for details.

---

## Coursework projects

### [02 — Deep Learning](02_Deep_Learning/)
Convolutional neural networks and dense networks built with TensorFlow / Keras.

- `CNN_MNIST_Webcam.ipynb` — CNN classifier on MNIST extended with a webcam pipeline that uses ArUco markers for real-time digit recognition
- `CNN_FashionMNIST.ipynb` — Larger CNN trained on Fashion-MNIST with augmentation, training curves, and confusion matrices
- `CNN_CatsVsDogs.ipynb` and `CNN_CatsVsDogs_v2.ipynb` — Binary CNN classifier on a CIFAR-10 subset with dropout regularization
- `CNN_TransferLearning.ipynb` — Transfer learning with a pre-trained backbone
- `DenseNetwork_Keras_AutoMPG.ipynb` — Dense regression network predicting fuel efficiency on the Auto-MPG dataset

### [03 — Neural Networks From Scratch](03_Neural_Networks_From_Scratch/)
A NumPy-only implementation of neural networks, built up from first principles.

- McCulloch-Pitts neuron, perceptron, linear and sigmoid neurons
- One-layer network and multi-layer perceptron with full backpropagation
- Activation functions: linear, sigmoid, softmax, tanh, ReLU
- Demonstrates solving XOR, blobs, moons, and circles datasets

### [04 — Classical Machine Learning](04_Classical_ML/)
Supervised and unsupervised methods with scikit-learn.

- `LogisticRegression_Diabetes_Iris.ipynb` — Binary and multi-class logistic regression with feature analysis
- `NonLinearClassifiers_Comparison.ipynb` — KNN, SVM, decision tree, and MLP compared with decision-boundary visualizations
- `Classification_Practice.ipynb` — Multi-dataset classification practice
- `Kmeans_ImageQuantization.ipynb` — K-means color quantization on real images with 3D centroid visualization
- `Clustering_Comparison.ipynb` — K-means, spectral clustering, and DBSCAN compared across six synthetic distributions
- `PCA_tSNE_MNIST.ipynb` — PCA → SVM pipeline on MNIST achieving >97% test accuracy, with t-SNE for 2D visualization

### [05 — Reinforcement Learning](05_Reinforcement_Learning/)
- `QLearning_GridWorld.ipynb` — Q-learning on a 5-state grid world with epsilon-greedy exploration, demonstrating convergence of the Q-table over 200 episodes

### [06 — Foundations: Regression and Data](06_Foundations/)
- `Pandas_WorldData.ipynb` — Pandas fundamentals on a real countries dataset (population, GDP, life expectancy)
- `LinearRegression_LifeExpectancy.ipynb` — Linear regression on Mexico's life expectancy over time (R² = 0.985)
- `FeatureScaling.ipynb` — StandardScaler, MinMaxScaler, and Normalizer compared
- `PolynomialRegression.ipynb` — Polynomial feature engineering
- `NonLinearRegression.ipynb` — Non-linear regression techniques
- `Regression_RealExample.ipynb` — Regression applied to a real-world dataset

### [07 — Python Fundamentals](07_Python_Fundamentals/)
- `NumPy_Fundamentals.ipynb` — Array operations, broadcasting, vectorization, and a Fibonacci implementation via matrix exponentiation
- `Matplotlib_Visualization.ipynb` — Comprehensive guide to plotting and figure customization
- `OOP_Inheritance_Games.ipynb` — Object-oriented programming with a base `Game` class and a Tic-Tac-Toe subclass demonstrating inheritance, encapsulation, and polymorphism

---

## Tools and libraries

Python, NumPy, Pandas, Matplotlib, scikit-learn, TensorFlow / Keras, OpenCV, pyserial, Arduino (C++).
