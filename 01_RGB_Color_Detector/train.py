#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 10 10:36:25 2024

@author: ekamtaneja
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

# Read data
data = pd.read_csv('df_color.csv')

# Variable selection
x = np.asanyarray(data.drop(columns=['D', 'Color']))
y = np.asanyarray(data[['D']])
xtrain, xtest, ytrain, ytest = train_test_split(x,y, test_size=0.3)

# Create model
model1 = Pipeline([('scaler', StandardScaler()),
                  ('SVM', SVC(gamma=1))])

model2 = Pipeline([('scaler', StandardScaler()),
                  ('mlp', MLPClassifier(hidden_layer_sizes=(100,),
                                        max_iter=500))])

# Train and test
model1.fit(xtrain, ytrain.ravel())
print('SVC')
print('Train: ', model1.score(xtrain, ytrain.ravel()))
print('Test: ', model1.score(xtest, ytest.ravel()))

model2.fit(xtrain, ytrain.ravel())
print('MLP')
print('Train: ', model2.score(xtrain, ytrain.ravel()))
print('Test: ', model2.score(xtest, ytest.ravel()))

# Performance metrics
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Confusion matrix, class report
ypred = model1.predict(xtest)
cm = confusion_matrix(ytest, ypred.ravel())
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title('SVC results')
plt.show()

print('Reporte de clasificación:\n')
print(classification_report(ytest.ravel(), ypred))
