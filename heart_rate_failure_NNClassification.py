# read libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.compose import ColumnTransformer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer
from sklearn.metrics import classification_report
from tensorflow.keras.utils import to_categorical
import numpy as np

# load and check data
data = pd.read_csv('heart_failure.csv') 
print(data.head())
print(data.info())
print("Distribution of Deaths: ", Counter(data.death_event))

# split data
y = data.death_event
x = data.iloc[:,0:-2]

# preprocess data
x = pd.get_dummies(x) 
# split data
X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.25, random_state=42)
# scale numeric features
ct = ColumnTransformer([(
    'scale', StandardScaler(),
    ['age','creatinine_phosphokinase','ejection_fraction','platelets','serum_creatinine','serum_sodium','time']
)])
# fit scaled feature data
X_train = ct.fit_transform(X_train)
# scale test data
X_test = ct.transform(X_test)

# prepare labels for classification
le = LabelEncoder()
Y_train = le.fit_transform(Y_train.astype(str))
Y_test = le.transform(Y_test.astype(str))
# transform encoded training and test labels into binary vectors
Y_train = to_categorical(Y_train)
Y_test = to_categorical(Y_test)

# define model
model = Sequential()
# create input layer
model.add(InputLayer(input_shape=(X_train.shape[1],)))
# create hidden layer with 12 neurons
model.add(Dense(12, activation='relu'))
# create output layer
model.add(Dense(2, activation='softmax')) # 2 classes - YES/NO
# opimize and compile
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
# train and evaluate model
model.fit(
    X_train, Y_train,
    epochs=100,
    batch_size=16,
    verbose=1
)
loss, acc = model.evaluate(X_test, Y_test, verbose=1)

# generate classification report
y_estimate = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(Y_test, axis=1)
# print results
print(classification_report(y_true, y_estimate))

import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))



