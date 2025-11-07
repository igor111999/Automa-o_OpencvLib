import os
import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
import pickle


DATA_DIR = "../dataset_libras"
X, y = [], []

# Carrega os dados
for palavra in os.listdir(DATA_DIR):
    pasta = os.path.join(DATA_DIR, palavra)
    for arquivo in os.listdir(pasta):
        if arquivo.endswith(".json"):
            with open(os.path.join(pasta, arquivo), "r") as f:
                amostras = json.load(f)
                X.extend(amostras)
                y.extend([palavra] * len(amostras))

X = np.array(X)
y = np.array(y)

# Codifica rótulos
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Define o modelo
model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(len(set(y)), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X, y_cat, epochs=40, batch_size=16, validation_split=0.2)

# Salva o modelo e o codificador
model.save("modelos.keras")
with open("rotulos.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("✅ Modelo treinado e salvo com sucesso!")
