import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import pickle
import time

# Carrega modelo e labels
model = load_model("modelos.h5")
with open("rotulos.pkl", "rb") as f:
    encoder = pickle.load(f)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

def extrair_landmarks(resultados):
    if resultados.multi_hand_landmarks:
        pontos = []
        for lm in resultados.multi_hand_landmarks[0].landmark:
            pontos.extend([lm.x, lm.y, lm.z])
        return np.array(pontos)
    return None

cap = cv2.VideoCapture(0)
print("🤖 Reconhecimento de Libras iniciado. Pressione 'q' para sair.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultados = hands.process(rgb)

    if resultados.multi_hand_landmarks:
        for hand_landmarks in resultados.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        pontos = extrair_landmarks(resultados)
        if pontos is not None:
            pred = model.predict(np.expand_dims(pontos, axis=0))[0]
            classe = encoder.inverse_transform([np.argmax(pred)])[0]
            conf = np.max(pred)
            if conf > 0.9:
                cv2.putText(frame, f"{classe}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
        else:
            cv2.imshow("Falha no reconhecimento ", frame)

    cv2.imshow("Reconhecimento Libras", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
