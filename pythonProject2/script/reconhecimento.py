import cv2
import mediapipe as mp
import numpy as np
import os
import json

# Configurações
DATA_DIR = "../dataset_libras"
os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

def extrair_landmarks(resultados):
    if resultados.multi_hand_landmarks:
        pontos = []
        for lm in resultados.multi_hand_landmarks[0].landmark:
            pontos.extend([lm.x, lm.y, lm.z])
        return pontos
    return None

palavra = input("Digite a palavra em Libras que deseja gravar ").strip().lower()
pasta_palavra = os.path.join(DATA_DIR, palavra)
os.makedirs(pasta_palavra, exist_ok=True)

cap = cv2.VideoCapture(0)
amostras = []

print("Gravando gesto para:", palavra)
print("Pressione 'q' para parar.")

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
        if pontos:
            amostras.append(pontos)

    cv2.putText(frame, f"Gravando: {palavra}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Coleta de Dabdos Libras", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Salva as amostras
arquivo_json = os.path.join(pasta_palavra, f"{palavra}.json")
with open(arquivo_json, "w") as f:
    json.dump(amostras, f)

print(f"✅ Coleta concluída: {len(amostras)} amostras salvas em {arquivo_json}")
