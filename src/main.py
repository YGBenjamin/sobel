import streamlit as st
import numpy as np
import cv2
import matplotlib.pyplot as plt
from processing import compute_harris_response

st.title("Harris Corner Detector - Yang Benjamin")

uploaded_file = st.file_uploader("Choisis une image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Lecture de l'image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE) #Pour prendre vraiment le gris : 29.9% Rouge, 58.7% Vert, 11.4% Bleu
    
    # Paramètres via curseurs
    k_param = st.sidebar.slider("Paramètre k", 0.01, 0.10, 0.04, 0.01)
    seuil_ratio = st.sidebar.slider("Seuil (ratio du max)", 0.001, 0.100, 0.010, 0.001)

    # Calcul
    R = compute_harris_response(img.astype(np.float32), k=k_param)
    
    seuil = seuil_ratio * R.max()
    coords = np.where(R > seuil)

    # Affichage avec Matplotlib
    fig, ax = plt.subplots()
    ax.imshow(img, cmap='gray')
    ax.scatter(coords[1], coords[0], s=2, c='red', marker='.')
    ax.axis('off')
    
    st.pyplot(fig)
    
    st.write(f"Nombre de points détectés : {len(coords[0])}")