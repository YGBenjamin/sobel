# Computer Vision Foundations: From Convolution to Harris Corners
### Developed by Yang Benjamin

This repository contains my journey into the fundamentals of **Image Processing** and **Computer Vision**. The goal of this project was to understand how a computer perceives shapes, starting from raw pixels to detecting complex features like corners.

## During the Harris-Sobel Project

I started this project using a **Jupyter Notebook** to experiment with mathematical concepts step-by-step. By avoiding "black-box" high-level functions at first, I implemented the core math using `NumPy` to truly understand the underlying signal processing.

### Key Concepts Implemented:
1.  **Manual Convolution:** Developed a vectorized convolution engine to apply filters while managing image padding.
2.  **Edge Detection (Sobel):** Implemented Sobel operators to compute horizontal and vertical gradients ($G_x, G_y$).
3.  **Structure Tensor:** Built the local auto-correlation matrix $M$ using smoothed gradient products.
4.  **Harris Corner Detection:** Implemented the Harris response $R = \det(M) - k \cdot (\text{trace}(M))^2$ to isolate unique points in the image.

---

## 🛠️ Project Structure

- `src/processing.py`: Contains the core mathematical functions (Convolution, Harris).
- `src/app.py`: A Streamlit interface to visualize the detection in real-time.
- `notebooks/sobel.ipynb`: My initial experiments and mathematical derivations.

---

## 💻 How to use the App

I built a **Streamlit** web application to interactively tune the detector's parameters and see the results immediately.

### Installation
1. Clone the repo:
   ```bash
   git clone https://github.com/YGBenjamin/sobel-harris.git
   cd project-harris

2. Install dependencies:

    ```bash
    pip install -r requirements.txt
    ```

3. Running the app:

    ```bash
    streamlit run src/app.py
    ```

## Tutorials
Upload an Image: Drag and drop any grayscale or color image.

Adjust Sensitivity (k): Use the sidebar slider to change the Harris constant. Lower values make the detector more sensitive to sharp changes.

Thresholding: Move the threshold slider to filter out noise and only keep the most prominent corners (red dots).

🎯 Purpose
This project serves as a foundational brick for my future work in Computer Vision and Image processing.