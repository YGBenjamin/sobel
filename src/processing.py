import numpy as np

def convolution(image, C):
    C_n, C_m = C.shape[0]-1, C.shape[1]-1
    img_b = np.zeros((image.shape[0]+C_n, image.shape[1]+C_m)).astype(np.float32)
    decalage = C_n//2
    img_b[decalage:-decalage, decalage:-decalage] = image

    res = np.zeros_like(image).astype(np.float32)
    n, m = res.shape[0], res.shape[1]
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            res += C[i, j]*img_b[i:n+i, j:m+j]
    return res

def compute_harris_response(img, k=0.04):
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Ky = Kx.T
    
    Gx = convolution(img, Kx)
    Gy = convolution(img, Ky)

    Ixx = Gx*Gx
    Iyy = Gy*Gy
    Ixy = Gx*Gy

    blur = np.ones((3,3))/9.0
    Sxx = convolution(Ixx, blur)
    Syy = convolution(Iyy, blur)
    Sxy = convolution(Ixy, blur)

    det_m = Sxx*Syy - Sxy**2
    trace_m = Sxx + Syy
    R = det_m - k*(trace_m**2)
    
    return R