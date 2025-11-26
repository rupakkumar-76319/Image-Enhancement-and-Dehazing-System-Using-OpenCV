import cv2
import numpy as np

def enhance_image(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)

    sharpening_kernel = np.array([[0, -1, 0],
                                  [-1, 5, -1],
                                  [0, -1, 0]])
    L_sharp = cv2.filter2D(L_clahe, -1, sharpening_kernel)

    gamma = 0.8  
    gamma_table = np.array([(i / 255.0) ** gamma * 255 for i in range(256)]).astype("uint8")
    L_gamma = gamma_table[L_sharp]

    A = cv2.addWeighted(A, 1.1, A, 0, 0)  
    B = cv2.addWeighted(B, 1.1, B, 0, 0)  

    lab_enhanced = cv2.merge((L_gamma, A, B))

    final_rgb = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return final_rgb
