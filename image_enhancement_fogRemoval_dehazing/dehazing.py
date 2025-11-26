import cv2
import numpy as np

# Dark Channel Prior (DCP)

def dark_channel(image, size=15):
    min_channel = cv2.min(cv2.min(image[:,:,0], image[:,:,1]), image[:,:,2])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    dark = cv2.erode(min_channel, kernel)
    return dark

def estimate_atmosphere(image, dark_channel):
    h, w = dark_channel.shape
    num_pixels = h * w
    top_pixels = int(max(num_pixels * 0.001, 1))

    indices = dark_channel.ravel().argsort()[-top_pixels:]
    max_atmosphere = np.mean(image.reshape(num_pixels, 3)[indices], axis=0)

    return max_atmosphere

def estimate_transmission(image, atmosphere, omega=0.95, size=15):
    normalized = image / atmosphere
    dark = dark_channel(normalized, size)
    transmission = 1 - omega * dark
    return transmission

def guided_filter(p, i, r=60, eps=1e-3):
    mean_i = cv2.boxFilter(i, -1, (r, r))
    mean_p = cv2.boxFilter(p, -1, (r, r))
    corr_i = cv2.boxFilter(i * i, -1, (r, r))
    corr_ip = cv2.boxFilter(i * p, -1, (r, r))

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, -1, (r, r))
    mean_b = cv2.boxFilter(b, -1, (r, r))

    q = mean_a * i + mean_b
    return q

def remove_Fog(image):
    image = image.astype("float64") / 255.0

    dark = dark_channel(image * 255)
    atmosphere = estimate_atmosphere(image, dark)
    raw_transmission = estimate_transmission(image, atmosphere)

    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY) / 255.0
    refined_transmission = guided_filter(raw_transmission, gray)

    refined_transmission = np.clip(refined_transmission, 0.1, 0.9)

    J = (image - atmosphere) / refined_transmission[:, :, None] + atmosphere
    J = np.clip(J, 0, 1)

    return (J * 255).astype(np.uint8)
