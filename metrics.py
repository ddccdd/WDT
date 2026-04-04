# metrics.py
import numpy as np
import math
import cv2

def bgr2ycbcr(img, y_only=False):
    if y_only:
        return np.dot(img, [24.966, 128.553, 65.481]) + 16.0
    else:
        return np.matmul(img, [[24.966, 112.0, -18.214], [128.553, -74.203, -93.786],
                               [65.481, -37.797, 112.0]]) + [16, 128, 128]

def compute_psnr(img1, img2):
    img1_y = bgr2ycbcr(img1, y_only=True)
    img2_y = bgr2ycbcr(img2, y_only=True)
    mse = np.mean((img1_y - img2_y) ** 2)
    if mse < 1e-10:
        return 100
    return 20 * math.log10(255.0 / math.sqrt(mse))

def compute_ssim(img1, img2, K=[0.01, 0.03], window_size=11, L=255):
    img1 = bgr2ycbcr(img1, y_only=True)
    img2 = bgr2ycbcr(img2, y_only=True)
    C1, C2 = (K[0] * L) ** 2, (K[1] * L) ** 2
    M, N = img1.shape
    window = np.ones((window_size, window_size)) / (window_size * window_size)
    mu1 = cv2.filter2D(img1, -1, window)[window_size - 1:-window_size + 1, window_size - 1:-window_size + 1]
    mu2 = cv2.filter2D(img2, -1, window)[window_size - 1:-window_size + 1, window_size - 1:-window_size + 1]
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[window_size - 1:-window_size + 1, window_size - 1:-window_size + 1] - mu1 ** 2
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[window_size - 1:-window_size + 1, window_size - 1:-window_size + 1] - mu2 ** 2
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[window_size - 1:-window_size + 1, window_size - 1:-window_size + 1] - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return np.mean(ssim_map)
