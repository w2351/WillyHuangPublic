
import cv2
import numpy as np

# 讀取前景和背景影像
foreground = cv2.imread('output4.png')
background = cv2.imread('test1.png')
background2 = cv2.imread('test2.png')

# 創建Alpha通道圖像
alpha = np.zeros(foreground.shape[:2], dtype=np.float32)
alpha= 0.1

# 執行Alpha Blending
result = cv2.addWeighted(foreground, alpha, background, 1 - alpha, 0)

# 顯示結果
cv2.imwrite('test.png',result)