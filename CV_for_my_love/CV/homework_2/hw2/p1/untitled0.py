# -*- coding: utf-8 -*-
"""
Created on Wed Mar 29 16:25:33 2023

@author: wliey
"""

import cv2
import numpy as np
from cyvlfeat.sift import sift
import matplotlib.pyplot as plt

filename = 'image_0006.jpg'
img = cv2.imread(filename)
frames, descriptors = sift(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), compute_descriptor=True)
kps = [cv2.KeyPoint(*frame.tolist()) for frame in frames]
cv2.drawKeypoints(img, kps, outImage=img, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
plt.imshow(img)
plt.axis('off')
plt.show()