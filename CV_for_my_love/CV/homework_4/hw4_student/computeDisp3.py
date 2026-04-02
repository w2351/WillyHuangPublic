# -*- coding: utf-8 -*-
"""
Created on Thu May 11 15:28:24 2023

@author: wliey
"""

import numpy as np
import cv2.ximgproc as xip

from tqdm import tqdm

import cv2

def computeDisp(Il, Ir, max_disp):
    h, w, ch = Il.shape
    labels = np.zeros((h, w), dtype=np.float32)
    
    labels_LtoR = np.zeros((h, w), dtype=np.float32)
    labels_RtoL = np.zeros((h, w), dtype=np.float32)
    hole = np.zeros((h, w), dtype=np.float32)
    
    Il = Il.astype(np.float32)
    Ir = Ir.astype(np.float32)

    kernel_left = np.ones((3,3,3))
    kernel_right = np.ones((3,3,3))
    
    disparity_LtoR = np.zeros((max_disp,h,w), dtype=np.float32)
    disparity_RtoL = np.zeros((max_disp,h,w), dtype=np.float32)
    # >>> Cost Computation
    # TODO: Compute matching cost
    # [Tips] Census cost = Local binary pattern -> Hamming distance
    # [Tips] Set costs of out-of-bound pixels = cost of closest valid pixel  
    # [Tips] Compute cost both Il to Ir and Ir to Il for later left-right consistency
    for d in range(max_disp):
        for i in tqdm(range (1,h-1)):
            for j in range(1,w-1):
                test3=0
                test33 = 0
                j_plus_d = j+d
                j_mius_d = j-d
                if j_plus_d+1>= w:
                    j_plus_d = w-1
                    
                if j_mius_d<=0:
                    j_mius_d = 0
                    
                test3 = np.sum(np.square(Il[i,j_plus_d] - Ir[i,j]))
    
                test33 = np.sum(np.square(Il[i,j] - Ir[i,j_mius_d]))
                    
             
                disparity_LtoR[d,i,j]=test3
                disparity_RtoL[d,i,j]=test33

    
    # >>> Cost Aggregation
    # TODO: Refine the cost according to nearby costs
    # [Tips] Joint bilateral filter (for the cost of each disparty)
    
    
    # ----------------------JBF filter
    for te in range(max_disp):
        
        disparity_LtoR[te,:,:] = xip.jointBilateralFilter(Il, disparity_LtoR[te,:,:] , 20, 10, 10)
        disparity_RtoL[te,:,:]  = xip.jointBilateralFilter(Ir, disparity_RtoL[te,:,:] , 20, 10, 10)
    # ----------------------JBF filter
    
    
    # ----------------------box filter
    # ksize = (3, 3)
    # for i in range(h):
    #     disparity_LtoR[i,:,:] = cv2.boxFilter(disparity_LtoR[i,:,:], -1, ksize)
    #     disparity_RtoL[i,:,:] = cv2.boxFilter(disparity_LtoR[i,:,:], -1, ksize)
    # ----------------------box filter

    # >>> Disparity Optimization
    # TODO: Determine disparity based on estimated cost.
    # [Tips] Winner-take-all
    
    

    labels_LtoR=np.argmin(disparity_LtoR, axis=0)
    labels_RtoL=np.argmin(disparity_RtoL, axis=0)
            
    winner_dispL=labels_RtoL.astype(np.uint8)
    winner_dispR=labels_LtoR.astype(np.uint8)
    
    print(labels_LtoR.shape)
    for y in range(h):
        for x in range(w):
            if x-winner_dispL[y,x] >= 0 and winner_dispL[y,x] == winner_dispR[y, x - winner_dispL[y,x]]:
                continue
            else:
                winner_dispL[y,x] = -1
    
    # >>> Disparity Refinement
    # TODO: Do whatever to enhance the disparity map
    # [Tips] Left-right consistency check -> Hole filling -> Weighted median filtering
    for y in range(h):
        for x in range(w):
            if winner_dispL[y,x] == -1:
                l = 0
                r = 0
                while x-l >= 0 and winner_dispL[y,x-l] == -1:
                    l+=1
                if x-l < 0:
                    FL = max_disp 
                else:
                    FL = winner_dispL[y,x-l]

                while x+r<=w-1 and winner_dispL[y,x+r] == -1:
                    r+=1
                if x+r > w-1:
                    FR = max_disp
                else:
                    FR = winner_dispL[y, x+r]
                winner_dispL[y,x] = min(FL, FR)
   
    labels = xip.weightedMedianFilter(Il.astype(np.uint8), winner_dispL.astype(np.uint8), 20, 3)

    return labels.astype(np.uint8)

if __name__=='__main__':
    left = cv2.imread("testdata/Tsukuba/img_left.png")
    right = cv2.imread("testdata/Tsukuba/img_right.png")
    hole = computeDisp(left, right, 15)
    print(hole)