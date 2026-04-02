# -*- coding: utf-8 -*-
"""
Created on Fri May 12 06:36:42 2023

@author: wliey
"""

# -*- coding: utf-8 -*-
"""
Created on Thu May 11 14:19:28 2023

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
    
    disparity_LtoR = np.ones((h,w,max_disp), dtype=np.float32)
    disparity_RtoL = np.ones((h,w,max_disp), dtype=np.float32)
    
    pattern = np.zeros((h,w,max_disp,8), dtype=np.float32)
    pattern = np.zeros((h,w,max_disp,8), dtype=np.float32)
    
    # >>> Cost Computation
    # TODO: Compute matching cost
    # [Tips] Census cost = Local binary pattern -> Hamming distance
    # [Tips] Set costs of out-of-bound pixels = cost of closest valid pixel  
    # [Tips] Compute cost both Il to Ir and Ir to Il for later left-right consistency
    
    for i in tqdm(range (1,h-1)):
        for j in range(1,w-1):
            test2_ch0 = Ir[i-1:i+2,j-1:j+2,0]> Ir[i-1:i+2,j-1:j+2,0][1,1]
            test2_ch1 = Ir[i-1:i+2,j-1:j+2,1]> Ir[i-1:i+2,j-1:j+2,1][1,1]
            test2_ch2 = Ir[i-1:i+2,j-1:j+2,2]> Ir[i-1:i+2,j-1:j+2,2][1,1]
            
            test22_ch0 = Il[i-1:i+2,j-1:j+2,0]> Il[i-1:i+2,j-1:j+2,0][1,1]
            test22_ch1 = Il[i-1:i+2,j-1:j+2,1]> Il[i-1:i+2,j-1:j+2,1][1,1]
            test22_ch2 = Il[i-1:i+2,j-1:j+2,2]> Il[i-1:i+2,j-1:j+2,2][1,1]
            
            for d in range(max_disp):
                test3=0
                test33 = 0
                j_plus_d = j+d
                j_mius_d = j-d
                if j_plus_d+2 >= w:
                    j_plus_d = w-2
                if j_mius_d<=1:
                    j_mius_d = 1

                
                test_ch0 = Il[i-1:i+2,j_plus_d-1:j_plus_d+2,0]> Il[i-1:i+2,j_plus_d-1:j_plus_d+2,0][1,1]
                test_ch1 = Il[i-1:i+2,j_plus_d-1:j_plus_d+2,1]> Il[i-1:i+2,j_plus_d-1:j_plus_d+2,1][1,1]
                test_ch2 = Il[i-1:i+2,j_plus_d-1:j_plus_d+2,2]> Il[i-1:i+2,j_plus_d-1:j_plus_d+2,2][1,1]
                test3 = np.sum(test_ch0^test2_ch0)+np.sum(test_ch1^test2_ch1)+np.sum(test_ch2^test2_ch2)
                
                test11_ch0 = Ir[i-1:i+2,j_mius_d-1:j_mius_d+2,0]> Ir[i-1:i+2,j_mius_d-1:j_mius_d+2,0][1,1]
                test11_ch1 = Ir[i-1:i+2,j_mius_d-1:j_mius_d+2,1]> Ir[i-1:i+2,j_mius_d-1:j_mius_d+2,1][1,1]
                test11_ch2 = Ir[i-1:i+2,j_mius_d-1:j_mius_d+2,2]> Ir[i-1:i+2,j_mius_d-1:j_mius_d+2,2][1,1]
                
                test33 = np.sum(test11_ch0^test22_ch0)+np.sum(test11_ch1^test22_ch1)+np.sum(test11_ch2^test22_ch2)
                    

             
                disparity_LtoR[i,j,d]=test3
                disparity_RtoL[i,j,d]=test33

    
    # >>> Cost Aggregation
    # TODO: Refine the cost according to nearby costs
    # [Tips] Joint bilateral filter (for the cost of each disparty)
    
    
    # ----------------------JBF filter
    # for te in range(max_disp):
    #     disparity_LtoR[:,:,te] = xip.jointBilateralFilter(Ir, disparity_LtoR[:,:,te], 5, 5, 5)
    #     disparity_RtoL[:,:,te] = xip.jointBilateralFilter(Il, disparity_RtoL[:,:,te], 5, 5, 5)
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
    
    
    for i in tqdm(range (1,h-1)):###更改
        for j in range(1,w-1):
            labels_LtoR[i,j]=np.argmin(disparity_LtoR[i,j,:], axis=0)
            labels_RtoL[i,j]=np.argmin(disparity_RtoL[i,j,:], axis=0)


    # print(labels_LtoR)
    # for y in range(h):
    #     for x in range(w):
    #         if labels_LtoR[y,x]!=labels_RtoL[y,x]:
    #             print("FUC")
    #         else:
    #             continue


    # >>> Disparity Refinement
    # TODO: Do whatever to enhance the disparity map
    # [Tips] Left-right consistency check -> Hole filling -> Weighted median filtering
    
    
    
    # for y in tqdm(range(h)):
    #     for x in range(w):
    #         if hole[y,x] == True:
                
    
                
            
 

    return labels_LtoR.astype(np.uint8)

if __name__=='__main__':
    left = cv2.imread("testdata/Tsukuba/img_left.png")
    right = cv2.imread("testdata/Tsukuba/img_right.png")
    hole = computeDisp(left, right, 15)
    print(hole)