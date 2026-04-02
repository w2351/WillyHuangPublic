# -*- coding: utf-8 -*-
"""
Created on Sun May 14 11:51:05 2023

@author: wliey
"""

import numpy as np
import cv2.ximgproc as xip

from tqdm import tqdm

import cv2

def computeDisp(Il, Ir, max_disp):
    #-------------------------------------------------------------------------------------------parameter
    h, w, ch = Il.shape
    labels = np.zeros((h, w), dtype=np.float32)
    Il = Il.astype(np.float32)
    Ir = Ir.astype(np.float32)
    disparity_LtoR = np.ones((h,w,max_disp), dtype=np.float32)
    disparity_RtoL = np.ones((h,w,max_disp), dtype=np.float32)
    #-------------------------------------------------------------------------------------------parameter
    
    
    #-------------------------------------------------------------------------------------------Compute matching cost
    # >>> Cost Computation
    # TODO: Compute matching cost
    # [Tips] Census cost = Local binary pattern -> Hamming distance
    # [Tips] Set costs of out-of-bound pixels = cost of closest valid pixel  
    # [Tips] Compute cost both Il to Ir and Ir to Il for later left-right consistency
    disparity_LtoR, disparity_RtoL = comput_L2R_R2L_disp(h,w,Il,Ir,disparity_LtoR,disparity_RtoL,max_disp)
    #-------------------------------------------------------------------------------------------Compute matching cost
    
    
    #-------------------------------------------------------------------------------------------Joint bilateral filter
    # >>> Cost Aggregation
    # TODO: Refine the cost according to nearby costs
    # [Tips] Joint bilateral filter (for the cost of each disparty)
    for te in range(max_disp):
        disparity_LtoR[:,:,te] = xip.jointBilateralFilter(Ir, disparity_LtoR[:,:,te], 10, 10, 10)#位移過後圖片與相對的圖片JBF
        disparity_RtoL[:,:,te] = xip.jointBilateralFilter(Il, disparity_RtoL[:,:,te], 10,10, 10)
    #-------------------------------------------------------------------------------------------Joint bilateral filter
        
    
    #-------------------------------------------------------------------------------------------Winner-take-all
    # >>> Disparity Optimization
    # TODO: Determine disparity based on estimated cost.
    # [Tips] Winner-take-all
    labels_LtoR=np.argmin(disparity_LtoR, axis=2)
    labels_RtoL=np.argmin(disparity_RtoL, axis=2)
    #-------------------------------------------------------------------------------------------Winner-take-all
    
    
    #-------------------------------------------------------------------------------------------Hole filling and filter
    # >>> Disparity Refinement
    # TODO: Do whatever to enhance the disparity map
    # [Tips] Left-right consistency check -> Hole filling -> Weighted median filtering
    labels = hole_filling(h,w,labels_RtoL,labels_LtoR)
    labels = xip.weightedMedianFilter(Il.astype(np.uint8), labels.astype(np.uint8),20,70)
    #-------------------------------------------------------------------------------------------Hole filling and filter
    
    
    return labels.astype(np.uint8)

def hole_filling(h,w,labels_RtoL,labels_LtoR):
    #----------------------------------------------------------------product hole
    for i in range(h):
        for j in range(w):
            if labels_RtoL[i,j]!=labels_LtoR[i,j-labels_RtoL[i,j]]: 
                labels_RtoL[i,j]=-1
            else:
                continue
    #----------------------------------------------------------------product hole
    
    #----------------------------------------------------------------hole filling
    labels_RtoL = labels_RtoL[1:-1,1:-1]
    labels_RtoL = np.pad(labels_RtoL, ((1, 1), (1, 1)), 'constant', constant_values=255)
    labels_RtoL = labels_RtoL.astype(int)
    for i in tqdm(range(1,h-1)):
        for j in range(1,w-1):
            if labels_RtoL[i,j]==-1:
                count_right = 1 
                count_left = 1
                while labels_RtoL[i,j+count_right]==-1:
                    count_right = count_right + 1
                valid_right = labels_RtoL[i,j+count_right]
                
                
                while labels_RtoL[i,j-count_left]==-1:
                    count_left = count_left + 1
                valid_left = labels_RtoL[i,j-count_left]
                
                labels_RtoL[i,j] = min(valid_left,valid_right)
    #----------------------------------------------------------------hole filling
    return labels_RtoL

def comput_L2R_R2L_disp(h,w,Il,Ir,disparity_LtoR,disparity_RtoL,max_disp):
    for i in tqdm(range (1,h-1)):
        for j in range(1,w-1):
            pattern_L = Il[i-1:i+2,j-1:j+2,:]<Il[i,j,:]
            pattern_R = Ir[i-1:i+2,j-1:j+2,:]<Ir[i,j,:]
            buff1=[]
            buff2=[]
            
            buff11=[]
            buff22=[]
            for d in range(max_disp):
                j_plus_d = j+d
                j_minus_d = j-d
                if j_plus_d + 2 > w:
                    j_plus_d = w-2
                if j_minus_d -1 < 0:
                    j_minus_d = 1
    #----------------------------------------------------------------size 3*3*3 compare with a list(ex:[8,5,17]) 
                pattern_LtoR = Il[i-1:i+2 , j_plus_d-1 : j_plus_d+2, : ]<Il[i,j_plus_d,:]
                pattern_RtoL = Ir[i-1:i+2 , j_minus_d-1 : j_minus_d+2, : ]<Ir[i,j_minus_d,:]
    #----------------------------------------------------------------size 3*3*3 compare with a list(ex:[8,5,17]) 
    
    
    #----------------------------------------------------------------多這一步是為了將數值帶到前一層的FOR迴圈計算 增加運算效率
                buff1.append(pattern_LtoR)
                buff2.append(pattern_R)
                
                buff11.append(pattern_RtoL)
                buff22.append(pattern_L)
    #----------------------------------------------------------------多這一步是為了將數值帶到前一層的FOR迴圈計算 增加運算效率
    
    #----------------------------------------------------------------bitwise or
            buff1 = np.array(buff1)
            buff2 = np.array(buff2)
            testt = buff1^buff2
            testt_=np.sum(testt, axis=(1, 2, 3))#將後三軸全部相加同時降維成一維的max_disp值
    

            buff11 = np.array(buff11)
            buff22 = np.array(buff22)
            testtt = buff11^buff22
            testt__=np.sum(testtt, axis=(1, 2, 3))#將後三軸全部相加同時降維成一維的max_disp值
    #----------------------------------------------------------------bitwise or
                
            disparity_LtoR[i,j,:] = testt_
            disparity_RtoL[i,j,:] = testt__
            
    return disparity_LtoR,disparity_RtoL
    

if __name__=='__main__':
    left = cv2.imread("testdata/Tsukuba/img_left.png")
    right = cv2.imread("testdata/Tsukuba/img_right.png")
    tet = computeDisp(left, right, 15)
    