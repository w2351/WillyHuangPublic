# -*- coding: utf-8 -*-
"""
Created on Sun Mar 19 19:01:16 2023

@author: wliey
"""

import numpy as np
import cv2
import argparse
import os
from JBF import Joint_bilateral_filter


def main():
    parser = argparse.ArgumentParser(description='main function of joint bilateral filter')
    parser.add_argument('--image_path', default='./testdata/1.png', help='path to input image')
    parser.add_argument('--setting_path', default='./testdata/1_setting.txt', help='path to setting file')
    args = parser.parse_args()

    img1 = cv2.imread(args.image_path)
    img2 = cv2.imread('./testdata/2.png')
    
    img1_rgb = cv2.cvtColor(img1,cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2,cv2.COLOR_BGR2RGB)
    
    img1_gray = cv2.cvtColor(img1,cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2,cv2.COLOR_BGR2GRAY)
    
    MapleLeaf_para=[[0.0,0.0,1.0],[0.0,1.0,0.0],[0.1,0.0,0.9],[0.1,0.4,0.5],[0.8,0.2,0.0]]
    ArtGraph_para =[[0.1,0.0,0.9],[0.2,0.0,0.8],[0.2,0.8,0.0],[0.4,0.0,0.6],[1.0,0.0,0.0]]
    MapleLeaf=np.array([img1_gray])
    ArtGraph= np.array([img2_gray])
    
    MapleLeaf_buff=np.copy(img1_rgb)
    ArtGraph_buff =np.copy(img2_rgb)
    
    MapleLeaf_buff_1=np.zeros_like(img1_gray)
    ArtGraph_buff_1 =np.zeros_like(img2_gray)
    
    for i in range(5):
        MapleLeaf_buff=np.copy(img1_rgb)
        ArtGraph_buff =np.copy(img2_rgb)

        
        MapleLeaf_buff=MapleLeaf_buff.astype(np.float)
        ArtGraph_buff=ArtGraph_buff.astype(np.float)
        
        MapleLeaf_buff_1=np.zeros_like(img1_gray)
        ArtGraph_buff_1 =np.zeros_like(img2_gray)

        for j in range(3): 
            MapleLeaf_buff[:,:,j]*=MapleLeaf_para[i][j]
            MapleLeaf_buff_1=MapleLeaf_buff_1+MapleLeaf_buff[:,:,j]
            
            ArtGraph_buff[:,:,j]*=ArtGraph_para[i][j]
            ArtGraph_buff_1=ArtGraph_buff_1+ArtGraph_buff[:,:,j]
            
        MapleLeaf=np.append(MapleLeaf,np.array([MapleLeaf_buff_1]),axis=0)
        ArtGraph=np.append(ArtGraph,np.array([ArtGraph_buff_1]),axis=0)


    JBF=Joint_bilateral_filter(2,0.1)
    BF_1_out=JBF.joint_bilateral_filter(img1_rgb,img1_rgb).astype(np.uint8)
    for t in range(6):
        JBF_1_out=JBF.joint_bilateral_filter(img1_rgb,MapleLeaf[t].astype(np.uint8))
        cost=np.sum(np.abs(JBF_1_out.astype('int32')-BF_1_out.astype('int32')))
        JBF_1_out=cv2.cvtColor(JBF_1_out,cv2.COLOR_RGB2BGR)
        cv2.imwrite("1_out_%d.png"%t,JBF_1_out)
        print(cost)
        
    JBF=Joint_bilateral_filter(1,0.05)
    BF_2_out=JBF.joint_bilateral_filter(img2_rgb,img2_rgb).astype(np.uint8)
    for t in range(6):
        JBF_2_out=JBF.joint_bilateral_filter(img2_rgb,ArtGraph[t].astype(np.uint8))
        cost=np.sum(np.abs(JBF_2_out.astype('int32')-BF_2_out.astype('int32')))
        JBF_2_out=cv2.cvtColor(JBF_2_out,cv2.COLOR_RGB2BGR)
        cv2.imwrite("2_out_%d.png"%t,JBF_2_out)
        print(cost)

        

if __name__ == '__main__':
    main()