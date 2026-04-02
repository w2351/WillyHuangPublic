# -*- coding: utf-8 -*-
"""
Created on Wed Apr 26 02:12:33 2023

@author: wliey
"""

import numpy as np 

a = np.array([[1,2,3],
             [1,2,3],
             [1,2,3]])


b = np.array([[9,5,4],
             [9,5,4],
             [9,5,4]])
maskt= 2 < a
ax = np.array([[0,1,2],
              [0,1,2],
              [0,1,2]])
ay = np.array([[0,0,0],
              [1,1,1],
              [2,2,2]])
a[ay[maskt],ax[maskt]] = b[maskt]

print(a)