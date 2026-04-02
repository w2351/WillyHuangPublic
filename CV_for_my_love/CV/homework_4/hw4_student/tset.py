# -*- coding: utf-8 -*-
"""
Created on Thu May 11 12:15:02 2023

@author: wliey
"""

import numpy as np

my_array = np.array([
    [[6, 5, 3], [4, 5, 6], [7, 8, 9]],
    [[19, 11, 12], [13, 1, 5], [6, 17, 18]],
    [[19, 26, 21], [2, 3, 24], [25, 2, 27]]
])
com = np.ones((3,3,3)).astype(np.uint8)

my_array2 = np.array([
    [[2, 10, 6], [4, 33, 12], [1, 18, 9]],
    [[16, 1, 15], [3, 8, 13], [3, 18, 8]],
    [[9, 6, 7], [12, 31, 2], [5, 12, 29]]
])

print(np.sum(np.square(my_array - my_array2)))
    
    

    


