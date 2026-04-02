import numpy as np
import cv2.ximgproc as xip

import cv2#-----------------------------------最後要刪除
from tqdm import tqdm#-----------------------------------最後要刪除

def computeDisp(Il, Ir, max_disp):
    h, w, ch = Il.shape
    labels = np.zeros((h, w), dtype=np.float32)
    Il = Il.astype(np.float32)
    Ir = Ir.astype(np.float32)
    print(h, w, ch)
    
    # >>> Cost Computation
    # TODO: Compute matching cost
    # [Tips] Census cost = Local binary pattern -> Hamming distance
    # [Tips] Set costs of out-of-bound pixels = cost of closest valid pixel
    # [Tips] Compute cost both Il to Ir and Ir to Il for later left-right consistency
    kernel_right=np.zeros([3,3,3])
    kernel_left=np.zeros([3,3,3])
    
    one_8=np.ones([8])
    
    
   
    LtoR=np.ones((h,w,max_disp), dtype=np.float32)
    RtoL=np.ones((h,w,max_disp), dtype=np.float32)
    
    test=np.ones((h,w))

    
    for i in tqdm(range(1,h-1)):
        for j in range(1,w-1):
            for d in range(15):
                result=0
                j_plus_d=j+d
                if j_plus_d+2>=w:
                    j_plus_d = w-2
                for ch in range(3):
                    kernel_right = Ir[i-1:i+2,j_plus_d-1:j_plus_d+2]
                    bl1 = np.concatenate(kernel_right[:,:,ch])
                    bl1_pattern = np.delete(bl1, 4)
                    bl1_pattern = np.where(bl1_pattern > bl1[4] , one_8, 0)

                    kernel_left = Il[i-1:i+2,j-1:j+2]
                    br1 = np.concatenate(kernel_left[:,:,ch])
                    br1_pattern = np.delete(br1, 4)
                    br1_pattern = np.where(br1_pattern > br1[4] , one_8, 0)

                    re_p = sum(abs(bl1_pattern-br1_pattern))
                    result = result+re_p
                
                LtoR[i,j,d] = result
        ksize = (3, 3)          
            # print(LtoR[i,j,:])
        
        LtoR[i,:,:]= cv2.boxFilter(LtoR[i,:,:], -1, ksize)
        
        test[i,j]=np.argmin(LtoR[i,j,:], axis=0)
            

    # >>> Cost Aggregation
    # TODO: Refine the cost according to nearby costs
    # [Tips] Joint bilateral filter (for the cost of each disparty)
    


    # >>> Disparity Optimization
    # TODO: Determine disparity based on estimated cost.
    # [Tips] Winner-take-all
    
    
    
    
    # >>> Disparity Refinement
    # TODO: Do whatever to enhance the disparity map
    # [Tips] Left-right consistency check -> Hole filling -> Weighted median filtering
    

    return test.astype(np.uint8)


if __name__ =='__main__':
    Ir = cv2.imread('testdata/Tsukuba/img_right.png')
    Il = cv2.imread('testdata/Tsukuba/img_left.png')
    cv2.imshow("tset",Ir)
    cv2.imshow("tset2",Il)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    test = computeDisp(Il, Ir,15)
    
    cv2.imshow("tset3",test)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


