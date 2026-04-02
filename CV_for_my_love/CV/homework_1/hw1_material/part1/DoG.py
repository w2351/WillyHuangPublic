import numpy as np
import cv2

class Difference_of_Gaussian(object):
    def __init__(self, threshold):
        self.threshold = threshold
        self.sigma = 2**(1/4)
        self.num_octaves = 2
        self.num_DoG_images_per_octave = 4
        self.num_guassian_images_per_octave = self.num_DoG_images_per_octave + 1
        self.TotalComparePoint=26
    def get_keypoints(self, image):
        ### TODO ####
        # Step 1: Filter images with different sigma values (5 images per octave, 2 octave in total)
        # - Function: cv2.GaussianBlur (kernel = (0, 0), sigma = self.sigma**___)
        width = image.shape[1]
        hight = image.shape[0]
        blur1=image
        blur2=cv2.GaussianBlur (image,(0, 0), self.sigma**1)
        blur3=cv2.GaussianBlur (image,(0, 0), self.sigma**2)
        blur4=cv2.GaussianBlur (image,(0, 0), self.sigma**3)
        blur5=cv2.GaussianBlur (image,(0, 0), self.sigma**4)

        gaussian_images = []
        
        resize=cv2.resize(blur5,None,fx=0.5, fy=0.5,interpolation = cv2.INTER_NEAREST)
        
        resize_blur1=resize
        resize_blur2=cv2.GaussianBlur (resize,(0, 0), self.sigma**1)
        resize_blur3=cv2.GaussianBlur (resize,(0, 0), self.sigma**2)
        resize_blur4=cv2.GaussianBlur (resize,(0, 0), self.sigma**3)
        resize_blur5=cv2.GaussianBlur (resize,(0, 0), self.sigma**4)
        
        

        # Step 2: Subtract 2 neighbor images to get DoG images (4 images per octave, 2 octave in total)
        # - Function: cv2.subtract(second_image, first_image)

        im1=np.array(cv2.subtract(blur2, blur1))
        im2=np.array(cv2.subtract(blur3, blur2))
        im3=np.array(cv2.subtract(blur4, blur3))
        im4=np.array(cv2.subtract(blur5, blur4))
        
        reim1=np.array(cv2.subtract(resize_blur2, resize_blur1))
        reim2=np.array(cv2.subtract(resize_blur3, resize_blur2))
        reim3=np.array(cv2.subtract(resize_blur4, resize_blur3))
        reim4=np.array(cv2.subtract(resize_blur5, resize_blur4))
      
        # Step 3: Thresholding the value and Find local extremum (local maximun and local minimum)
        #         Keep local extremum as a keypoint

        DoF=np.array([im1,im2,im3,im4,reim1,reim2,reim3,reim4],dtype=object)
        keypoints=np.array([[0,0]])
        for k in range(self.num_octaves):
            for i in range(1,hight-1):
                for j in range(1,width-1):
                    for z in range(2):
                        if z==1:
                            if i<(hight/2)-1 and j<(width/2)-1:
                                kk=k+4
                                time=2
                            else:
                                continue
                        else:        
                            kk=k
                            time=1
                        #set compare kernal
                        ed1= DoF[kk+1][i,j]
                        CompareMatrix=np.array([DoF[kk][i-1,j-1],DoF[kk][i-1,j],DoF[kk][i-1,j+1],DoF[kk][i,j-1],DoF[kk][i,j],DoF[kk][i,j+1],DoF[kk][i+1,j-1],DoF[kk][i+1,j],DoF[kk][i+1,j+1]\
                           ,DoF[kk+1][i-1,j-1],DoF[kk+1][i-1,j],DoF[kk+1][i-1,j+1],DoF[kk+1][i,j-1],DoF[kk+1][i,j+1],DoF[kk+1][i+1,j-1],DoF[kk+1][i+1,j],DoF[kk+1][i+1,j+1]\
                               ,DoF[kk+2][i-1,j-1],DoF[kk+2][i-1,j],DoF[kk+2][i-1,j+1],DoF[kk+2][i,j-1],DoF[kk+2][i,j],DoF[kk+2][i,j+1],DoF[kk+2][i+1,j-1],DoF[kk+2][i+1,j],DoF[kk+2][i+1,j+1]])
                        count=0
                        #determine max and min coordinate
                        if ed1>=self.threshold:
                            count=0
                            for o in range(self.TotalComparePoint):
                                if ed1>=CompareMatrix[o]:
                                    count=count+1
                            if count==self.TotalComparePoint:
                                keypoints=np.append(keypoints,np.array([[i,j]])*time,axis=0)
                        count=0        
                        if ed1<=-self.threshold:
                            count=0
                            for o in range(self.TotalComparePoint):
                                if ed1<=CompareMatrix[o]:
                                    count=count+1
                            if count==self.TotalComparePoint:
                                keypoints=np.append(keypoints,np.array([[i,j]])*time,axis=0)
        # Step 4: Delete duplicate keypoints
        # - Function: np.unique
        keypoints=np.unique(keypoints,axis=0)
        keypoints=np.delete(keypoints, 0,axis=0)
        
        # sort 2d-point by y, then by x
        
        keypoints = keypoints[np.lexsort((keypoints[:,1],keypoints[:,0]))] 
        
        return keypoints
