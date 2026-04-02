import numpy as np
import cv2
import argparse
from DoG import Difference_of_Gaussian


def plot_keypoints(img_gray, keypoints, save_path):
    img = np.repeat(np.expand_dims(img_gray, axis = 2), 3, axis = 2)
    for y, x in keypoints:
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
    cv2.imwrite(save_path, img)

def main():
    parser = argparse.ArgumentParser(description='main function of Difference of Gaussian')
    parser.add_argument('--threshold', default=5.0, type=float, help='threshold value for feature selection')
    parser.add_argument('--image_path', default='./testdata/1.png', help='path to input image')
    args = parser.parse_args()

    print('Processing %s ...'%args.image_path)
    img = cv2.imread(args.image_path, 0).astype(np.float64)

    ### TODO ###
    
    DoG = Difference_of_Gaussian(3)
    
    sigma=DoG.sigma
    blur1=img
    blur2=cv2.GaussianBlur (img,(0, 0), sigma**1)
    blur3=cv2.GaussianBlur (img,(0, 0), sigma**2)
    blur4=cv2.GaussianBlur (img,(0, 0), sigma**3)
    blur5=cv2.GaussianBlur (img,(0, 0), sigma**4)

    gaussian_images = []
    
    resize=cv2.resize(blur5,None,fx=0.5, fy=0.5,interpolation = cv2.INTER_NEAREST)
    
    resize_blur1=resize
    resize_blur2=cv2.GaussianBlur (resize,(0, 0), sigma**1)
    resize_blur3=cv2.GaussianBlur (resize,(0, 0), sigma**2)
    resize_blur4=cv2.GaussianBlur (resize,(0, 0), sigma**3)
    resize_blur5=cv2.GaussianBlur (resize,(0, 0), sigma**4)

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
    
    testt=[]
    testt.append(cv2.convertScaleAbs(cv2.normalize(im1, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(im2, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(im3, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(im4, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(reim1, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(reim2, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(reim3, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    testt.append(cv2.convertScaleAbs(cv2.normalize(reim4, None, 0, 255, cv2.NORM_MINMAX),alpha=1))
    
    for i in range (8):
        cv2.imshow("testt",testt[i])
        print(testt[i].shape)
        cv2.waitKey(0)
        cv2.destroyAllWindows()  
        cv2.imwrite("1_out_%d.png"%i,testt[i])
    for i in range(1,4):
        img = cv2.imread('./testdata/2.png', 0).astype(np.float32)
        DoG = Difference_of_Gaussian(i)
        print(i)
        keypoints = DoG.get_keypoints(img)
        img = cv2.imread('./testdata/2.png', 0)
        plot_keypoints(img, keypoints, '2_out_%d.png'%i)


if __name__ == '__main__':
    main()