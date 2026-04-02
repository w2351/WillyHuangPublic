import numpy as np
import cv2


class Joint_bilateral_filter(object):
    def __init__(self, sigma_s, sigma_r):
        self.sigma_r = sigma_r
        self.sigma_s = sigma_s
        self.wndw_size = 6*sigma_s+1
        self.pad_w = 3*sigma_s
    
    def joint_bilateral_filter(self, img, guidance):
        BORDER_TYPE = cv2.BORDER_REFLECT
        padded_img = cv2.copyMakeBorder(img, self.pad_w, self.pad_w, self.pad_w, self.pad_w, BORDER_TYPE).astype(np.int32)
        padded_guidance = cv2.copyMakeBorder(guidance, self.pad_w, self.pad_w, self.pad_w, self.pad_w, BORDER_TYPE).astype(np.int32)
        
        
        ### TODO ###
        #Gs making
        try:
            hight, width, channel = padded_guidance.shape
        except:
            hight, width = padded_guidance.shape
            channel=2
        CenterPoint=np.full((self.wndw_size,self.wndw_size),(self.wndw_size-1)/2)
        x=np.arange(0,self.wndw_size,1)
        y=x
        Xq,Yq=np.meshgrid(x,y)
        X_s=np.square(Xq-CenterPoint)
        Y_s=np.square(Yq-CenterPoint)
        Gs=np.exp(-(X_s+Y_s)/(2*(self.sigma_s**2)))
        Gr=np.zeros((self.wndw_size,self.wndw_size))
        imgn=np.zeros_like(img)
        denominator1=2*self.sigma_r**2
        
        if channel == 3:
            for i in range(self.pad_w, hight-self.pad_w):
                for j in range(self.pad_w, width-self.pad_w):
                    
                    Tp_b=np.full((self.wndw_size,self.wndw_size),padded_guidance[i][j][0])
                    Tq_b=np.array(padded_guidance[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,0])
                    Iq_b=np.array(padded_img[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,0])
                    
                    Tp_g=np.full((self.wndw_size,self.wndw_size),padded_guidance[i][j][1])
                    Tq_g=np.array(padded_guidance[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,1])
                    Iq_g=np.array(padded_img[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,1])
                    
                    Tp_r=np.full((self.wndw_size,self.wndw_size),padded_guidance[i][j][2])
                    Tq_r=np.array(padded_guidance[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,2])
                    Iq_r=np.array(padded_img[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,2])
                    
                    Gr=np.exp(-(((Tp_b-Tq_b)/255)**2+((Tp_g-Tq_g)/255)**2+((Tp_r-Tq_r)/255)**2)/denominator1)

                    denominator2=np.sum(Gs*Gr)
                    imgn[i-self.pad_w][j-self.pad_w][0]=np.sum((Gs*Gr*Iq_b))/denominator2
                    imgn[i-self.pad_w][j-self.pad_w][1]=np.sum((Gs*Gr*Iq_g))/denominator2
                    imgn[i-self.pad_w][j-self.pad_w][2]=np.sum((Gs*Gr*Iq_r))/denominator2
        else:        
            for i in range(self.pad_w, hight-self.pad_w):
                for j in range(self.pad_w, width-self.pad_w):

                    Tp=np.full((self.wndw_size,self.wndw_size),padded_guidance[i][j])
                    Tq=np.array(padded_guidance[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1])

                    
                    Iq_b=np.array(padded_img[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,0])
                    Iq_g=np.array(padded_img[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,1])
                    Iq_r=np.array(padded_img[i-self.pad_w:i+self.pad_w+1,j-self.pad_w:j+self.pad_w+1,2])
                    Gr=np.exp(-(((Tp-Tq)/255)**2)/denominator1)
                    
                    denominator2=np.sum(Gs*Gr)
                    imgn[i-self.pad_w][j-self.pad_w][0]=np.sum((Gs*Gr*Iq_b))/denominator2
                    imgn[i-self.pad_w][j-self.pad_w][1]=np.sum((Gs*Gr*Iq_g))/denominator2
                    imgn[i-self.pad_w][j-self.pad_w][2]=np.sum((Gs*Gr*Iq_r))/denominator2
                
        output=imgn
        return np.clip(output, 0, 255).astype(np.uint8)