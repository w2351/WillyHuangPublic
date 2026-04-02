import numpy as np
import cv2
import random
from tqdm import tqdm
from utils import solve_homography, warping

random.seed(424)

def panorama(imgs):
    """
    Image stitching with estimated homograpy between consecutive
    :param imgs: list of images to be stitched
    :return: stitched panorama
    """
    h_max = max([x.shape[0] for x in imgs])
    w_max = sum([x.shape[1] for x in imgs])

    # create the final stitched canvas
    dst = np.zeros((h_max, w_max, imgs[0].shape[2]), dtype=np.uint8)
    dst[:imgs[0].shape[0], :imgs[0].shape[1]] = imgs[0]
    last_best_H = np.eye(3)
    out = None
    
    orb = cv2.ORB_create()
    bf = cv2.BFMatcher()
    # for all images to be stitched:
    w0 = 0  
    
    #-------------parameter-------------#
    train_number = 200
    trian_loop = 2000
    threshold = 8
    #-------------parameter-------------#
    for idx in tqdm(range(len(imgs)-1)):
        im1 = imgs[idx]
        im2 = imgs[idx + 1]
        w0 = w0 + imgs[idx].shape[1]
        w1 = w0 + imgs[idx + 1].shape[1]
    
        # TODO: 1.feature detection & matching
        keypoints_query, descriptors_query = orb.detectAndCompute(im1, None)#keypoints_query中有ID與座標
        keypoints_train, descriptors_train = orb.detectAndCompute(im2, None)
        
        
        matches = bf.match(descriptors_query, descriptors_train)#建構兩圖配對的型態
        matches = sorted(matches, key = lambda x:x.distance)#matches陣列中越靠前的特徵點越相似
        matches_sequence = matches[:train_number]#取前N個相似的配對特徵點
        u_list = []
        v_list = []
        
        u = np.ones((4,2))
        v = np.ones((4,2))
        
        for match in matches_sequence:
            u_list.append(keypoints_train[match.trainIdx].pt)#取得圖一的配對座標點
            v_list.append(keypoints_query[match.queryIdx].pt)#取得圖二的配對座標點
            
        # TODO: 2. apply RANSAC to choose best H
        threshold_pass_max=0
        for trainloop in range(trian_loop):#開始訓練
            for i in range(4):#隨機在matches_sequence配對點中娶四個點，以便帶入solve_homography(u, v)求解H
                rand_extract = random.randint(0,len(matches_sequence)-1)
                u[i] = u_list[rand_extract]
                v[i] = v_list[rand_extract]
                
            H = solve_homography(u, v)#求出H
            u_list = np.array(u_list)
            v_list = np.array(v_list)
            U_X = np.array([u_list[:,0]])#將matches_sequence中的所有U點做成矩陣，用於求出新的V
            U_Y = np.array([u_list[:,1]])#將matches_sequence中的所有U點做成矩陣，用於求出新的V
            ones = np.ones((1,len(matches_sequence)))#將matches_sequence中的所有U點做成矩陣，用於求出新的V
            U = np.concatenate((U_X,U_Y,ones),axis=0)#將將中的所有U點做成矩陣，用於求出新的V
            
            
            V_X = np.array([v_list[:,0]])#將matches_sequence中的所有V點做成矩陣，用於與HU求出的新V相減得出影像的匹配程度
            V_Y = np.array([v_list[:,1]])#將matches_sequence中的所有V點做成矩陣，用於與HU求出的新V相減得出影像的匹配程度
            ones = np.ones((1,len(matches_sequence)))#將matches_sequence中的所有V點做成矩陣，用於與HU求出的新V相減得出影像的匹配程度
            V = np.concatenate((V_X,V_Y,ones),axis=0)#將matches_sequence中的所有V點做成矩陣，用於與HU求出的新V相減得出影像的匹配程度
            V_new = np.dot(H,U)#求出新V，將與原圖的V做比較
            V_new = np.divide(V_new, V_new[-1,:])#求出新V，將與原圖的V做比較
            
            err  = np.abs(V_new[:-1,:]-V[:-1,:])#新V與原V做比較得出差異
            err_sum = err[0]+err[1]#將其X與Y加在一起，也就是X+Y小於threshold才算是在合格內。若只有X或只有Y小於threshold，相當於一個點的X值在範圍內但Y沒有，那麼點就等於跑掉了。
            threshold_pass = np.where(err_sum< threshold )#err中所有小於threshold的位置
            threshold_pass_num = len(threshold_pass[0])#取得通過的點的總數
            
            if threshold_pass_num > threshold_pass_max:#若總數(threshold_pass_num )大於先前的loop中的總數(threshold_pass_max)，則更新threshold_pass_max，同時拿到當下的H當成最佳H
                threshold_pass_max = threshold_pass_num#更新threshold_pass_max
                H_best = H#更新H
    
        
        # TODO: 3. chain the homographies
        last_best_H = np.dot(last_best_H,H_best)
        # TODO: 4. apply warping
        out =warping(im2, dst, last_best_H, 0, h_max, w0+10,  w1, direction='b')
        print(last_best_H)
    
    return out

if __name__ == "__main__":
    # ================== Part 4: Panorama ========================
    # TODO: change the number of frames to be stitched
    FRAME_NUM = 3
    imgs = [cv2.imread('../resource/frame{:d}.jpg'.format(x)) for x in range(1, FRAME_NUM + 1)]
    output4 = panorama(imgs)
    cv2.imwrite('test2.png',output4)