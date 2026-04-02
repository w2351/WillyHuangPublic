import numpy as np


def solve_homography(u, v):
    """
    This function should return a 3-by-3 homography matrix,
    u, v are N-by-2 matrices, representing N corresponding points for v = T(u)
    :param u: N-by-2 source pixel location matrices
    :param v: N-by-2 destination pixel location matrices
    :return:
    """
    N = u.shape[0]
    H = None

    if v.shape[0] is not N:
        print('u and v should have the same size')
        return None
    if N < 4:
        print('At least 4 points should be given')

    # TODO: 1.forming A
    A = [[0,0,0,0,0,0,0,0,0]]
    for i in range(0,v.shape[0]):
        equa1=[u[i,0],u[i,1],1,0,0,0,-u[i,0]*v[i,0],-u[i,1]*v[i,0],-v[i,0]]
        equa2=[0,0,0,u[i,0],u[i,1],1,-u[i,0]*v[i,1],-u[i,1]*v[i,1],-v[i,1]]
        A.append(equa1)
        A.append(equa2)
    A = np.array(A)
    A = np.array(A[1:,:])
    # TODO: 2.solve H with A
    U, S, V_Transpose = np.linalg.svd(A)
    h = V_Transpose[-1,:]#last column of V Transpose 
    H = h.reshape(3, 3)
    return H


def warping(src, dst, H, ymin, ymax, xmin, xmax, direction='b'):
    """
    Perform forward/backward warpping without for loops. i.e.
    for all pixels in src(xmin~xmax, ymin~ymax),  warp to destination
          (xmin=0,ymin=0)  source                       destination
                         |--------|              |------------------------|
                         |        |              |                        |
                         |        |     warp     |                        |
    forward warp         |        |  --------->  |                        |
                         |        |              |                        |
                         |--------|              |------------------------|
                                 (xmax=w,ymax=h)

    for all pixels in dst(xmin~xmax, ymin~ymax),  sample from source
                            source                       destination
                         |--------|              |------------------------|
                         |        |              | (xmin,ymin)            |
                         |        |     warp     |           |--|         |
    backward warp        |        |  <---------  |           |__|         |
                         |        |              |             (xmax,ymax)|
                         |--------|              |------------------------|

    :param src: source image
    :param dst: destination output image
    :param H:
    :param ymin: lower vertical bound of the destination(source, if forward warp) pixel coordinate
    :param ymax: upper vertical bound of the destination(source, if forward warp) pixel coordinate
    :param xmin: lower horizontal bound of the destination(source, if forward warp) pixel coordinate
    :param xmax: upper horizontal bound of the destination(source, if forward warp) pixel coordinate
    :param direction: indicates backward warping or forward warping
    :return: destination output image
    """

    h_src, w_src, ch = src.shape
    h_dst, w_dst, ch = dst.shape
    H_inv = np.linalg.inv(H)

    # TODO: 1.meshgrid the (x,y) coordinate pairs
    x_mesh, y_mesh = np.meshgrid(np.arange(xmin, xmax, 1), np.arange(ymin, ymax, 1))
    # TODO: 2.reshape the destination pixels as N x 3 homogeneous coordinate
    ones =  np.ones((1,(xmax-xmin)*(ymax-ymin)))
    x_list = x_mesh.reshape(1,(xmax-xmin)*(ymax-ymin))
    y_list = y_mesh.reshape(1,(xmax-xmin)*(ymax-ymin))
    UorV = np.concatenate((x_list, y_list, ones))
    
    if direction == 'b':
        # TODO: 3.apply H_inv to the destination pixels and retrieve (u,v) pixels, then reshape to (ymax-ymin),(xmax-xmin)
        new_x_y = np.dot(H_inv,UorV)
        new_x_y = np.divide(new_x_y, new_x_y[-1,:])#依照公式除上分母
        new_x_y = np.round(new_x_y).astype(int)
        
        src_y = new_x_y[1].reshape(ymax-ymin, xmax-xmin)  #np.round 四捨五入 找最近點
        src_x = new_x_y[0].reshape(ymax-ymin, xmax-xmin)  
        # TODO: 4.calculate the mask of the transformed coordinate (should not exceed the boundaries of source image)
        #因是將一整個矩形warping到src，所以會超出src的圖片範圍
        bool_mask_y = (0 < src_y) * (src_y < h_src)
        bool_mask_x = (0 < src_x) * (src_x < w_src)
        mask  = bool_mask_y * bool_mask_x
        # TODO: 5.sample the source image with the masked and reshaped transformed coordinates

        dst[y_mesh[mask], x_mesh[mask]] = src[src_y[mask], src_x[mask]]#等號左邊的座標中的像素質等於右邊座標中的像素值
        # TODO: 6. assign to destination image with proper masking


    elif direction == 'f':
        # TODO: 3.apply H to the source pixels and retrieve (u,v) pixels, then reshape to (ymax-ymin),(xmax-xmin)
        new_x_y = np.dot(H,UorV)
        new_x_y = np.divide(new_x_y, new_x_y[-1,:])
        # TODO: 4.calculate the mask of the transformed coordinate (should not exceed the boundaries of destination image)
        new_x_y_int = np.round(new_x_y).astype(int)
        # TODO: 5.filter the valid coordinates using previous obtained mask
        new_x_int = new_x_y_int[0].reshape(h_src,w_src)
        new_y_int = new_x_y_int[1].reshape(h_src,w_src)
        # TODO: 6. assign to destination image using advanced array indicing
        dst[new_y_int, new_x_int] = src#等號左邊的座標中的像素質等於右邊座標中的像素值


    return dst

