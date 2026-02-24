# import os
# os.chdir('/remote-home/gwsun/mspd/graduate/')
import models.pdnew as pd
import numpy as np
import models.pdmt as pdmt
from tqdm import tqdm
def get_batch_obj(arr:np.array, source:np.array, obj:int=1, integer:bool=True):
    # batchsize = arr.shape[0]
    # degree = arr.shape[1] / 2
    if arr.dtype != int:
        arr = (arr * 1000).astype(int)

    w1, w2 = 0.5, 0.5
    if obj == 2:
        w1,w2=0.25,0.75 
    elif obj == 3:
        w1,w2=0.75,0.25
    elif obj < 1:
        w1, w2 = obj, 1-obj
    ans = []
    for coo, s in zip(arr, source):
        s = s.tolist()
        # if len(s) < 3:
        #     s.extend([0] * (3 - len(s)))
        coo = coo.reshape(-1)
        a = pd.solve_single(coo, s, False)
        minObj = 1e9
        for w, s in a:
            minObj = min(minObj, w1*w + w2*s)
        ans.append(minObj if not integer else minObj / 1000)
    return ans

def get_batch_wl_skew(arr:np.array, source:np.array, obj:int=1, integer:bool=True):
    # batchsize = arr.shape[0]
    # degree = arr.shape[1] / 2
    if arr.dtype != int:
        arr = (arr * 1000).astype(int)

    w1, w2 = 0.5, 0.5
    if obj == 2:
        w1,w2=0.25,0.75 
    elif obj == 3:
        w1,w2=0.75,0.25
    elif obj < 1:
        w1, w2 = obj, 1-obj
    ans_WL, ans_Skew, ans_obj = [], [], []
    for coo, s in zip(arr, source):
        s = s.tolist()
        # if len(s) < 3:
        #     s.extend([0] * (3 - len(s)))
        coo = coo.reshape(-1)
        a = pd.solve_single(coo, s, False)
        minObj = 1e9
        minWL,minSkew = 1e9, 1e9
        for w, s in a:
            if minObj > w1*w + w2*s:
                minObj = w1*w + w2*s
                minWL = w
                minSkew = s
        ans_WL.append(minWL)
        ans_Skew.append(minSkew)
        ans_obj.append(minObj)
    return ans_WL, ans_Skew, ans_obj

def getDist(a, b, c, d):
    return abs(a-c) + abs(b-d)

#obj可以直接输入为w1
def get_batch_wl_skew_mt(arr:np.array, source:np.array, obj, integer:bool=True):  # 按整数操作, 返回的是小数
    if arr.dtype != int:
        arr = (arr * 1000).astype(int)
    if arr.dtype != int:
        print("array type error!")
        exit(0)
    w1, w2 = 0.5, 0.5
    if obj == 2:
        w1,w2=0.25,0.75 
    elif obj == 3:
        w1,w2=0.75,0.25
    elif obj < 1:
        w1, w2 = obj, 1-obj
    batch = arr.shape[0]
    stt = pdmt.STT(64)
    source = source.tolist()
    ans = stt.solve_batch(arr.reshape(batch, -1), source, obj, False)  # return WL and skew, obj can be interger[1,2,3] or float le 1.
    ans = np.array(ans)
    ans_WL = ans[:, 0] / 1000
    ans_Skew = ans[:, 1] / 1000
    ans_obj = ans_WL * w1 + ans_Skew * w2
    return ans_WL, ans_Skew, ans_obj

def get_batch_PD_wl_skew(arr:np.array, integer:bool=True):  # 输入必须是整数
    # if not np.issubdtype(arr.dtype, np.integer):
    #     print(arr.type, '*1000')
    #     arr = (arr * 1000).astype(int)
    ans_WL, ans_Skew = [], []
    for coo in tqdm(arr):
        coo = coo.reshape(-1)
        a = pd.solve_single(coo, [], False) # 11*2
        a = np.array(a).T
        ans_WL.append(a[0].tolist())
        ans_Skew.append(a[1].tolist())
    return np.array(ans_WL).mean(0), np.array(ans_Skew).mean(0)
    #return np.array(ans_WL), np.array(ans_Skew)


#单网络作图
def get_batch_PD_wl_skew_draw(arr:np.array, integer:bool=True):  # 输入必须是整数
    # if not np.issubdtype(arr.dtype, np.integer):
    #     print(arr.type, '*1000')
    #     arr = (arr * 1000).astype(int)
    ans_WL, ans_Skew = [], []
    for coo in tqdm(arr):
        coo = coo.reshape(-1)
        a = pd.solve_single(coo, [], False) # 11*2
        a = np.array(a).T
        ans_WL.append(a[0].tolist())
        ans_Skew.append(a[1].tolist())
    return np.array(ans_WL), np.array(ans_Skew)
    #单网络下两种return 没有区别
    #return np.array(ans_WL).mean(0), np.array(ans_Skew).mean(0)

def get_batch_wl_skew_draw(arr:np.array, source:np.array, obj:int=1, integer:bool=True):
    # batchsize = arr.shape[0]
    # degree = arr.shape[1] / 2
    if arr.dtype != int:
        arr = (arr * 1000).astype(int)

    w1, w2 = 0.5, 0.5
    if obj == 2:
        w1,w2=0.25,0.75 
    elif obj == 3:
        w1,w2=0.75,0.25
    elif obj < 1:
        w1, w2 = obj, 1-obj
    ans_WL, ans_Skew, ans_obj = [], [], []
    for coo, s in zip(arr, source):
        s = s.tolist()
        # if len(s) < 3:
        #     s.extend([0] * (3 - len(s)))
        coo = coo.reshape(-1)
        a = pd.solve_single(coo, s, False)
        minObj = 1e9
        minWL,minSkew = 1e9, 1e9
        miniWL=[]
        miniSkew=[]
        for w, s in a:
            miniWL.append(w)
            miniSkew.append(s)
            if minObj > w1*w + w2*s:
                minObj = w1*w + w2*s
        ans_WL.append(miniWL)
        ans_Skew.append(miniSkew)
        ans_obj.append(minObj)
    return ans_WL, ans_Skew, ans_obj
# arr = np.random.rand(3, 6)
# print(arr)
# source = np.array([[1,2], [1,2], [1,2]])
# a = get_batch_obj(arr, source, 1, True)
# print(a)
# print(getDist(arr[0][0], arr[0][1], arr[0][2], arr[0][3]))
# print(getDist(arr[0][0], arr[0][1], arr[0][4], arr[0][5]))

# arr = np.array([[1,2,3,4,5,6],[7,8,9,1,2,3],[7,8,9,1,2,3],[7,8,9,1,2,3],[7,8,9,1,2,3],[7,8,9,1,2,3]])
# s = np.array([[1,2],[1,0],[1,0],[1,0],[1,0],[1,0]])
# print(get_batch_wl_skew_mt(arr,s,1))
# print(get_batch_wl_skew_mt(arr,s,1))


#更灵活的输入

def get_batch_wl_skew_draw_w(arr:np.array, source:np.array, w1, integer:bool=True):
    # batchsize = arr.shape[0]
    # degree = arr.shape[1] / 2
    if arr.dtype != int:
        arr = (arr * 1000).astype(int)

    w2=1-w1
    ans_WL, ans_Skew, ans_obj = [], [], []
    for coo, s in zip(arr, source):
        s = s.tolist()
        # if len(s) < 3:
        #     s.extend([0] * (3 - len(s)))
        coo = coo.reshape(-1)
        a = pd.solve_single(coo, s, False)
        minObj = 1e9
        minWL,minSkew = 1e9, 1e9
        miniWL=[]
        miniSkew=[]
        for w, s in a:
            miniWL.append(w)
            miniSkew.append(s)
            if minObj > w1*w + w2*s:
                minObj = w1*w + w2*s
        ans_WL.append(miniWL)
        ans_Skew.append(miniSkew)
        ans_obj.append(minObj)
    return ans_WL, ans_Skew, ans_obj

if __name__ == '__main__':
    
    arr = np.array([[1,2,3,4,5,6],[7,8,9,1,2,3],[7,8,9,1,2,3],[7,8,9,1,2,3],[7,8,9,1,2,3],[7,8,9,1,2,3]])
    print(get_batch_PD_wl_skew)