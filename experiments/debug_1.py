# import torch
# from model.pvcnn.pvcnn_plus_plus import PVCNN2PlusPlus
# from model.pvcnn.pvcnn import PVCNN2,PVCNN2Half
from model.geo_util import *


# def test_pvcnnpp():
#     emdim = 64
#     out_ch = 3
#     in_ch = 67

#     net = PVCNN2PlusPlus(
#     embed_dim=emdim,
#     num_classes=out_ch,
#     extra_feature_channels=(in_ch - 3),
#     ).cuda()

#     x = torch.randn(1,67,2048).cuda()
#     t = torch.randn(1).cuda()
#     y = net(x,t)
#     print(y.shape)

# def test_pvcnn():
#     emdim = 64
#     out_ch = 3

#     net = PVCNN2(
#         num_classes=out_ch, 
#         embed_dim=emdim, 
#         extra_feature_channels=(emdim - 3)
#     ).cuda()


#     x = torch.randn(1,64,2048).cuda()
#     t = torch.randn(1).cuda()
#     y = net(x,t)
#     print(y.shape)


# def test_pvcnn_half():
#     emdim = 64
#     out_ch = 256

#     net = PVCNN2Half(
#         num_classes=out_ch, 
#         extra_feature_channels=(emdim - 3)
#     ).cuda()
#     # 还需要一个简单的mlp来升维度


#     x = torch.randn(4,64,16384).cuda()
#     for i in range(100):
#         y = net(x)
#         print(y.shape)
#         loss = y.sum()
#         loss.backward()
        
# def test_simple_model():
#     from model.simple.simple_model import SimpleNotimePointModel

#     embed_dim = 64
#     net = SimpleNotimePointModel(num_classes=embed_dim, # out_ch
#                                  embed_dim= 0, # time_emd 
#                                  extra_feature_channels= 0, 
#                                  num_layers=3).cuda()  # 该网络职责是将初始无特征点云进行特征化
    
#     x = torch.randn(1,3,1024).cuda()
#     y = net(x)
#     print(y.shape)

# def test_pvcnnhpp():
#     from model.pvcnn.pvcnn_plus_plus import PVCNN2HalfPlusPlus

#     net = PVCNN2HalfPlusPlus(
#             embed_dim=64,
#             num_classes=256,
#             extra_feature_channels=(64 - 3),
#     ).cuda()  #从工程上说，这个网络满足我对点云encoder的需要

#     x = torch.randn(1,3,16384).cuda()
#     for i in range(100):
#         y,xyz = net(x)  # (B,C,M) (B,3,M)
#         print(y.shape)
#         print(xyz.shape)
#         loss = y.sum()
#         loss.backward()

# def test_point_vae():
#     from model.point_vae import PointVae
    
#     net = PointVae().cuda()

#     data = {
#         'pc': torch.randn(1,16384,3).cuda(),
#         'labels': torch.randn(1,4096*4,1).cuda(),
#         'qry_pts': torch.randn(1,4096*4,3).cuda()
#     }

#     res,loss = net(data)
#     print(res.shape)

def test_srf_sample():
    import trimesh
    mesh_path = '/nfsdata/datasets/3DHuman/MVHuman_DATASET/THuman2/mesh/0421/0421.obj'
    mesh = trimesh.load(mesh_path)
    point_cloud,_ = trimesh.sample.sample_surface(mesh, 163840)
    save_path = '/home/leinyun/winshare/0421_8192.obj'
    save_obj_cloud(save_path,point_cloud[:8192])

def test_smplx_srf_sample():
    import trimesh
    sample_path = '/home/leinyun/winshare_1/dataset/thuman2_smplx_srf_sample/0000.npz'
    data = np.load(sample_path)['array']
    save_path = '/home/leinyun/winshare/qry_sample.obj'
    save_obj_cloud(save_path,data)

def test_qry_sample():
    sample_path = '/home/leinyun/winshare_1/dataset/thuman2_srf_sample/0999.npz'
    data = np.load(sample_path)['array']
    print(data.shape)
    # pts = data[:,:3]
    # sdf = data[:,4:5]
    # sdf = sdf > 0
    # save_path = '/home/leinyun/winshare/srf_sample.ply'
    # save_samples_truncted_prob(save_path,pts,sdf)



if __name__ == "__main__":
    #test_pvcnnpp()
    #test_pvcnn()
    #test_pvcnn_half()
    #test_simple_model()
    #test_pvcnnhpp()
    #test_point_vae()
    #test_srf_sample()
    #test_smplx_srf_sample()
    test_qry_sample()
