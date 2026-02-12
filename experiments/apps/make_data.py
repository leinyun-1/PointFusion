import numpy as np
import trimesh
import os
from  tqdm import  tqdm
from pysdf import SDF

def save_obj_cloud(mesh_path, verts):
    file = open(mesh_path, 'w')

    for v in verts:
        file.write('v %.4f %.4f %.4f\n' % (v[0], v[1], v[2]))
    
    file.close()

def make_srf_sample_pts():
    #root = '/nfsdata/datasets/3DHuman/MVHuman_DATASET/THuman2/mesh'
    root = '/home/leinyun/winshare_1/dataset/Thuman2.1_norm'
    #smplx_root = '/home/leinyun/winshare_1/dataset/Thuman2.1_smplx_norm'
    out_dir = '/home/leinyun/winshare_1/dataset/thuman2_srf_sample'
    #out_dir_1 = '/home/leinyun/winshare_1/dataset/thuman2_qry_sample'
    #out_dir_2 = '/home/leinyun/winshare_1/dataset/thuman2_smplx_srf_sample'

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    # if not os.path.exists(out_dir_1):
    #     os.makedirs(out_dir_1)
    # if not os.path.exists(out_dir_2):
    #     os.makedirs(out_dir_2)

    subs_list = os.listdir(root)

    num_points = 163840
    num_points_smplx_srf = 512
    num_sample_inout = 100000
    sigma = 0.01

    for sub in tqdm(subs_list[1:1000]):


        mesh_path = os.path.join(root,sub,sub+'.obj')
        mesh = trimesh.load(mesh_path)
        #f = SDF(mesh.vertices,mesh.faces)
        # mesh_vts = mesh.vertices

        # smplx_mesh_path = os.path.join(smplx_root,sub,'mesh_smplx.obj')
        # smplx_mesh = trimesh.load(smplx_mesh_path)
        # smplx_vts = smplx_mesh.vertices
        # face_vts = smplx_vts[:1024]
        # body_vts = smplx_vts[1024:8024]
        # others = smplx_vts[8024:]
        
        out_dir_sub = os.path.join(out_dir,sub+'.npz')
        #out_dir_sub_1 = os.path.join(out_dir_1,sub+'.npz')
        #out_dir_sub_2 = os.path.join(out_dir_2,sub+'.npz')



        point_cloud,face_indices = trimesh.sample.sample_surface(mesh, num_points)
        normals = mesh.face_normals[face_indices]
        point_cloud = np.concatenate([point_cloud,normals],axis=1)
        np.savez_compressed(out_dir_sub,array=point_cloud)
        
        #smplx_point_cloud = np.concatenate([smplx_vts[::21],smplx_vts[::805][:-1]])
        # smplx_point_cloud = np.concatenate([face_vts[::8],body_vts[::22],others[::38][::-1]])
        # print(len(smplx_point_cloud))
        #np.savez_compressed(out_dir_sub_2,array=smplx_vts)


        # sample_points = np.zeros((3 * num_sample_inout, 3))
        # radius_list = [sigma, sigma * 2, sigma * 4]
        # for i in range(3):
        #     d = 1 * num_sample_inout
        #     surface_points, _ = trimesh.sample.sample_surface(mesh, 1 * num_sample_inout)
        #     sample_points[i * d:(i + 1) * d, :] = surface_points + np.random.normal(
        #         scale=radius_list[i], size=(1 * num_sample_inout, 3))
        # random_points = np.random.rand(1 * num_sample_inout, 3) * np.array([2,2,2]) + np.array([-1,-1,-1])
        # sample_points = np.concatenate([sample_points,random_points])
        # np.random.shuffle(sample_points)
        # # label = mesh.contains(sample_points)[:,None]
        # label = f(sample_points)[:,None]
        # print(label.shape)
        # sample_points = np.concatenate([sample_points,label],axis=-1)
        # np.savez_compressed(out_dir_sub_1,array = sample_points)


def make_train_txt():
    with open("/home/leinyun/code/CraftsMan3D/craftsman/data/test.txt", "w") as file:
        for i in range(950,1000):
            file.write("{:04d}\n".format(i))






if __name__ == '__main__':
    #make_srf_sample_pts()
    make_train_txt()