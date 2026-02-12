import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import time
import json
import random
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
from skimage import measure
import pickle
from torch.utils.tensorboard import SummaryWriter
#import open3d as o3d

from dataset.pf_dataset import PointFusionDataset
from model.point_vae import PointVae
from model.options import parse_config
from model.geo_util import *


def train(opt):
    np.random.seed(int(time.time()))
    random.seed(int(time.time()))
    torch.manual_seed(int(time.time()))

    cuda = torch.device('cuda:%s'%opt.gpu_ids[0])
    
    ##
    net = PointVae().to(device=cuda)
    if opt.model_path is not None and os.path.exists(opt.model_path):
        net.load_state_dict(torch.load(opt.model_path,map_location=cuda),strict=False)
        print("loading net finished")

        
    ##
    test_dataset = PointFusionDataset(opt,opt.dataroot,view_num=opt.view_num,yaw_list=opt.yaw_list,maxres=opt.load_size,mode='test')
    test_dataloader = DataLoader(test_dataset,batch_size=opt.batch_size,shuffle=False,pin_memory=True)
    print("test data size: ",len(test_dataloader))
    ##


    opt_log = os.path.join(opt.savepath, 'opt.txt')
    with open(opt_log, 'w') as outfile:
        outfile.write(json.dumps(vars(opt), indent=2))

    
    def eval_func(points):
        # print(points.shape)
        points = np.expand_dims(points, axis=0)
        samples = torch.from_numpy(points).to(device=cuda).float().permute(0,2,1)
        pred = net.query(samples)[0,:,0]
        return pred.detach().cpu().numpy()


    test_bar = tqdm(enumerate(test_dataloader))


    for bid,b_data in test_bar:
        # if  b_data['empty'][0]:
        #     continue
        net.eval()
        ## data to device
        for key in b_data:
            if torch.is_tensor(b_data[key]):
                b_data[key] = b_data[key].to(device=cuda)
            elif key == 'image' or key == 'normal' or key == 'mask':
                for view in range(opt.view_num):  
                    b_data[key][view] =  b_data[key][view].to(device=cuda)
        

        with torch.no_grad():
            net.encoding(b_data['pc'])

            resolution = 512
            b_min = np.array([-1,-1,-1])
            b_max = np.array([1,1,1])
            coords, mat = create_grid(resolution, resolution, resolution,
                            b_min, b_max)
                        
            # Then we evaluate the grid
            if opt.use_octree:
                sdf = eval_grid_octree(coords, eval_func, num_samples=8000)
            else:
                sdf = eval_grid(coords, eval_func, num_samples=8000)

            # Finally we do marching cubes
            #try:
            verts, faces, normals, values = measure.marching_cubes(sdf, 0.5)
            # transform verts into world coordinate system
            verts = np.matmul(mat[:3, :3], verts.T) + mat[:3, 3:4]
            verts = verts.T

            mesh_path = os.path.join(opt.savepath,b_data['name'][0] + '_recon.obj')
            save_obj_mesh(mesh_path,verts,faces)

            _,xyz = net.latent
            xyz  = xyz[0].detach().cpu().numpy() # n*3
            mesh_path = os.path.join(opt.savepath,b_data['name'][0] + '_latent.obj')
            save_obj_cloud(mesh_path,xyz)
            
            






if __name__ == '__main__':
    opt = parse_config()
    time_now = time.strftime("%Y%m%d_%H%M")
    load_size = opt.load_size
    num_view = opt.view_num
    topic = opt.topic

    opt.savepath = opt.savepath + '/val/'+ topic +  '_' + time_now 
    opt.log_path = opt.savepath + '/log/'
    safe_mkdir(opt.savepath)
    train(opt)
