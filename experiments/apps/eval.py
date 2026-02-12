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
import pickle
from torch.utils.tensorboard import SummaryWriter

from dataset.pf_dataset import PointFusionDataset
from model.Diffusion import ConditionalPointCloudDiffusionModel
from model.options import parse_config
from model.geo_util import safe_mkdir,save_obj_cloud

def eval(opt):
    np.random.seed(int(time.time()))
    random.seed(int(time.time()))
    torch.manual_seed(int(time.time()))

    opt_log = os.path.join(opt.savepath, 'opt.txt')
    with open(opt_log, 'w') as outfile:
        outfile.write(json.dumps(vars(opt), indent=2))

    cuda = torch.device('cuda:%s'%opt.gpu_ids[0])
    ##
    net = ConditionalPointCloudDiffusionModel(cuda,opt).to(device=cuda)

    if opt.model_path is not None and os.path.exists(opt.model_path):
        net.load_state_dict(torch.load(opt.model_path,map_location=cuda),strict=False)
        print("------------------loading net finished---------------------")

    test_dataset = PointFusionDataset(opt,opt.dataroot,view_num=opt.view_num,yaw_list=opt.yaw_list,maxres=opt.load_size,mode='inference')
    test_dataloader = DataLoader(test_dataset,batch_size=opt.batch_size,shuffle=False,pin_memory=True)
    test_dataloader = iter(test_dataloader)

    all_num = len(test_dataset)  # all = len(subs) * pids

    for sid in tqdm(range(all_num//opt.patch_nums)):
        cloud = []
        for bid in tqdm(range(opt.patch_nums // opt.batch_size)):
            b_data = next(test_dataloader)
            net.eval()
            ## data to device
            for key in b_data:
                if torch.is_tensor(b_data[key]):
                    b_data[key] = b_data[key].to(device=cuda)
                elif key == 'image' or key == 'normal' or key == 'mask':
                    #print("type: ",key," :  ",type(b_data[key]))
                    for view in range(opt.view_num):  
                        b_data[key][view] =  b_data[key][view].to(device=cuda)
                        #print(type(b_data[key][view]))
            
            x_0 = net.forward(b_data,mode='sample')
            # lc = b_data['local_center'].unsqueeze(1)
            # scale = b_data['scale'].unsqueeze(1)
            # x_0 = x_0 * scale + lc
            
            cloud.append(x_0.flatten(0,1))

        
        cloud = torch.cat(cloud,dim=0) # N*3
        cloud = cloud.detach().cpu().numpy()
        savepath = os.path.join(opt.savepath+'/cloud/', b_data['name'][0]+'.obj') 
        save_obj_cloud(savepath,cloud)


if __name__ == '__main__':
    opt = parse_config()
    time_now = time.strftime("%Y%m%d_%H%M")
    load_size = opt.load_size
    num_view = opt.view_num
    topic = opt.topic

    opt.savepath = opt.savepath + '/val' + '/'+ topic #+ str(load_size) + '_'+ str(num_view)#+ '_' + time_now 
    opt.log_path = opt.savepath + '/log/'
    safe_mkdir(opt.savepath,mode='demo')
    eval(opt)

        




        