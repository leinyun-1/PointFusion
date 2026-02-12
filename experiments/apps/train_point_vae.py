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
#import open3d as o3d

from dataset.pf_dataset import PointVaeDataset
from model.point_vae import PointVae
from model.options import parse_config
from model.geo_util import safe_mkdir,save_samples_truncted_prob


def train(opt):
    np.random.seed(int(time.time()))
    random.seed(int(time.time()))
    torch.manual_seed(int(time.time()))

    cuda = torch.device('cuda:%s'%opt.gpu_ids[0])
    log = SummaryWriter(opt.log_path)
    
    ##
    net = PointVae().to(device=cuda)
    optimizerG = torch.optim.Adam(net.parameters(), lr=opt.learning_rate)

    if opt.model_path is not None and os.path.exists(opt.model_path):
        net.load_state_dict(torch.load(opt.model_path,map_location=cuda),strict=False)
        print("loading net finished")

        
    ##
    train_dataset = PointVaeDataset(opt,mode='train')
    test_dataset = PointVaeDataset(opt,mode='test')
    train_dataloader = DataLoader(train_dataset,batch_size=opt.batch_size,shuffle=False,num_workers=opt.num_threads,pin_memory=True)
    test_dataloader = DataLoader(test_dataset,batch_size=opt.batch_size,shuffle=False,pin_memory=True)
    print("train data size: ",len(train_dataloader))
    print("test data size: ",len(test_dataloader))
    ##


    opt_log = os.path.join(opt.savepath, 'opt.txt')
    with open(opt_log, 'w') as outfile:
        outfile.write(json.dumps(vars(opt), indent=2))

    print("-----------training start-------------\n")
    print(str(opt.num_epoch)+"epochs for training\n")

    total_iters = 0
    min_loss = 1000
    best_epoch = 0

    for epoch in range(opt.num_epoch):
        train_bar = tqdm(enumerate(train_dataloader))
        iter_data_time = time.time()

        for bid,b_data in train_bar:
            # if  b_data['empty'][0]:
            #     continue
            net.train()
            ## data to device
            for key in b_data:
                if torch.is_tensor(b_data[key]):
                    b_data[key] = b_data[key].to(device=cuda)
                elif key == 'image' or key == 'normal' or key == 'mask':
                    for view in range(opt.view_num):  
                        b_data[key][view] =  b_data[key][view].to(device=cuda)
            

            iter_start_time = time.time()
            res,loss = net.forward(b_data)
            optimizerG.zero_grad()
            loss.backward()
            optimizerG.step()

            total_iters += 1 
            log.add_scalar('loss', loss.item() , total_iters)

            iter_net_time = time.time()

            if total_iters % opt.freq_plot == 0:
                descrip = 'Name: {0} | Epoch: {1} | Best Epoch:{2} | {3}/{4} | Err: {5:.06f} |  dataT: {6:.05f} | netT: {7:.05f} | total iter:{8}'.format(
                    opt.name, epoch, best_epoch, bid, len(train_dataloader), loss.item(), 
                    iter_start_time - iter_data_time,
                    iter_net_time - iter_start_time,
                        total_iters )
                train_bar.set_description(descrip)

            if total_iters % opt.freq_save_ply == 0:
                # vertices = y.squeeze(0).detach().cpu().numpy()
                # point_cloud = o3d.geometry.PointCloud()
                # point_cloud.points = o3d.utility.Vector3dVector(vertices)
                # o3d.io.write_point_cloud(opt.savepath+"/rencon_point_cloud.ply", point_cloud)
                save_path = '/home/leinyun/winshare/pred.ply'
                save_path_gt = '/home/leinyun/winshare/gt.ply'
                r = res[0].cpu()
                points = b_data['qry_pts'][0].cpu()
                labels = b_data['labels'][0].cpu()
                save_samples_truncted_prob(save_path, points.detach().numpy(), r.detach().numpy())
                save_samples_truncted_prob(save_path_gt, points.detach().numpy(), labels.detach().numpy())




            iter_data_time = time.time()

    
        if epoch % opt.freq_test == 0 :
            net.eval()
            with torch.no_grad():
                test_loss = 0
                test_iter = 0
                for bid, b_data in tqdm(enumerate(test_dataloader)):

                    for key in b_data:
                        if torch.is_tensor(b_data[key]):
                            b_data[key] = b_data[key].to(device=cuda)
                        elif key == 'image' or key == 'normal' or key == 'mask':
                            for view in range(opt.view_num):  
                                b_data[key][view] =  b_data[key][view].to(device=cuda)

                    y,loss = net.forward(b_data)
                    test_loss = test_loss + loss
                    test_iter += 1
                
                test_loss = test_loss / test_iter
                log.add_scalar('test_loss', test_loss, total_iters)

                if test_loss < min_loss:
                    min_loss = test_loss
                    best_epoch = epoch
                    print("saving weights")
                    torch.save(net.state_dict(), '%s/model/netG_best' % (opt.savepath))
                
                torch.save(net.state_dict(),'%s/model/net_epoch_%d' % (opt.savepath,epoch))


    log.close()     



if __name__ == '__main__':
    opt = parse_config()
    time_now = time.strftime("%Y%m%d_%H%M")
    load_size = opt.load_size
    num_view = opt.view_num
    topic = opt.topic

    opt.savepath = opt.savepath + '/'+ topic  
    opt.log_path = opt.savepath + '/log/'
    safe_mkdir(opt.savepath)
    train(opt)
