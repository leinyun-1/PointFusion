import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
#ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


import inspect
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_pndm import PNDMScheduler
from diffusers import ModelMixin
# from pytorch3d.implicitron.dataset.data_loader_map_provider import FrameData
# from pytorch3d.renderer.cameras import CamerasBase
# from pytorch3d.structures import Pointclouds
from torch import Tensor
from tqdm import tqdm

from .geo_util import  get_custom_betas
#from .Point_network import PointCloudModel
from .point_cloud_model import PointCloudModel
#from .projection_model import ConditionModel


class ConditionalPointCloudDiffusionModel(ModelMixin):  # 这个类的意义，承担了具体的diffusion行为。预测器已经被实现。
    
    def __init__(self,device,opt):
        super(ConditionalPointCloudDiffusionModel,self).__init__()

        dtype = torch.float32
        self.args = opt
        beta_start = opt.beta_start
        beta_end = opt.beta_end
        beta_schedule = opt.beta_schedule
        predictor_input_channel = opt.predictor_inchannel #(3+condition)
        num_points = opt.num_points
        

        # Create diffusion model schedulers which define the sampling timesteps
        scheduler_kwargs = {}
        if beta_schedule == 'custom':
            scheduler_kwargs.update(dict(trained_betas=get_custom_betas(beta_start=beta_start, beta_end=beta_end)))  # 难道需要一个β序列，为什么不能根据t直接计算
        else:
            scheduler_kwargs.update(dict(beta_start=beta_start, beta_end=beta_end, beta_schedule=beta_schedule))
        self.schedulers_map = {
            'ddpm': DDPMScheduler(**scheduler_kwargs, clip_sample=False),
            'ddim': DDIMScheduler(**scheduler_kwargs, clip_sample=False), 
            'pndm': PNDMScheduler(**scheduler_kwargs), 
        }
        self.scheduler = self.schedulers_map['ddpm']  # this can be changed for inference

        # Create point cloud model for processing point cloud at each diffusion step
        # self.point_cloud_model = PointCloudModel(  # 该模型的职责，只看到n*c和t
        #     device = device,
        #     dtype = dtype,
        #     input_channels = predictor_input_channel,
        #     output_channels = 3,
        #     n_ctx = num_points,
        #     width = 256, #512(before 20240602)
        #     layers = 24, #12 (before 20240602)
        #     heads = 8,
        #     init_scale = 0.25,
        #     time_token_cond= True
        # )

        self.point_cloud_model = PointCloudModel(
            model_type='pvcnnplusplus',
            embed_dim=128,
            in_channels=predictor_input_channel,
            out_channels=3,
        )



        #self.condition_net = ConditionModel()

        ### 预测器，condition，采样器，此三者为diffusion的职责和需要直接负责的三个东西。

    def forward_train(self, b_data):  # 其实通过这个命名可以看到该类的forward职责被分化了，forward train是训练使用，forward sample是反向过程使用
        pc = b_data['pc']
        # camera = b_data['calib']
        # image_rgb = b_data['image']
        # mask = b_data['mask']
        # local_center = b_data['local_center']
        # scale = b_data['scale']
        return_intermediate_steps: bool = False 

        # Normalize colors and convert to tensor
        #x_0 = self.point_cloud_to_tensor(pc, normalize=True, scale=True)  #上张、上机不应该是model的职责，疑惑。实际上本model正是我认为应当承担diffusion
        x_0 = pc
        B, N, D = x_0.shape                                               # 职责的类，管理着加噪去噪过程、采样器、预测器、timestep选择。

        # Sample random noise
        noise = torch.randn_like(x_0)  # 其输出居然不在-1到1之间？ 当然，这是正态分布，值域正负无穷

        # Sample random timesteps for each point_cloud
        timestep = torch.randint(0, self.scheduler.config.num_train_timesteps, (B,), 
            device=self.device, dtype=torch.long) 
        

        # Add noise to points
        x_t = self.scheduler.add_noise(x_0, noise, timestep) # 噪声多少和t有关就行
        # Conditioning
        # x_t_input = self.get_input_with_conditioning(x_t, camera=camera, 
        #     image_rgb=image_rgb, mask=mask, t=timestep)  # B*N*3 >  B*N*C
        #x_t_input = self.condition_net(x_t,image_rgb,camera,local_center,scale) # B*N*3 >  B*N*C
        x_t_input = x_t

        # Forward
        #print(x_t_input.shape)
        #noise_pred = self.point_cloud_model(x_t_input.permute(0,2,1), timestep).permute(0,2,1)  # B*N*3
        noise_pred = self.point_cloud_model(x_t_input, timestep)
        
        # Check
        if not noise_pred.shape == noise.shape:
            raise ValueError(f'{noise_pred.shape=} and {noise.shape=}')
        
        # Loss
        loss = F.mse_loss(noise_pred, noise)  # 网络的输出直接是loss，说明inference时会用self.point_cloud_model来做事

        # Whether to return intermediate steps
        if return_intermediate_steps:
            return loss, (x_0, x_t, noise, noise_pred)

        return loss

    @torch.no_grad()
    def forward_sample(self,b_data):
        # Optional overrides
        scheduler  =  None #'ddpm'
        # Inference parameters
        num_inference_steps  = self.args.num_inference_steps
        eta  = 0.0 # for DDIM
        # Whether to return all the intermediate steps in generation
        return_sample_every_n_steps  = -1
        # Whether to disable tqdm
        disable_tqdm  = False

        # camera=b_data['calib']
        # image_rgb=b_data['image']
        # mask=b_data['mask']
        # local_center = b_data['local_center']
        # scale = b_data['scale']

        # Get scheduler from mapping, or use self.scheduler if None
        scheduler = self.scheduler if scheduler is None else self.schedulers_map[scheduler]

        # Get the size of the noise
        N = self.args.num_points #num_points
        B = self.args.batch_size #if image_rgb is None else image_rgb[0].shape[0]
        D = 3 #+ (self.color_channels if self.predict_color else 0)
        device = self.device #if image_rgb is None else image_rgb.device
        
        # Sample noise
        x_t = torch.randn(B, N, D).to(device=self.device) # mbl; 

        # Set timesteps
        accepts_offset = "offset" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        extra_set_kwargs = {"offset": 1} if accepts_offset else {}
        scheduler.set_timesteps(num_inference_steps, **extra_set_kwargs) # 人们规定步数，但是每一步对应的t的具体的值，是可以设计的。

        # Prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]
        accepts_eta = "eta" in set(inspect.signature(scheduler.step).parameters.keys())
        extra_step_kwargs = {"eta": eta} if accepts_eta else {}

        # Loop over timesteps
        all_outputs = []
        return_all_outputs = (return_sample_every_n_steps > 0)
        progress_bar = tqdm(scheduler.timesteps.to(device), desc=f'Sampling ({x_t.shape})', disable=disable_tqdm)
        for i, t in enumerate(progress_bar):
            
            # Conditioning
            # x_t_input = self.get_input_with_conditioning(x_t, camera=camera,
            #     image_rgb=image_rgb, mask=mask, t=t)
            #x_t_input = self.condition_net(x_t,image_rgb,camera,local_center,scale)
            x_t_input = x_t
            
            # Forward
            #noise_pred = self.point_cloud_model(x_t_input.permute(0,2,1), t.reshape(1).expand(B)).permute(0,2,1)
            noise_pred = self.point_cloud_model(x_t_input, t.reshape(1).expand(B))

            # Step
            x_t = scheduler.step(noise_pred, t, x_t, **extra_step_kwargs).prev_sample # 这一步是scheduler的职责，就舒服多了

            # Append to output list if desired
            if (return_all_outputs and (i % return_sample_every_n_steps == 0 or i == len(scheduler.timesteps) - 1)):
                all_outputs.append(x_t)

        # Convert output back into a point cloud, undoing normalization and scaling
        #output = self.tensor_to_point_cloud(x_t, denormalize=True, unscale=True)
        output = x_t
        if return_all_outputs:
            all_outputs = torch.stack(all_outputs, dim=1)  # (B, sample_steps, N, D)
            all_outputs = [self.tensor_to_point_cloud(o, denormalize=True, unscale=True) for o in all_outputs]
        
        return (output, all_outputs) if return_all_outputs else output

    def forward(self, batch , mode: str = 'train'):  # 职责划分的很清晰啊
        """A wrapper around the forward method for training and inference"""
        # if isinstance(batch, dict):  # fixes a bug with multiprocessing where batch becomes a dict
        #     batch = FrameData(**batch)  # it really makes no sense, I do not understand it
        if mode == 'train':
            return self.forward_train(
                batch
               ) 
        elif mode == 'sample':
            return self.forward_sample(
                batch
                ) 
        else:
            raise NotImplementedError()
        

if __name__ == '__main__':
    from model.options import parse_config
    from dataset.dataset import PointFusionDataset
    from torch.utils.data import DataLoader
    opt = parse_config()

    dataset = PointFusionDataset(opt,rootpath=opt.dataroot)
    dataloader = DataLoader(dataset,batch_size=1,shuffle=False)
    dataloader = iter(dataloader)

    #cuda = torch.device('cuda:%s'%opt.gpu_ids[0])
    cuda = torch.device('cpu')
    net = ConditionalPointCloudDiffusionModel(cuda,opt).to(device=cuda)
    net.train()

    b_data = next(dataloader)
    for key in b_data:
        if torch.is_tensor(b_data[key]):
            b_data[key] = b_data[key].to(device=cuda)
        elif key == 'image' or key == 'normal' or key == 'mask':
            for view in range(opt.view_num):  
                b_data[key][view] =  b_data[key][view].to(device=cuda)

    loss = net.forward(b_data,mode='train')
    print(loss)
