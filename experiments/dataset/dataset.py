import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


import torch
from  torch.utils.data import Dataset 
import numpy as np
import sys
import pickle
import torchvision.transforms as transforms
from PIL import Image
#import open3d as o3d
import trimesh
import smplx

from model.geo_util import create_grid,readobj



center_res = 1

class PointFusionDataset(Dataset):
    def __init__(self, args, rootpath, view_num=8,yaw_list=range(0,8) ,maxres=512, mode='train', use_init=True):
        self.args = args
        self.load_size = maxres
        self.root = rootpath
        self.view_num = view_num
        self.mode = mode
        self.ratio = 1
        self.use_init = use_init

        self.PARAM = os.path.join(self.root, 'ProjParams.pkl')
        self.camparam = self.readproj()

        self.subjects = self.get_subjects()

        self.yaw_list = yaw_list

        self.to_tensor = transforms.Compose([
            #transforms.Resize(self.load_size),  # crop之后图片尺寸是随机的，该句无法使用
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.SMPL = os.path.join(self.root,"../","../",'smplx')
        self.OBJ = os.path.join(self.root,'../../','mesh')

        self.pts_num_inbox = 4096

        self.patch_nums = args.patch_nums

        self.smplx_model = self.get_smplx_model()


    def get_smplx_model(self):
        model_path = 'dataset/SMPLX_NEUTRAL.npz'
        model_type = 'smplx'
        model = smplx.create(model_path, model_type=model_type, gender='neutral', ext='npz')
        return model



    def readproj(self):
        camparam_dict = {}
        param = pickle.load(open(self.PARAM,'rb'),encoding='iso-8859-1') 
        for (k,v) in param.items():
            camparam_dict[k] = v
        return camparam_dict
    

    def get_subjects(self):
        if self.mode == 'debug':
            return ['0428']
        # return sorted(list(set(all_subjects) - set(var_subjects)))
        if self.mode =='train':
            #train_subs_path = '/home/leinyun/soure_data/ifs/code/train.txt'
            train_subs_path = os.path.join(self.root,'train.txt')
            if os.path.isfile(train_subs_path):
                train_subjects = np.loadtxt(train_subs_path, dtype=str)
            return sorted(list(set(train_subjects)))
        elif self.mode == 'test':
            val_subs_path = '/home/leinyun/code/ifs/test.txt'
            if os.path.isfile(val_subs_path):
                val_subjects = np.loadtxt(val_subs_path, dtype=str)
            return sorted(list(set(val_subjects)))
        elif self.mode == 'inference' :
            test_subs_path = '/home/leinyun/code/ifs/test.txt'
            if os.path.isfile(test_subs_path):
                test_subjects = np.loadtxt(test_subs_path, dtype=str)
            return sorted(list(set(test_subjects)))
        else :
            raise NotImplementedError
        

    def get_render(self,subject,num_views,yid=0,local_center=None):
        view_ids = [self.yaw_list[(yid + len(self.yaw_list) // num_views * offset) % len(self.yaw_list)]
                    for offset in range(num_views)]
        calib_list = []
        img_list = []
        normal_list = []
        mask_list = []


        for view in view_ids:
            extrinsic = np.zeros([3,4])
            intrinsic = np.zeros([3,3])
            R = self.camparam[subject + '_' + str(view)]['R']
            t = self.camparam[subject + '_' + str(view)]['t'] 
            K = self.camparam[subject + '_' + str(view)]['K']
            intrinsic = K[0]
            intrinsic = np.copy(intrinsic)
            extrinsic[:,:3] = R
            extrinsic[:,3] = t
            extrinsic = np.copy(extrinsic)



            img_path = os.path.join(self.root,'image',subject+'_'+str(view)+'.png')
            normal_path = os.path.join(self.root,'normal',subject+'_'+str(view)+'_normal.png')
            mask_path = os.path.join(self.root,'mask',subject+'_'+str(view)+'_mask.png')

            img = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path).convert("RGB")
            normal = Image.open(normal_path).convert("RGB")

            render_list = [img,normal,mask]
            w,h= render_list[0].size
            for i, img in enumerate(render_list):
                render_list[i] = img.resize((self.load_size,self.load_size),Image.BILINEAR)  # 下采样或上采样到loadsize。
            intrinsic[0,:] = intrinsic[0,:] * (self.load_size / w)
            intrinsic[1,:] = intrinsic[1,:] * (self.load_size / h)

            ##
            intrinsic[1, :] *= -1.0
            intrinsic[1, 2] += self.load_size
            ##


            if self.mode == 'other':
                bbox = list(render_list[2].getbbox())
                factor = 16
                bbox[0] = (bbox[0]//factor)*factor
                bbox[1] = (bbox[1]//factor)*factor
                bbox[2] = (bbox[2]//factor + 1)*factor
                bbox[3] = (bbox[3]//factor + 1)*factor
                bbox = tuple(bbox)

                for i, img in enumerate(render_list):
                    render_list[i] = img.crop(bbox)
                intrinsic[0,-1] = intrinsic[0,-1] - bbox[0]
                intrinsic[1,-1] = intrinsic[1,-1] - bbox[1] 

            ### 通过空间块得到bbox对图像进行裁切.本质上来说，只是获得bbox的途径不同，和上面的crop的逻辑形状完全相同
            if 0:#self.mode == 'train' or self.mode=='test' or self.mode == 'inference':
                space_box = np.zeros((4,8))  # 空间块的八个顶点的齐次坐标
                local_samples = np.mgrid[:2,:2,:2]
                local_samples = local_samples.reshape(3,-1)
                local_samples = local_samples * (2/center_res) - 1/center_res + local_center  # 之前是0.1和0.05，错误的。
                space_box[:3,:] = local_samples
                space_box[3,:] = 1


                calib = np.matmul(intrinsic, extrinsic) # 3*4
                uv_box = np.matmul(calib,space_box) # 3*8
                uv_box = uv_box[:2,:] / uv_box[2,:] # 2*8
                bbox = [0,0,0,0]
                bbox[0],bbox[1] = np.min(uv_box,axis=1)
                bbox[2],bbox[3] = np.max(uv_box,axis=1)
                factor = 32
                bbox[0] = (bbox[0]//factor)*factor
                bbox[1] = (bbox[1]//factor)*factor
                #bbox[2] = (bbox[2]//factor + 1)*factor
                #bbox[3] = (bbox[3]//factor + 1)*factor
                bbox[2] = bbox[0] + 2048/center_res
                bbox[3] = bbox[1] + 2048/center_res
                bbox = tuple(bbox)
                for i, img in enumerate(render_list):
                    render_list[i] = img.crop(bbox)
                intrinsic[0,-1] = intrinsic[0,-1] - bbox[0]
                intrinsic[1,-1] = intrinsic[1,-1] - bbox[1] 


            img,normal,mask = render_list

            calib = torch.Tensor(np.matmul(intrinsic, extrinsic)).float()
            calib_list.append(calib)

            w,h = mask.size
            mask = torch.sum(torch.FloatTensor((np.array(mask).reshape((h, w, -1)))), dim=2) / 255
            mask[mask > 1] = 1.0
            mask_list.append(mask)

            # if view == 0:
            #     img.save("/home/leinyun/winshare/pf_debug.png")
            img = self.to_tensor(img) * mask.reshape(1, h, w)
            normal = self.to_tensor(normal) * mask.reshape(1, h, w)
            img_list.append(img)
            normal_list.append(normal)

        
        return {
            'image':img_list,
            'normal':normal_list,
            'mask': mask_list,
            'calib': torch.stack(calib_list,dim=0)
        }
    

    def get_box(self,subject,res):
        patch_length = 1
        local_center_sdf = 0
        empty = 0
        #l = res['b_max'].numpy() - res['b_min'].numpy()
        pid = res['pid']

        # if self.mode == 'train' or self.mode== 'test':
        #     #local_centers_dir = '/home/leinyun/soure_data/ifs/dataset/surface_centers'
        #     local_centers_dir = '/home/leinyun/winshare/dataset/Thuman2.1_pts_patch'
        #     local_centers = np.load(os.path.join(local_centers_dir,subject,str(pid)+'.npy'))

        # elif self.mode == 'inference':
        #     local_centers,_ =  create_grid(center_res,center_res,center_res, res['b_min'].numpy() + l / center_res /2 ,res['b_max'].numpy() - l / center_res /2) 
        #     local_centers = local_centers.reshape(3,-1).T # n*3
        #     local_centers_sdf = np.load(os.path.join('/home/leinyun/soure_data/ifs/dataset/local_centers_assert_48_16',subject,'local_centers_sdf.npy'))
        #     local_center_sdf = local_centers_sdf[pid*patch_length:(pid+1)*patch_length]


        #local_centers = local_centers[pid*patch_length:(pid+1)*patch_length,:][0]
        local_centers = np.zeros(3)

        # b_max = local_centers + l / center_res / 2
        # b_min = local_centers - l / center_res / 2
        # scale = l / center_res / 2
        scale = 1

        mesh_path = os.path.join(self.root,"../../",'mesh',subject,subject+'.obj')
        #mesh_path = os.path.join(self.root,subject,subject+'.obj')


        # mesh = o3d.io.read_triangle_mesh(mesh_path)
        # mesh.remove_duplicated_vertices()
        #vertices = mesh.vertices
        # point_cloud = o3d.geometry.PointCloud()
        # point_cloud.points = o3d.utility.Vector3dVector(vertices)
        # point_cloud = mesh.sample_points_uniformly(number_of_points=self.args.num_points)

        mesh = trimesh.load(mesh_path)
        point_cloud,_ = trimesh.sample.sample_surface(mesh, self.args.num_points)
        #cropped_point_cloud = point_cloud

        # cropping_box = o3d.geometry.AxisAlignedBoundingBox(min_bound=b_min, max_bound=b_max)
        # cropped_point_cloud = point_cloud.crop(cropping_box)


        # if len(cropped_point_cloud.points) <= self.args.num_points :
        #     pts = np.zeros((self.args.num_points,3))
        #     empty = 1
        #     local_centers = np.array([1,1,1])
        # else:
        #     empty = 0
        #     # print(len(cropped_point_cloud.points))
        #     # print(self.args.num_points)
        #     downsample_cropped_point_cloud = cropped_point_cloud.farthest_point_down_sample(self.args.num_points) # 指定2048采样出了1893，输入点数已经判断大于2048，除非输入点存在大量重合点。 该方法可能耗时较长,换成均匀采样后时间减少了2秒左右
        #     #downsample_cropped_point_cloud = cropped_point_cloud
        #     pts = np.asarray(downsample_cropped_point_cloud.points)  # N*3, 暂时使用动态点数，因为即使下采样，也无法保持每个块内的点数相同
        #     #pts = (pts - local_centers) / scale
    
        pts = np.array(point_cloud)
        # pts = (point_cloud - local_centers) / scale
        # empty = 0
        #print(pts.shape)
        return {
            'pc': torch.from_numpy(pts).float(),
            'local_center': torch.from_numpy(local_centers).float(),
            'local_center_sdf': torch.Tensor(local_center_sdf).float(),
            'scale':torch.ones(1).float(),
            'empty': empty
        }

    def get_smplx_pts(self,subject):
        betas = np.random.uniform(-1, 1, (1,10))  # 形状参数
        pose = np.random.uniform(-np.pi/10, np.pi/10, (1,21*3))  # 身体姿势参数
        betas = torch.tensor(betas, dtype=torch.float32)
        pose = torch.tensor(pose, dtype=torch.float32)

        # model_path = 'dataset/SMPLX_NEUTRAL.npz'
        # model_type = 'smplx'
        # model = smplx.create(model_path, model_type=model_type, gender='neutral', ext='npz')

        output = self.smplx_model(betas=betas, body_pose=pose,  return_verts=True)
        vertices = output.vertices.detach().cpu().numpy().squeeze()

        return {
            'pc': torch.from_numpy(vertices).float(),
            'local_center': torch.zeros(3).float(),
            'local_center_sdf': torch.zeros(3).float(),
            'scale':torch.ones(1).float(),
            'empty': 0
        }


    def get_box_prepared(self,subject,res):
        empty = 0
        pid = res['pid']
        pts_dataset_dir = '/home/leinyun/winshare/dataset/Thuman2.1_pts_patch'
        local_pts = np.load(os.path.join(pts_dataset_dir,subject,str(pid)+'.npy'))
        local_center = local_pts[0]
        scale = local_pts[1]
        pts = local_pts[2:]
        return {
            'pc': torch.Tensor(pts).float(),
            'local_center': torch.Tensor(local_center).float(),
            'local_center_sdf': 0,
            'scale':torch.Tensor(scale).float(),
            'empty': empty
        }



    
    def get_norm(self, subject):  #这个操作是将smplx模型归一化并对齐正面，现在我将对齐正面的部分注释了。因为我的数据集中smplx和0视角都是对齐的
        b_min = torch.zeros(3).float()
        b_max = torch.zeros(3).float()
        scale = torch.zeros(1).float()
        center = torch.zeros(3).float()

        t3_mesh = readobj(os.path.join(self.SMPL, subject, 'mesh_smplx.obj'))['vi'][:, :3]
        b0 = np.min(t3_mesh, axis=0)
        b1 = np.max(t3_mesh, axis=0)
        center = torch.FloatTensor((b0 + b1) / 2)
        scale = torch.FloatTensor([np.min(1.0 / (b1 - b0)) * 0.9])
        b_min = center - 0.5 / scale
        b_max = center + 0.5 / scale

        return {
            'b_min': b_min,
            'b_max': b_max,
            'scale': scale,
            'center': center
        }
    
    

    def __len__(self):
        return len(self.subjects) * self.patch_nums * (len(self.yaw_list)//self.view_num) * 200

    def __getitem__(self,index):
        tmp = index // (self.patch_nums)
        sid = tmp % len(self.subjects)
        tmp = index
        pid = tmp % (self.patch_nums)
        tmp = index // (len(self.subjects)* self.patch_nums)
        yid = tmp % len(self.yaw_list)

        subject = self.subjects[sid]

        res = {
            'name': subject,
            'mesh_path': os.path.join(self.OBJ, subject, subject + '.obj'),
            'sid': sid,
            'yid': yid,
            'pid': pid
        }

        if self.mode == 'inference':
            res.update({'num_points': int(9216)})

        # norm_parameter = self.get_norm(subject)
        # res.update(norm_parameter)

        box_data = self.get_smplx_pts(subject)
        res.update(box_data)

        # render_data = self.get_render(subject,self.args.view_num,yid,res['local_center'].numpy()[:,None])
        # res.update(render_data)

        return res
            


class PointFusionDataset_thuman(Dataset):
    def __init__(self, args, rootpath, view_num=8,yaw_list=range(0,8) ,maxres=512, mode='train', use_init=True):
        self.args = args
        self.load_size = maxres
        self.root = rootpath
        self.view_num = view_num
        self.mode = mode
        self.ratio = 1
        self.use_init = use_init

        self.subjects = self.get_subjects()

        self.yaw_list = yaw_list

        self.to_tensor = transforms.Compose([
            #transforms.Resize(self.load_size),  # crop之后图片尺寸是随机的，该句无法使用
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.SMPL = os.path.join(self.root,"../",'Thuman2.1_smplx_norm')
        self.OBJ = self.root
        self.PARAM = os.path.join(self.root,'../','Thuman2.1_render','parameter')

        self.pts_num_inbox = 4096

        self.patch_nums = args.patch_nums



    def readproj(self):
        camparam_dict = {}
        param = pickle.load(open(self.PARAM,'rb'),encoding='iso-8859-1') 
        for (k,v) in param.items():
            camparam_dict[k] = v
        return camparam_dict
    

    def get_subjects(self):
        all_subjects = os.listdir(self.root)
        var_subjects = np.loadtxt('dataset/test.txt',dtype=str)
        if self.mode == 'train':
            return sorted(list(set(all_subjects) - set(var_subjects)))
        elif self.mode == 'test':
            return var_subjects
        elif self.mode == 'val' or self.mode == 'inference':
            return var_subjects

    def get_render(self,subject,num_views,yid=0,local_center=None):
        view_ids = [self.yaw_list[(yid + len(self.yaw_list) // num_views * offset) % len(self.yaw_list)]
                    for offset in range(num_views)]
        calib_list = []
        img_list = []
        normal_list = []
        mask_list = []


        for view in view_ids:
            
            extrinsic_path = os.path.join(self.PARAM, subject, '{}_extrinsic.npy'.format(view))
            intrinsic_path = os.path.join(self.PARAM, subject, '{}_intrinsic.npy'.format(view))
            img_path = os.path.join(self.root,'image',subject+'_'+str(view)+'.png')
            normal_path = os.path.join(self.root,'normal',subject+'_'+str(view)+'_normal.png')
            mask_path = os.path.join(self.root,'mask',subject+'_'+str(view)+'_mask.png')
            
            extrinsic = np.load(extrinsic_path)
            intrinsic = np.load(intrinsic_path)
            img = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path).convert("RGB")
            normal = Image.open(normal_path).convert("RGB")

            render_list = [img,normal,mask]
            w,h= render_list[0].size
            for i, img in enumerate(render_list):
                render_list[i] = img.resize((self.load_size,self.load_size),Image.BILINEAR)  # 下采样或上采样到loadsize。
            intrinsic[0,:] = intrinsic[0,:] * (self.load_size / w)
            intrinsic[1,:] = intrinsic[1,:] * (self.load_size / h)

            ##
            intrinsic[1, :] *= -1.0
            intrinsic[1, 2] += self.load_size
            ##


            if self.mode == 'other':
                bbox = list(render_list[2].getbbox())
                factor = 16
                bbox[0] = (bbox[0]//factor)*factor
                bbox[1] = (bbox[1]//factor)*factor
                bbox[2] = (bbox[2]//factor + 1)*factor
                bbox[3] = (bbox[3]//factor + 1)*factor
                bbox = tuple(bbox)

                for i, img in enumerate(render_list):
                    render_list[i] = img.crop(bbox)
                intrinsic[0,-1] = intrinsic[0,-1] - bbox[0]
                intrinsic[1,-1] = intrinsic[1,-1] - bbox[1] 

            ### 通过空间块得到bbox对图像进行裁切.本质上来说，只是获得bbox的途径不同，和上面的crop的逻辑形状完全相同
            if 0:#self.mode == 'train' or self.mode=='test' or self.mode == 'inference':
                space_box = np.zeros((4,8))  # 空间块的八个顶点的齐次坐标
                local_samples = np.mgrid[:2,:2,:2]
                local_samples = local_samples.reshape(3,-1)
                local_samples = local_samples * (2/center_res) - 1/center_res + local_center  # 之前是0.1和0.05，错误的。
                space_box[:3,:] = local_samples
                space_box[3,:] = 1


                calib = np.matmul(intrinsic, extrinsic) # 3*4
                uv_box = np.matmul(calib,space_box) # 3*8
                uv_box = uv_box[:2,:] / uv_box[2,:] # 2*8
                bbox = [0,0,0,0]
                bbox[0],bbox[1] = np.min(uv_box,axis=1)
                bbox[2],bbox[3] = np.max(uv_box,axis=1)
                factor = 32
                bbox[0] = (bbox[0]//factor)*factor
                bbox[1] = (bbox[1]//factor)*factor
                #bbox[2] = (bbox[2]//factor + 1)*factor
                #bbox[3] = (bbox[3]//factor + 1)*factor
                bbox[2] = bbox[0] + 2048/center_res
                bbox[3] = bbox[1] + 2048/center_res
                bbox = tuple(bbox)
                for i, img in enumerate(render_list):
                    render_list[i] = img.crop(bbox)
                intrinsic[0,-1] = intrinsic[0,-1] - bbox[0]
                intrinsic[1,-1] = intrinsic[1,-1] - bbox[1] 


            img,normal,mask = render_list

            calib = torch.Tensor(np.matmul(intrinsic, extrinsic)).float()
            calib_list.append(calib)

            w,h = mask.size
            mask = torch.sum(torch.FloatTensor((np.array(mask).reshape((h, w, -1)))), dim=2) / 255
            mask[mask > 1] = 1.0
            mask_list.append(mask)

            # if view == 0:
            #     img.save("/home/leinyun/winshare/pf_debug.png")
            img = self.to_tensor(img) * mask.reshape(1, h, w)
            normal = self.to_tensor(normal) * mask.reshape(1, h, w)
            img_list.append(img)
            normal_list.append(normal)

        
        return {
            'image':img_list,
            'normal':normal_list,
            'mask': mask_list,
            'calib': torch.stack(calib_list,dim=0)
        }
    

    def get_box(self,subject,res):
        patch_length = 1
        local_center_sdf = 0
        empty = 0
        #l = res['b_max'].numpy() - res['b_min'].numpy()
        pid = res['pid']

        # if self.mode == 'train' or self.mode== 'test':
        #     #local_centers_dir = '/home/leinyun/soure_data/ifs/dataset/surface_centers'
        #     local_centers_dir = '/home/leinyun/winshare/dataset/Thuman2.1_pts_patch'
        #     local_centers = np.load(os.path.join(local_centers_dir,subject,str(pid)+'.npy'))

        # elif self.mode == 'inference':
        #     local_centers,_ =  create_grid(center_res,center_res,center_res, res['b_min'].numpy() + l / center_res /2 ,res['b_max'].numpy() - l / center_res /2) 
        #     local_centers = local_centers.reshape(3,-1).T # n*3
        #     local_centers_sdf = np.load(os.path.join('/home/leinyun/soure_data/ifs/dataset/local_centers_assert_48_16',subject,'local_centers_sdf.npy'))
        #     local_center_sdf = local_centers_sdf[pid*patch_length:(pid+1)*patch_length]


        #local_centers = local_centers[pid*patch_length:(pid+1)*patch_length,:][0]
        local_centers = np.zeros(3)

        # b_max = local_centers + l / center_res / 2
        # b_min = local_centers - l / center_res / 2
        # scale = l / center_res / 2
        scale = 1

        mesh_path = os.path.join(self.OBJ,subject,subject+'.obj')
        #mesh_path = os.path.join(self.root,subject,subject+'.obj')


        # mesh = o3d.io.read_triangle_mesh(mesh_path)
        # mesh.remove_duplicated_vertices()
        #vertices = mesh.vertices
        # point_cloud = o3d.geometry.PointCloud()
        # point_cloud.points = o3d.utility.Vector3dVector(vertices)
        # point_cloud = mesh.sample_points_uniformly(number_of_points=self.args.num_points)

        mesh = trimesh.load(mesh_path)
        point_cloud,_ = trimesh.sample.sample_surface(mesh, self.args.num_points)
        #cropped_point_cloud = point_cloud

        # cropping_box = o3d.geometry.AxisAlignedBoundingBox(min_bound=b_min, max_bound=b_max)
        # cropped_point_cloud = point_cloud.crop(cropping_box)


        # if len(cropped_point_cloud.points) <= self.args.num_points :
        #     pts = np.zeros((self.args.num_points,3))
        #     empty = 1
        #     local_centers = np.array([1,1,1])
        # else:
        #     empty = 0
        #     # print(len(cropped_point_cloud.points))
        #     # print(self.args.num_points)
        #     downsample_cropped_point_cloud = cropped_point_cloud.farthest_point_down_sample(self.args.num_points) # 指定2048采样出了1893，输入点数已经判断大于2048，除非输入点存在大量重合点。 该方法可能耗时较长,换成均匀采样后时间减少了2秒左右
        #     #downsample_cropped_point_cloud = cropped_point_cloud
        #     pts = np.asarray(downsample_cropped_point_cloud.points)  # N*3, 暂时使用动态点数，因为即使下采样，也无法保持每个块内的点数相同
        #     #pts = (pts - local_centers) / scale
    
        pts = np.array(point_cloud)
        # pts = (point_cloud - local_centers) / scale
        # empty = 0
        #print(pts.shape)
        return {
            'pc': torch.from_numpy(pts).float(),
            'local_center': torch.from_numpy(local_centers).float(),
            'local_center_sdf': torch.Tensor(local_center_sdf).float(),
            'scale':torch.ones(1).float(),
            'empty': empty
        }

    def get_smplx_pts(self,subject):
        betas = np.random.uniform(-1, 1, (1,10))  # 形状参数
        pose = np.random.uniform(-np.pi/10, np.pi/10, (1,21*3))  # 身体姿势参数
        betas = torch.tensor(betas, dtype=torch.float32)
        pose = torch.tensor(pose, dtype=torch.float32)

        model_path = 'dataset/SMPLX_NEUTRAL.npz'
        model_type = 'smplx'
        model = smplx.create(model_path, model_type=model_type, gender='neutral', ext='npz')

        output = model(betas=betas, body_pose=pose,  return_verts=True)
        vertices = output.vertices.detach().cpu().numpy().squeeze()

        return {
            'pc': torch.from_numpy(vertices).float(),
            'local_center': torch.zeros(3).float(),
            'local_center_sdf': torch.zeros(3).float(),
            'scale':torch.ones(1).float(),
            'empty': 0
        }


    def get_box_prepared(self,subject,res):
        empty = 0
        pid = res['pid']
        pts_dataset_dir = '/home/leinyun/winshare/dataset/Thuman2.1_pts_patch'
        local_pts = np.load(os.path.join(pts_dataset_dir,subject,str(pid)+'.npy'))
        local_center = local_pts[0]
        scale = local_pts[1]
        pts = local_pts[2:]
        return {
            'pc': torch.Tensor(pts).float(),
            'local_center': torch.Tensor(local_center).float(),
            'local_center_sdf': 0,
            'scale':torch.Tensor(scale).float(),
            'empty': empty
        }



    
    def get_norm(self, subject):  #这个操作是将smplx模型归一化并对齐正面，现在我将对齐正面的部分注释了。因为我的数据集中smplx和0视角都是对齐的
        b_min = torch.zeros(3).float()
        b_max = torch.zeros(3).float()
        scale = torch.zeros(1).float()
        center = torch.zeros(3).float()

        t3_mesh = readobj(os.path.join(self.SMPL, subject, 'mesh_smplx.obj'))['vi'][:, :3]
        b0 = np.min(t3_mesh, axis=0)
        b1 = np.max(t3_mesh, axis=0)
        center = torch.FloatTensor((b0 + b1) / 2)
        scale = torch.FloatTensor([np.min(1.0 / (b1 - b0)) * 0.9])
        b_min = center - 0.5 / scale
        b_max = center + 0.5 / scale

        return {
            'b_min': b_min,
            'b_max': b_max,
            'scale': scale,
            'center': center
        }
    
    

    def __len__(self):
        return len(self.subjects) * self.patch_nums * (len(self.yaw_list)//self.view_num)

    def __getitem__(self,index):
        tmp = index // (self.patch_nums)
        sid = tmp % len(self.subjects)
        tmp = index
        pid = tmp % (self.patch_nums)
        tmp = index // (len(self.subjects)* self.patch_nums)
        yid = tmp % len(self.yaw_list)

        subject = self.subjects[sid]

        res = {
            'name': subject,
            'mesh_path': os.path.join(self.OBJ, subject, subject + '.obj'),
            'sid': sid,
            'yid': yid,
            'pid': pid
        }

        if self.mode == 'inference':
            res.update({'num_points': int(9216)})

        # norm_parameter = self.get_norm(subject)
        # res.update(norm_parameter)

        #box_data = self.get_box(subject,res)
        box_data = self.get_smplx_pts(subject)
        res.update(box_data)

        # render_data = self.get_render(subject,self.args.view_num,yid,res['local_center'].numpy()[:,None])
        # res.update(render_data)

        return res
            






if __name__ == "__main__":
    ### for debug
    from model.options import parse_config
    opt = parse_config()
    dataset = PointFusionDataset(opt,rootpath=opt.dataroot)
    data = dataset[3]

    for key in data:
        # if torch.is_tensor(data[key]):
        #     print("key: ",key,"type: ",type(data[key]),"size: ",data[key].shape)
        if type(data[key]) == list:
            for vid in range(8):
                if vid == 0:
                    print("key: ",key,"type: ",type(data[key][vid]),"size: ",data[key][vid].shape)


            


            








