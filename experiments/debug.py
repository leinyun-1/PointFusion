import torch
#from timm.models.vision_transformer import VisionTransformer
import time
from model.point_cloud_model import PointCloudModel
from model.pvcnn import pvcnn_plus_plus
from model.pvcnn.pvcnn_plus_plus import PVCNN2PlusPlus


# def test_vit():
#     image_size = 512
#     model = VisionTransformer(
#             img_size=image_size, num_classes=0,patch_size=16, embed_dim=768, depth=12, num_heads=12).cuda()
    
#     x = torch.randn(1,3,image_size,image_size).cuda()
#     start = time.time()
#     y = model(x)
#     print("feedforward using %.5f seconds"%(time.time() - start))
#     print(y.shape)


def test_pvcnn():
       net = PointCloudModel(  # 该模型的职责，只看到n*c和t
       model_type='pvcnnplusplus',
       embed_dim=128,
       in_channels=64+3,
       out_channels=3,
       ).cuda()

       total_param = sum(p.numel() for p in net.parameters())
       print("params: ",total_param)

       x = torch.randn(1,2048,67).cuda()
       t = torch.ones(1).cuda()
       y = net(x,t)
       print(y.shape)

       #  for i in range(100):
       #          y = net(x,t)
       #          #print(y.shape)
       #          y = torch.sum(y)
       #          y.backward()
# def test_pvcnn():
#         pass

def make_testlist():
       with open('dataset/test.txt','a') as f:
              for i in range(2300,2444):
                     f.write('%04d\n'%i)


def test_pvcnn_detail():
    pass

    
    
    
	


if __name__ == '__main__':
    #test_vit()
    #test_pvcnn()
    #make_testlist()
    test_pvcnn_detail()

       