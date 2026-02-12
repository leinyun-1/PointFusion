import torch
import numpy as py
import torch.nn as nn
import torch.nn.functional as F
from .pvcnn.pvcnn_plus_plus import PVCNN2HalfPlusPlus
from .geo_util import *
from .Attention import Decoder as CrossAttention
from .Attention import Transformer as SelfAttention
from .simple.simple_model_utils import PositionalEncoding

class PointVae(nn.Module):
    def __init__(self) -> None:
        super(PointVae,self).__init__()
        self.encoder = PVCNN2HalfPlusPlus(            
                                        embed_dim=64,
                                        num_classes=64,
                                        extra_feature_channels=(64 - 3))
        
        self.decoder = Decoder(d_model=64,d_out=1)

    def encoding(self,x):
        x = x.permute(0,2,1)
        self.latent =  self.encoder(x)

    
    def query(self,qry_pts):
        feat, cords = self.latent
        self.decoder.filter(cords,feat)
        preds = self.decoder(qry_pts)
        return preds

    
    def forward(self,data):
        srf_pts,qry_pts,labels = data['pc'],data['qry_pts'],data['labels']
        self.encoding(srf_pts) # b*n*3,b*n*C
        res = self.query(qry_pts) # b*m*1
        loss = self.get_loss(res,labels)
        return res,loss


    def get_loss(self,preds,labels):
        return F.mse_loss(preds,labels)


class Decoder(nn.Module):
    def __init__(self,d_model,d_out) -> None:
        super(Decoder,self).__init__()
        self.decoder = Mlp([d_model,128,64,32,16,d_out])
        self.k = 64
        self.fc2 = nn.Linear(d_model, d_out)
        self.fc_delta = nn.Sequential(
            nn.Linear(3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        self.fc_gamma = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

        self.cross_attention = CrossAttention(n_layers=1,n_head=8,d_k=32,d_v=128,d_model=256,d_inner=512)
        self.self_attention = SelfAttention(device='cuda',dtype=torch.float32,n_ctx=512,width=d_model,layers=12,heads=8)
        self.positional_encoding = PositionalEncoding(i_dim=3, N_freqs=10)
        self.q_projection = nn.Linear(
            in_features=(3 + 63),
            out_features=d_model
        )
        self.k_projection = nn.Linear(
            in_features= 63 + d_model,
            out_features= d_model
        )



            
    def filter(self,coords,feat):
        feat = self.self_attention(feat)
        self.coords_feat = coords,feat


    def get_q(self,point): # b*m*3
        coords_posenc = self.positional_encoding(point)  # (B, N, D_p_enc)

        # Project
        x = torch.cat((point, coords_posenc), dim=2)  # (B, N, 3 + D_p_enc)
        x = self.q_projection(x)  # (B, N, D_model)
        return x


    def get_k(self,feat,pts): # b*m*k*f
        b,m,k,f = feat.shape
        feat = feat.flatten(1,2)
        pts = pts.flatten(1,2)

        coords_posenc = self.positional_encoding(pts)  # (B, N, D_p_enc)

        # Project
        feat = torch.cat((feat, coords_posenc), dim=2)  # (B, N, 3 + D_p_enc)
        feat = self.k_projection(feat)  # (B, N, D_model)
        return feat.reshape(b,m,k,f)



    def forward_point_trans(self,point): # b*m*3
        coords,feat = self.coords_feat
        dists = square_distance(point, coords)
        knn_idx = dists.argsort()[:, :, :self.k]  # b x m x k
        knn_xyz = index_points(coords, knn_idx) # b*m*k*3

        qry_feat = index_points(feat, knn_idx)  # b x m x k x f
        
        pos_enc = self.fc_delta(point[:, :, None] - knn_xyz)  # b x m x k x f
        
        attn = self.fc_gamma(qry_feat + pos_enc)
        attn = F.softmax(attn / np.sqrt(qry_feat.size(-1)), dim=-2)  # b x m x k x f
        
        res = torch.einsum('bmnf,bmnf->bmf', attn, qry_feat + pos_enc)  # b*m*f

        #point = torch.cat([self.positional_encoding(point),point],dim=-1)  # b*m*(63+3)
        #res = torch.cat([res,point],dim=-1) # b*m*(66+f)
        res = self.decoder(res)

        return res




    def forward_point_ca(self,point):
        coords,feat = self.coords_feat  # b*n*C
        dists = square_distance(point, coords)
        knn_idx = dists.argsort()[:, :, :self.k]  # b x m x k
        knn_xyz = index_points(coords, knn_idx) # b*m*k*3
        k_feat = index_points(feat, knn_idx)  # b x m x k x f

        k_feat = self.get_k(k_feat,knn_xyz)
        q_feat = self.get_q(point)  # b*m*f

        B,M,F = q_feat.shape
        q_feat = q_feat.unsqueeze(2).reshape(B*M,1,F)
        k_feat = k_feat.reshape(B*M,-1,F)

        q_feat, = self.cross_attention(q_feat,k_feat)
        q_feat = q_feat.squeeze(1).reshape(B,M,F)
        q_feat = self.decoder(q_feat)
        return q_feat


    
    def forward(self,point): #b*n*3,b*n*C,b*m*3
        return self.forward_point_trans(point)









class Mlp(nn.Module):
    def __init__(self, dims):
        super(Mlp, self).__init__()
        input_dim, hidden_dim1, hidden_dim2, hidden_dim3, hidden_dim4, output_dim = dims
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, hidden_dim3)
        self.fc4 = nn.Linear(hidden_dim3, hidden_dim4)
        self.fc5 = nn.Linear(hidden_dim4, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        x = F.sigmoid(x)
        return x   