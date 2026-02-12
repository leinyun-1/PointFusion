import torch
import torch.nn as nn

from model.pvcnn.pvcnn import PVCNN2,PVCNN2Half
from model.pvcnn.pvcnn_utils import create_mlp_components
from model.simple.simple_model import SimplePointModel,SimpleNotimePointModel


class PVCNN2PlusPlus(nn.Module):
    def __init__(
        self,
        *,
        embed_dim,
        num_classes,
        extra_feature_channels,
    ):
        super().__init__()
        
        # Create models
        self.simple_point_model = SimplePointModel(num_classes=embed_dim, embed_dim=embed_dim, 
            extra_feature_channels=extra_feature_channels, num_layers=3)
        self.pvcnn = PVCNN2(num_classes=embed_dim, embed_dim=embed_dim, 
            extra_feature_channels=(embed_dim - 3))
        
        # Tie timestep embeddings
        self.pvcnn.embedf = self.simple_point_model.timestep_projection

        # # Remove output projections 
        # self.pvcnn.classifier = nn.Identity()
        # self.simple_point_model.output_projection = nn.Identity()

        # Create new output projection
        layers, _ = create_mlp_components(
            in_channels=embed_dim, out_channels=[128, self.pvcnn.dropout, num_classes],
            classifier=True, dim=2, width_multiplier=self.pvcnn.width_multiplier)
        self.output_projection = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor, t: torch.Tensor):
        x = self.simple_point_model(inputs, t)  # (B, D_emb, N)
        x = x + self.pvcnn(x, t)  # (B, D_emb, N)   temd上步已经融入，这里再次注入. 同时可以看到self.pvcnn输入输出形状相同. 
        x = self.output_projection(x)  # (B, D_out, N)
        return x
    

class PVCNN2HalfPlusPlus(nn.Module):
    def __init__(
        self,
        *,
        embed_dim,
        num_classes,
        extra_feature_channels,
    ):
        super().__init__()
        
        # Create models
        self.simple_point_model = SimpleNotimePointModel(num_classes=embed_dim-3, embed_dim=0, 
            extra_feature_channels=0, num_layers=6)
        self.pvcnn = PVCNN2Half(num_classes=num_classes,  
            extra_feature_channels=(embed_dim - 3))
        
        # Tie timestep embeddings
        #self.pvcnn.embedf = self.simple_point_model.timestep_projection

        # # Remove output projections 
        # self.pvcnn.classifier = nn.Identity()
        # self.simple_point_model.output_projection = nn.Identity()

        # Create new output projection
        layers, _ = create_mlp_components(
            in_channels=num_classes, out_channels=[128, self.pvcnn.dropout, num_classes],
            classifier=True, dim=2, width_multiplier=self.pvcnn.width_multiplier)
        self.output_projection = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor): #(B, 3, N)
        x = self.simple_point_model(inputs)  # (B, D_emb, N)
        x, coords = self.pvcnn(x)  # (B, D_emb, M) (B, 3, M)   
        x = self.output_projection(x)  # (B, D_out, M)
        return x.permute(0,2,1),coords.permute(0,2,1)
    
