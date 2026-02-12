import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers import ModelMixin
from timm.models.vision_transformer import VisionTransformer, resize_pos_embed
from torch import Tensor
from torchvision.transforms import functional as TVF


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

MODEL_URLS = {
    'vit_base_patch16_224_mae': 'https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth',
    'vit_small_patch16_224_msn': 'https://dl.fbaipublicfiles.com/msn/vits16_800ep.pth.tar',
    'vit_large_patch7_224_msn': 'https://dl.fbaipublicfiles.com/msn/vitl7_200ep.pth.tar',
}

NORMALIZATION = {
    'vit_base_patch16_224_mae': (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    'vit_small_patch16_224_msn': (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    'vit_large_patch7_224_msn': (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
}

MODEL_KWARGS = {
    'vit_base_patch16_224_mae': dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12,
    ), 
    'vit_small_patch16_224_msn': dict(
        patch_size=16, embed_dim=384, depth=12, num_heads=6,
    ),
    'vit_large_patch7_224_msn': dict(
        patch_size=7, embed_dim=1024, depth=24, num_heads=16,
    )
}


class FeatureModel(ModelMixin, ConfigMixin):

    @register_to_config
    def __init__(
        self, 
        image_size: int = 224,
        model_name: str = 'vit_small_patch16_224_msn',
        global_pool: str = '',  # '' or 'token'
    ) -> None:
        super().__init__()
        self.model_name = model_name

        # Identity
        if self.model_name == 'identity':
            return

        # Create model
        self.model = VisionTransformer(
            img_size=image_size, num_classes=0, global_pool=global_pool,
            **MODEL_KWARGS[model_name])

        # Model properties
        self.feature_dim = self.model.embed_dim
        self.mean, self.std = NORMALIZATION[model_name]

        # # Modify MSN model with output head from training
        # if model_name.endswith('msn'):
        #     use_bn = True
        #     emb_dim = (192 if 'tiny' in model_name else 384 if 'small' in model_name else 
        #         768 if 'base' in model_name else 1024 if 'large' in model_name else 1280)
        #     hidden_dim = 2048
        #     output_dim = 256
        #     self.model.fc = None
        #     fc = OrderedDict([])
        #     fc['fc1'] = torch.nn.Linear(emb_dim, hidden_dim)
        #     if use_bn:
        #         fc['bn1'] = torch.nn.BatchNorm1d(hidden_dim)
        #     fc['gelu1'] = torch.nn.GELU()
        #     fc['fc2'] = torch.nn.Linear(hidden_dim, hidden_dim)
        #     if use_bn:
        #         fc['bn2'] = torch.nn.BatchNorm1d(hidden_dim)
        #     fc['gelu2'] = torch.nn.GELU()
        #     fc['fc3'] = torch.nn.Linear(hidden_dim, output_dim)
        #     self.model.fc = torch.nn.Sequential(fc)
        
        # Load pretrained checkpoint
        checkpoint = torch.hub.load_state_dict_from_url(MODEL_URLS[model_name])
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'target_encoder' in checkpoint:
            state_dict = checkpoint['target_encoder']
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            # NOTE: Comment the line below if using the projection head, uncomment if not using it
            # See https://github.com/facebookresearch/msn/blob/81cb855006f41cd993fbaad4b6a6efbb486488e6/src/msn_train.py#L490-L502
            # for more info about the projection head
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith('fc.')}
        else:
            raise NotImplementedError()
        state_dict['pos_embed'] = resize_pos_embed(state_dict['pos_embed'], self.model.pos_embed)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        # # Modify MSN model with output head from training
        # if model_name.endswith('msn'):
        #     self.fc = self.model.fc
        #     del self.model.fc
        # else:
        #     self.fc = nn.Identity()
        
        # NOTE: I've disabled the whole projection head stuff for simplicity for now
        self.fc = nn.Identity()

    def denormalize(self, img: Tensor):
        img = TVF.normalize(img, mean=[-m/s for m, s in zip(self.mean, self.std)], std=[1/s for s in self.std])
        return torch.clip(img, 0, 1)

    def normalize(self, img: Tensor):
        return TVF.normalize(img, mean=self.mean, std=self.std)

    def forward(
        self, 
        x: Tensor, 
        return_type: str = 'features',
        return_upscaled_features: bool = True,
        return_projection_head_output: bool = False,
    ):
        """Normalizes the input `x` and runs it through `model` to obtain features"""
        assert return_type in {'cls_token', 'features', 'all'}

        # Identity
        if self.model_name == 'identity':
            return x
        
        # Normalize and forward
        B, C, H, W = x.shape
        x = self.normalize(x)
        feats = self.model(x)

        # Reshape to image-like size
        if return_type in {'features', 'all'}:
            B, T, D = feats.shape
            assert math.sqrt(T - 1).is_integer()
            HW_down = int(math.sqrt(T - 1))  # subtract one for CLS token
            output_feats: Tensor = feats[:, 1:, :].reshape(B, HW_down, HW_down, D).permute(0, 3, 1, 2)  # (B, D, H_down, W_down)
            if return_upscaled_features:
                output_feats = F.interpolate(output_feats, size=(H, W), mode='bilinear',
                    align_corners=False)  # (B, D, H_orig, W_orig)

        # Head for MSN
        output_cls = feats[:, 0]
        if return_projection_head_output and return_type in {'cls_token', 'all'}:
            output_cls = self.fc(output_cls)
        
        # Return
        if return_type == 'cls_token':
            return output_cls
        elif return_type == 'features':
            return output_feats
        else:
            return output_cls, output_feats



class UNet(nn.Module):
    """Height and width need to be divided by 48, downsampled by 1/3"""

    def __init__(self, args, fpn=False):
        super(UNet, self).__init__()
        self.fpn = fpn

        self.conv_start = nn.Sequential(
            BasicConv2d(3, 32, kernel_size=3, norm=args.norm),
            BasicConv2d(32, 32, kernel_size=5, stride=1, norm=args.norm),
            BasicConv2d(32, 32, kernel_size=3, norm=args.norm))

        self.conv1a = BasicConv2d(32, 48, kernel_size=3, stride=2, norm=args.norm)
        self.conv2a = BasicConv2d(48, 64, kernel_size=3, stride=2, norm=args.norm)

        self.conv3a = BasicConv2d(64, 96, kernel_size=3, stride=2, norm=args.norm)
        self.conv4a = BasicConv2d(96, 128, kernel_size=3, stride=2, norm=args.norm)

        self.deconv4a = Conv2x(128, 96, norm=args.norm, deconv=True)
        self.deconv3a = Conv2x(96, 64, norm=args.norm, deconv=True)
        self.deconv2a = Conv2x(64, 48, norm=args.norm, deconv=True)
        self.deconv1a = Conv2x(48, 32, norm=args.norm, deconv=True)

    def forward(self, x):
        rem0 = self.conv_start(x)
        rem1 = self.conv1a(rem0)
        rem2 = self.conv2a(rem1)
        rem3 = self.conv3a(rem2)
        rem4 = self.conv4a(rem3)

        rem3d = self.deconv4a(rem4, rem3)
        rem2d = self.deconv3a(rem3d, rem2)
        rem1d = self.deconv2a(rem2d, rem1)
        rem0d = self.deconv1a(rem1d, rem0)
        
        if self.fpn:
            # b,_,h,w = x.shape
            # if h == 512:
            #     return {"64":rem3d, "128":rem2d, "256":rem1d, "512":rem0d}
            # elif h ==1024:
            #     return {"128":rem3d, "256":rem2d, "512":rem1d, "1024":rem0d}
            return [rem3d,rem2d,rem1d,rem0d]
        else:
            return rem0d


class ConvLayer(nn.Module):
    """Height and width need to be divided by 48, downsampled by 1/3"""

    def __init__(self, args, cin=32, channel=32):
        super(ConvLayer, self).__init__()

        self.conv_start = nn.Sequential(
            BasicConv2d(cin, channel, kernel_size=5, stride=1, norm=args.norm),
            BasicConv2d(channel, channel, kernel_size=3, norm=args.norm))

    def forward(self, x):
        rem0 = self.conv_start(x)
        return rem0


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm="instance", deconv=False, relu=True, **kwargs):
        super(BasicConv2d, self).__init__()
        self.relu = relu

        if deconv:
            self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=True, **kwargs)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, bias=False, **kwargs)
        
        self.norm_fn = norm
        if self.norm_fn == 'group':
            num_groups = out_channels // 8
            self.normlayer = nn.GroupNorm(num_groups, out_channels) 
        elif self.norm_fn == 'batch':
            self.normlayer = nn.BatchNorm2d(out_channels)
        elif self.norm_fn == 'instance':
            self.normlayer = nn.InstanceNorm2d(out_channels)
        elif self.norm_fn == 'none':
            self.norm_fn = None
        else:
            print("NORM ERROR")
            exit()

    def forward(self, x):
        x = self.conv(x)
        if self.norm_fn:
            x = self.normlayer(x)
        if self.relu:
            x = F.leaky_relu(x, negative_slope=0.1, inplace=True)
        return x


class Conv2x(nn.Module):
    def __init__(self, in_channels, out_channels, norm="instance", deconv=False, concat=True):
        super(Conv2x, self).__init__()
        self.concat = concat

        if deconv:
            kernel = 4
        else:
            kernel = 3
        self.conv1 = BasicConv2d(in_channels, out_channels, kernel_size=kernel, stride=2, norm=norm, deconv=deconv)

        if self.concat:
            self.conv2 = BasicConv2d(out_channels * 2, out_channels, kernel_size=3, stride=1, norm=norm)
        else:
            self.conv2 = BasicConv2d(out_channels, out_channels, kernel_size=3, stride=1, norm=norm)

    def forward(self, x, rem):
        x = self.conv1(x)
        assert (x.size() == rem.size())
        if self.concat:
            x = torch.cat((x, rem), 1)
        else:
            x = x + rem
        x = self.conv2(x)
        return x
    

class Conv2d(nn.Module):
    """Applies a 2D convolution (optionally with batch normalization and relu activation)
    over an input signal composed of several input planes.

    Attributes:
        conv (nn.Module): convolution module
        bn (nn.Module): batch normalization module
        relu (bool): whether to activate by relu

    Notes:
        Default momentum for batch normalization is set to be 0.01,

    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 relu=True, bn=True, bn_momentum=0.1, init_method="xavier", **kwargs):
        super(Conv2d, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                              bias=(not bn), **kwargs)
        self.kernel_size = kernel_size
        self.stride = stride
        self.bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum) if bn else None
        self.relu = relu

        # assert init_method in ["kaiming", "xavier"]
        # self.init_weights(init_method)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x

    def init_weights(self, init_method):
        """default initialization"""
        init_uniform(self.conv, init_method)
        if self.bn is not None:
            init_bn(self.bn)



def init_bn(module):
    if module.weight is not None:
        nn.init.ones_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return


def init_uniform(module, init_method):
    if module.weight is not None:
        if init_method == "kaiming":
            nn.init.kaiming_uniform_(module.weight)
        elif init_method == "xavier":
            nn.init.xavier_uniform_(module.weight)
    return
