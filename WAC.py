import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url
import math
import os
from torch.nn.functional import pad

try:
    import pywt
except ImportError:
    pass

SERVER_PROJECT_PATH = ""
MY_CHECKPOINT_DIR = os.path.join(SERVER_PROJECT_PATH, "model")


def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)
    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)
    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)
    return dec_filters, rec_filters


def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad_val = max(0, filters.shape[2] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=(pad_val, pad_val))
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad_val = max(0, filters.shape[2] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=(pad_val, pad_val))
    return x


class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None

    def forward(self, x):
        return torch.mul(self.weight, x)


class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, bias=True, wt_levels=2, wt_type='db1'):
        super(WTConv2d, self).__init__()
        assert in_channels == out_channels
        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', stride=1, dilation=1,
                                   groups=in_channels, bias=bias)
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

        self.wavelet_convs = nn.ModuleList()
        self.wavelet_scale = nn.ModuleList()

        for _ in range(self.wt_levels):
            self.wavelet_convs.append(
                nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size, padding='same', stride=1, dilation=1,
                          groups=in_channels, bias=False)
            )
            self.wavelet_scale.append(
                _ScaleModule([1, in_channels * 4, 1, 1], init_scale=0.1)
            )

        if self.stride > 1:
            self.do_stride = nn.AvgPool2d(kernel_size=1, stride=stride)
        else:
            self.do_stride = None

    def forward(self, x):
        if self.wt_filter.device != x.device:
            self.wt_filter = self.wt_filter.to(x.device)
            self.iwt_filter = self.iwt_filter.to(x.device)

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []

        curr_x_ll = x

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)

            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = wavelet_transform(curr_x_ll, self.wt_filter)
            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])

            curr_x_tag = self.wavelet_convs[i](curr_x_tag)
            curr_x_tag = self.wavelet_scale[i](curr_x_tag)

            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :])
            curr_x_ll = curr_x_tag[:, :, 0, :, :]

        next_x_ll = 0

        for i in range(self.wt_levels - 1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll
            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = inverse_wavelet_transform(curr_x, self.iwt_filter)
            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x = self.base_scale(self.base_conv(x))
        x = x + next_x_ll

        if self.do_stride is not None:
            x = self.do_stride(x)

        return x


def conv2d_same(input, weight, bias=None, stride=[1, 1], dilation=(1, 1), groups=1):
    input_rows = input.size(2)
    filter_rows = weight.size(2)
    out_rows = (input_rows + stride[0] - 1) // stride[0]
    padding_rows = max(0, (out_rows - 1) * stride[0] +
                       (filter_rows - 1) * dilation[0] + 1 - input_rows)
    rows_odd = (padding_rows % 2 != 0)
    padding_cols = max(0, (out_rows - 1) * stride[0] +
                       (filter_rows - 1) * dilation[0] + 1 - input_rows)
    cols_odd = (padding_rows % 2 != 0)
    if rows_odd or cols_odd:
        input = pad(input, [0, int(cols_odd), 0, int(rows_odd)])
    return F.conv2d(input, weight, bias, stride,
                    padding=(padding_rows // 2, padding_cols // 2),
                    dilation=dilation, groups=groups)


class CapsuleLayer(nn.Module):
    def __init__(self, t_0, z_0, t_1, z_1, routing=3, op="conv", k=5, s=1):
        super().__init__()
        self.t_1 = t_1
        self.z_1 = z_1
        self.op = op
        self.k = k
        self.s = s
        self.routing = routing
        self.convs = nn.ModuleList()
        self.t_0 = t_0
        for _ in range(t_0):
            if self.op == 'conv':
                self.convs.append(
                    nn.Conv2d(in_channels=z_0, out_channels=self.t_1 * self.z_1, kernel_size=self.k, stride=self.s,
                              padding=2, bias=False))
            else:
                self.convs.append(
                    nn.ConvTranspose2d(z_0, self.t_1 * self.z_1, self.k, self.s, padding=2, output_padding=1))

    def forward(self, u):
        if u.shape[1] != self.t_0:
            raise ValueError("Wrong type of operation for capsule")
        N = u.shape[0]
        H_1 = u.shape[3]
        W_1 = u.shape[4]

        u_t_list = [u_t.squeeze(1) for u_t in u.split(1, 1)]
        u_hat_t_list = []

        for i, u_t in zip(range(self.t_0), u_t_list):
            u_hat_t = self.convs[i](u_t)
            H_1 = u_hat_t.shape[2]
            W_1 = u_hat_t.shape[3]
            u_hat_t = u_hat_t.reshape(N, self.t_1, self.z_1, H_1, W_1).transpose_(1, 3).transpose_(2, 4)
            u_hat_t_list.append(u_hat_t)
        v = self.update_routing(u_hat_t_list, self.k, N, H_1, W_1, self.t_0, self.t_1, self.routing)
        return v

    def squash(self, p):
        p_norm_sq = (p * p).sum(-1, True)
        p_norm = (p_norm_sq + 1e-9).sqrt()
        v = p_norm_sq / (1. + p_norm_sq) * p / p_norm
        return v

    def update_routing(self, u_hat_t_list, k, N, H_1, W_1, t_0, t_1, routing):
        device = u_hat_t_list[0].device
        one_kernel = torch.ones(1, t_1, k, k).to(device)
        b = torch.zeros(N, H_1, W_1, t_0, t_1).to(device)

        b_t_list = [b_t.squeeze(3) for b_t in b.split(1, 3)]
        u_hat_t_list_sg = []
        for u_hat_t in u_hat_t_list:
            u_hat_t_sg = u_hat_t.detach()
            u_hat_t_list_sg.append(u_hat_t_sg)

        for d in range(routing):
            if d < routing - 1:
                u_hat_t_list_ = u_hat_t_list_sg
            else:
                u_hat_t_list_ = u_hat_t_list

            r_t_mul_u_hat_t_list = []
            for b_t, u_hat_t in zip(b_t_list, u_hat_t_list_):
                b_t.transpose_(1, 3).transpose_(2, 3)
                b_t_max = torch.nn.functional.max_pool2d(b_t, k, 1, padding=2)
                b_t_max = b_t_max.max(1, True)[0]
                c_t = torch.exp(b_t - b_t_max)
                sum_c_t = conv2d_same(c_t, one_kernel, stride=(1, 1))
                r_t = c_t / (sum_c_t + 1e-9)
                r_t = r_t.transpose(1, 3).transpose(1, 2)
                r_t = r_t.unsqueeze(4)
                r_t_mul_u_hat_t_list.append(r_t * u_hat_t)

            p = sum(r_t_mul_u_hat_t_list)
            v = self.squash(p)
            if d < routing - 1:
                b_t_list_ = []
                for b_t, u_hat_t in zip(b_t_list, u_hat_t_list_):
                    b_t.transpose_(1, 3).transpose_(2, 1)
                    b_t_list_.append(b_t + (u_hat_t * v).sum(4))
                b_t_list = b_t_list_

        v.transpose_(1, 3).transpose_(2, 4)
        return v


model_urls = {
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
}


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None: norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None):
        super(ResNet, self).__init__()
        if norm_layer is None: norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None: replace_stride_with_dilation = [False, False, False]
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate: self.dilation *= stride; stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))
        return nn.Sequential(*layers)

    def forward(self, x):
        x0 = self.conv1(x)
        x0 = self.bn1(x0)
        x0 = self.relu(x0)
        x1 = self.maxpool(x0)
        x1 = self.layer1(x1)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x0, x1, x2, x3, x4


def _resnet(arch, block, layers, pretrained, progress, **kwargs):
    model = ResNet(block, layers, **kwargs)
    if pretrained:
        os.makedirs(MY_CHECKPOINT_DIR, exist_ok=True)
        try:
            state_dict = load_state_dict_from_url(model_urls[arch],
                                                  progress=progress,
                                                  model_dir=MY_CHECKPOINT_DIR)
            state_dict.pop('fc.weight', None)
            state_dict.pop('fc.bias', None)
            model.load_state_dict(state_dict, strict=False)
        except Exception:
            pass
    return model


def resnet50(pretrained=True, progress=True, **kwargs):
    return _resnet('resnet50', Bottleneck, [3, 4, 6, 3], pretrained, progress, **kwargs)


class CBR(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, padding=1, dilation=1, stride=1, act=True):
        super().__init__()
        self.act = act
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=padding, dilation=dilation, bias=False, stride=stride),
            nn.BatchNorm2d(out_c)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.act:
            x = self.relu(x)
        return x


class channel_attention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(channel_attention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x0 = x
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x0 * self.sigmoid(out)


class spatial_attention(nn.Module):
    def __init__(self, kernel_size=7):
        super(spatial_attention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x0 = x
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        x_cat = self.conv1(x_cat)
        return x0 * self.sigmoid(x_cat)


class decoder_block(nn.Module):
    def __init__(self, in_c, out_c, scale=2):
        super().__init__()
        self.scale = scale
        self.relu = nn.ReLU(inplace=True)
        self.up = nn.Upsample(scale_factor=scale, mode="bilinear", align_corners=True)
        self.c1 = CBR(in_c + out_c, out_c, kernel_size=1, padding=0)
        self.c2 = CBR(out_c, out_c, act=False)
        self.c3 = CBR(out_c, out_c, act=False)
        self.c4 = CBR(out_c, out_c, kernel_size=1, padding=0, act=False)
        self.ca = channel_attention(out_c)
        self.sa = spatial_attention()

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], axis=1)
        x = self.c1(x)
        s1 = x
        x = self.c2(x)
        x = self.relu(x + s1)
        s2 = x
        x = self.c3(x)
        x = self.relu(x + s2 + s1)
        s3 = x
        x = self.c4(x)
        x = self.relu(x + s3 + s2 + s1)
        x = self.ca(x)
        x = self.sa(x)
        return x


class CrossAttentionFusion(nn.Module):
    def __init__(self, resnet_channels, cap_channels, out_channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Conv2d(resnet_channels, out_channels, kernel_size=1, bias=False)
        self.to_k = nn.Conv2d(cap_channels, out_channels, kernel_size=1, bias=False)
        self.to_v = nn.Conv2d(cap_channels, out_channels, kernel_size=1, bias=False)

        self.to_out = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        if resnet_channels == out_channels:
            self.res_proj = nn.Identity()
        else:
            self.res_proj = nn.Sequential(
                nn.Conv2d(resnet_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        self.norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x_res, x_cap):
        B, _, H, W = x_res.shape
        N = H * W
        x_res_orig = self.res_proj(x_res)

        q = self.to_q(x_res)
        k = self.to_k(x_cap)
        v = self.to_v(x_cap)

        q = q.reshape(B, self.num_heads, self.head_dim, N)
        k = k.reshape(B, self.num_heads, self.head_dim, N)
        v = v.reshape(B, self.num_heads, self.head_dim, N)

        attn_scores = torch.matmul(q.transpose(-2, -1), k) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)

        attn_out = torch.matmul(attn_probs, v.transpose(-2, -1))
        attn_out = attn_out.transpose(-2, -1)
        attn_out = attn_out.reshape(B, self.num_heads * self.head_dim, N)
        attn_out = attn_out.reshape(B, self.num_heads * self.head_dim, H, W)

        out = self.to_out(attn_out)
        out = x_res_orig + out
        out = self.norm(out)
        out = self.relu(out)
        return out


class PretrainedCapsuleUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, routing=3):
        super().__init__()
        resnet = resnet50(pretrained=True)
        self.resnet_layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.resnet_layer1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.resnet_layer2 = resnet.layer2
        self.resnet_layer3 = resnet.layer3
        self.resnet_layer4 = resnet.layer4

        self.cap_conv_in = nn.Conv2d(in_channels, 16, kernel_size=5, stride=1, padding=2)
        self.cap1 = CapsuleLayer(t_0=1, z_0=16, t_1=2, z_1=16, s=2, routing=1)
        self.cap2 = CapsuleLayer(t_0=2, z_0=16, t_1=2, z_1=32, s=2, routing=routing)
        self.cap3 = CapsuleLayer(t_0=2, z_0=32, t_1=4, z_1=32, s=2, routing=routing)
        self.cap4 = CapsuleLayer(t_0=4, z_0=32, t_1=4, z_1=64, s=2, routing=routing)
        self.cap5 = CapsuleLayer(t_0=4, z_0=64, t_1=8, z_1=64, s=2, routing=routing)
        cap_channels = [32, 64, 128, 256, 512]

        fused_channels = [64, 128, 256, 512, 1024]
        self.fuse1 = CrossAttentionFusion(64, cap_channels[0], fused_channels[0], num_heads=4)
        self.fuse2 = CrossAttentionFusion(256, cap_channels[1], fused_channels[1], num_heads=4)
        self.fuse3 = CrossAttentionFusion(512, cap_channels[2], fused_channels[2], num_heads=8)
        self.fuse4 = CrossAttentionFusion(1024, cap_channels[3], fused_channels[3], num_heads=8)
        self.fuse_b = CrossAttentionFusion(2048, cap_channels[4], fused_channels[4], num_heads=8)

        self.dec4 = decoder_block(in_c=fused_channels[4], out_c=fused_channels[3])
        self.dec3 = decoder_block(in_c=fused_channels[3], out_c=fused_channels[2])
        self.dec2 = decoder_block(in_c=fused_channels[2], out_c=fused_channels[1])
        self.dec1 = decoder_block(in_c=fused_channels[1], out_c=fused_channels[0])

        self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.final_conv = CBR(fused_channels[0], fused_channels[0] // 2, kernel_size=3, padding=1)
        self.final_out = nn.Conv2d(fused_channels[0] // 2, out_channels, kernel_size=1)

    def forward(self, x):
        s0 = self.resnet_layer0(x)
        s1 = self.resnet_layer1(s0)
        s2 = self.resnet_layer2(s1)
        s3 = self.resnet_layer3(s2)
        s4 = self.resnet_layer4(s3)

        c_in = self.cap_conv_in(x)
        c0_in = torch.unsqueeze(c_in, dim=1)
        c1_pre = self.cap1(c0_in)
        c2_pre = self.cap2(c1_pre)
        c3_pre = self.cap3(c2_pre)
        c4_pre = self.cap4(c3_pre)
        c5_pre = self.cap5(c4_pre)

        c1 = torch.flatten(c1_pre, start_dim=1, end_dim=2)
        c2 = torch.flatten(c2_pre, start_dim=1, end_dim=2)
        c3 = torch.flatten(c3_pre, start_dim=1, end_dim=2)
        c4 = torch.flatten(c4_pre, start_dim=1, end_dim=2)
        c5 = torch.flatten(c5_pre, start_dim=1, end_dim=2)

        f1 = self.fuse1(s0, c1)
        f2 = self.fuse2(s1, c2)
        f3 = self.fuse3(s2, c3)
        f4 = self.fuse4(s3, c4)
        f_b = self.fuse_b(s4, c5)

        d4 = self.dec4(f_b, f4)
        d3 = self.dec3(d4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)

        out = self.final_up(d1)
        out = self.final_conv(out)
        out = self.final_out(out)
        return out


class HybridWaveletCapsuleUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, routing=3, wave_level=2, wt_type='db1'):
        super().__init__()
        resnet = resnet50(pretrained=True)
        self.resnet_layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.resnet_layer1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.resnet_layer2 = resnet.layer2
        self.resnet_layer3 = resnet.layer3
        self.resnet_layer4 = resnet.layer4

        self.wt_enhance0 = WTConv2d(64, 64, wt_levels=wave_level, wt_type=wt_type)
        self.wt_enhance1 = WTConv2d(256, 256, wt_levels=wave_level, wt_type=wt_type)
        self.wt_enhance2 = WTConv2d(512, 512, wt_levels=wave_level, wt_type=wt_type)
        self.wt_enhance3 = WTConv2d(1024, 1024, wt_levels=wave_level, wt_type=wt_type)
        self.wt_enhance4 = WTConv2d(2048, 2048, wt_levels=wave_level, wt_type=wt_type)

        self.cap_conv_in = nn.Conv2d(in_channels, 16, kernel_size=5, stride=1, padding=2)
        self.cap1 = CapsuleLayer(t_0=1, z_0=16, t_1=2, z_1=16, s=2, routing=1)
        self.cap2 = CapsuleLayer(t_0=2, z_0=16, t_1=2, z_1=32, s=2, routing=routing)
        self.cap3 = CapsuleLayer(t_0=2, z_0=32, t_1=4, z_1=32, s=2, routing=routing)
        self.cap4 = CapsuleLayer(t_0=4, z_0=32, t_1=4, z_1=64, s=2, routing=routing)
        self.cap5 = CapsuleLayer(t_0=4, z_0=64, t_1=8, z_1=64, s=2, routing=routing)

        cap_channels = [32, 64, 128, 256, 512]
        fused_channels = [64, 128, 256, 512, 1024]

        self.fuse1 = CBR(64 + cap_channels[0], fused_channels[0])
        self.fuse2 = CBR(256 + cap_channels[1], fused_channels[1])
        self.fuse3 = CrossAttentionFusion(512, cap_channels[2], fused_channels[2], num_heads=8)
        self.fuse4 = CrossAttentionFusion(1024, cap_channels[3], fused_channels[3], num_heads=8)
        self.fuse_b = CrossAttentionFusion(2048, cap_channels[4], fused_channels[4], num_heads=8)

        self.dec4 = decoder_block(in_c=fused_channels[4], out_c=fused_channels[3])
        self.dec3 = decoder_block(in_c=fused_channels[3], out_c=fused_channels[2])
        self.dec2 = decoder_block(in_c=fused_channels[2], out_c=fused_channels[1])
        self.dec1 = decoder_block(in_c=fused_channels[1], out_c=fused_channels[0])

        self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.final_conv = CBR(fused_channels[0], fused_channels[0] // 2, kernel_size=3, padding=1)
        self.final_out = nn.Conv2d(fused_channels[0] // 2, out_channels, kernel_size=1)

        self.ds_out3 = nn.Conv2d(fused_channels[2], out_channels, kernel_size=1)
        self.ds_out2 = nn.Conv2d(fused_channels[1], out_channels, kernel_size=1)

    def forward(self, x):
        s0 = self.resnet_layer0(x)
        s1 = self.resnet_layer1(s0)
        s2 = self.resnet_layer2(s1)
        s3 = self.resnet_layer3(s2)
        s4 = self.resnet_layer4(s3)

        s0_enhanced = self.wt_enhance0(s0)
        s1_enhanced = self.wt_enhance1(s1)
        s2_enhanced = self.wt_enhance2(s2)
        s3_enhanced = self.wt_enhance3(s3)
        s4_enhanced = self.wt_enhance4(s4)

        c_in = self.cap_conv_in(x)
        c0_in = torch.unsqueeze(c_in, dim=1)
        c1_pre = self.cap1(c0_in)
        c2_pre = self.cap2(c1_pre)
        c3_pre = self.cap3(c2_pre)
        c4_pre = self.cap4(c3_pre)
        c5_pre = self.cap5(c4_pre)

        c1 = torch.flatten(c1_pre, start_dim=1, end_dim=2)
        c2 = torch.flatten(c2_pre, start_dim=1, end_dim=2)
        c3 = torch.flatten(c3_pre, start_dim=1, end_dim=2)
        c4 = torch.flatten(c4_pre, start_dim=1, end_dim=2)
        c5 = torch.flatten(c5_pre, start_dim=1, end_dim=2)

        f1 = self.fuse1(torch.cat([s0_enhanced, c1], dim=1))
        f2 = self.fuse2(torch.cat([s1_enhanced, c2], dim=1))
        f3 = self.fuse3(s2_enhanced, c3)
        f4 = self.fuse4(s3_enhanced, c4)
        f_b = self.fuse_b(s4_enhanced, c5)

        d4 = self.dec4(f_b, f4)
        d3 = self.dec3(d4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)

        out_final = self.final_up(d1)
        out_final = self.final_conv(out_final)
        out_final = self.final_out(out_final)

        if self.training:
            out3 = self.ds_out3(d3)
            out3 = F.interpolate(out3, size=x.shape[2:], mode='bilinear', align_corners=True)
            out2 = self.ds_out2(d2)
            out2 = F.interpolate(out2, size=x.shape[2:], mode='bilinear', align_corners=True)
            return out_final, out2, out3
        else:
            return out_final


if __name__ == "__main__":
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        dummy_input = torch.randn(2, 3, 224, 224).to(device)

        try:
            model = HybridWaveletCapsuleUNet(in_channels=3, out_channels=1, wave_level=2, wt_type='db1').to(device)
            model.eval()
            with torch.no_grad():
                print(f"Eval Output: {model(dummy_input).shape}")

            model.train()
            with torch.no_grad():
                outs = model(dummy_input)
                print(f"Train Outputs: {[o.shape for o in outs]}")
        except Exception as e:
            print(e)