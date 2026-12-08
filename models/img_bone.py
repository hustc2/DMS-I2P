from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ckpt.checkpoint import load_model_state_dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DINOV3_WEIGHTS = PROJECT_ROOT / "ckpt" / "dinov3_convnext_tiny.pth"

class Convnext_tiny(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        self.dinov3_convnext_tiny = torch.hub.load(
            str(PROJECT_ROOT / "dinov3"),
            "dinov3_convnext_tiny",
            source="local",
            pretrained=pretrained,
            weights=str(DINOV3_WEIGHTS),
        )

    def load_pretrained(self):
        self.dinov3_convnext_tiny.load_state_dict(load_model_state_dict(DINOV3_WEIGHTS))

    def forward(self, x):
        h, w = x.shape[2:]
        h = h//4
        w = w//4
        features = self.dinov3_convnext_tiny.get_intermediate_layers(x, n=4)  # H/4 H/8 H/16 H/32
        features = list(features)
        for i in range(len(features)):           
            features[i] = features[i].reshape(features[i].shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            h = h//2
            w = w//2
        return features


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x, skip_x):
        x = self.upsample(x)
        x = torch.cat([x, skip_x], dim=1)
        x = self.conv(x)
        return x


class ResNetDecoder(nn.Module):

    def __init__(self, encoder_channels, decoder_out_channels):
        super().__init__()

        self.encoder_channels = encoder_channels
        in_channels = self.encoder_channels[-1]

        self.decoder_out_channels = decoder_out_channels

        self.decoder_blocks = nn.ModuleList()

        reversed_skip_channels = self.encoder_channels[:-1][::-1]

        for i in range(len(reversed_skip_channels)):
            skip_channels = reversed_skip_channels[i]
            out_channels = self.decoder_out_channels[i]
            block = DecoderBlock(in_channels, skip_channels, out_channels)
            self.decoder_blocks.append(block)
            in_channels = out_channels

        final_out_channels = self.decoder_out_channels[-1]

        self.final_stage = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, final_out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(final_out_channels),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, features):
        out = []
        x = features[-1]
        skip_connections = features[:-1][::-1]

        for i, block in enumerate(self.decoder_blocks):
            skip_x = skip_connections[i]
            x = block(x, skip_x)
            out.append(x)

        x = self.final_stage(x)
        out.append(x)
        return out

class ImgBone(nn.Module):
    def __init__(self, pretrained_backbone=True):
        super().__init__()
        self.atten = nn.ModuleList([nn.MultiheadAttention(embed_dim=96, num_heads=4, dropout=0.0, batch_first=True),
                                    nn.MultiheadAttention(embed_dim=192, num_heads=4, dropout=0.0, batch_first=True),
                                    nn.MultiheadAttention(embed_dim=384, num_heads=4, dropout=0.0, batch_first=True),
                                    nn.MultiheadAttention(embed_dim=768, num_heads=4, dropout=0.0, batch_first=True)])
        self.linear = nn.ModuleList([nn.Linear(96*3, 96), nn.Linear(192*3, 192), nn.Linear(384*3, 384), nn.Linear(768*3, 768)])
        self.resnet = Convnext_tiny(pretrained=pretrained_backbone)
        for p in self.resnet.parameters():
            p.requires_grad = False
        encoder_channels = [96, 192, 384, 768]
        decoder_out_channels = [512, 384, 256, 128]
        self.decoder = ResNetDecoder(encoder_channels, decoder_out_channels)
        self.out_layer = nn.Sequential(
            nn.Conv2d(128+256+384+512, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x, depth):
        depth = depth.repeat(1, 3, 1, 1)

        img_features = self.resnet(x)
        depth_features = self.resnet(depth)

        features = []
        for f_rgb, f_depth, atten, linear in zip(img_features, depth_features, self.atten, self.linear):
            b, c, h, w = f_rgb.shape
            f_rgb = f_rgb.permute(0, 2, 3, 1).reshape(-1, 1, c)
            f_depth = f_depth.permute(0, 2, 3, 1).reshape(-1, 1, c)
            f_fusion = torch.concat([f_rgb, f_depth], axis=1)
            f_atten, _ = atten(f_fusion, f_fusion, f_fusion)
            f_atten = f_atten.sum(axis=1).reshape(b, h*w, c)
            f_rgb = f_rgb.reshape(b, h*w, c)
            f_depth = f_depth.reshape(b, h*w, c)
            feat = torch.concat([f_rgb, f_depth, f_atten], axis=2)
            feat = linear(feat)
            feat = feat.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
            features.append(feat)

        feature_coarse1 = features[-1]
        output = self.decoder(features)
        feature_coarse2 = output[0]
        feature_coarse3 = output[1]

        full_res_features = []
        for feat in output:
            full_res_features.append(F.interpolate(feat, size=x.shape[2:], mode='bilinear', align_corners=False))
        feature_fine = torch.cat(full_res_features, dim=1)
        feature_fine = self.out_layer(feature_fine)

        return feature_coarse1, feature_coarse2, feature_coarse3, feature_fine
