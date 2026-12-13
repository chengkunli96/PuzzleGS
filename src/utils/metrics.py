#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from skimage.metrics import structural_similarity


def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

def psnr(img1, img2):
    return 20 * torch.log10(1.0 / torch.sqrt(mse(img1, img2)))

def ssim(img1, img2):
    # 3, h, w
    assert img1.shape == img2.shape
    assert img1.shape[0] == 3 and len(img1.shape) == 3
    img1 = img1.detach().cpu().numpy()
    img2 = img2.detach().cpu().numpy()
    return structural_similarity(img1, img2, channel_axis=0, data_range=1.0)


lpips_vgg = None

def lpips(img1, img2):
    global lpips_vgg
    if lpips_vgg is None:
        from lpips import LPIPS
        lpips_vgg = LPIPS(net="vgg").to(img1.device)
    else:
        lpips_vgg = lpips_vgg.to(img1.device)
    score = lpips_vgg(img1.unsqueeze(0), img2.unsqueeze(0), normalize=True)
    return score.item()
