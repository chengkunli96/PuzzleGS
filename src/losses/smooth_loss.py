import torch

def smooth_loss(rgb, value, mask=None, gamma=0.1):
    # 3, H, W 
    # C, H, W
    bilateral_filter = lambda x: torch.exp(-torch.abs(x).sum(0, keepdim=True) / gamma)
    loss = lambda x: torch.sum(torch.abs(x))
    w1 = bilateral_filter(rgb[:,:,:-1] - rgb[:,:,1:])
    w2 = bilateral_filter(rgb[:,:-1,:] - rgb[:,1:,:])
    w3 = bilateral_filter(rgb[:,:-1,:-1] - rgb[:,1:,1:])
    w4 = bilateral_filter(rgb[:,1:,:-1] - rgb[:,:-1,1:])

    if mask is not None:
        mask = mask.float()
        w1 *= mask[:,:,:-1] * mask[:,:,1:]
        w2 *= mask[:,:-1,:] * mask[:,1:,:]
        w3 *= mask[:,:-1,:-1] * mask[:,1:,1:]
        w4 *= mask[:,1:,:-1] * mask[:,:-1,1:]

    L1 = loss(w1 * (value[:,:,:-1] - value[:,:,1:])) / (torch.sum(w1) + 1e-6)
    L2 = loss(w2 * (value[:,:-1,:] - value[:,1:,:])) / (torch.sum(w2) + 1e-6)
    L3 = loss(w3 * (value[:,:-1,:-1] - value[:,1:,1:])) / (torch.sum(w3) + 1e-6)
    L4 = loss(w4 * (value[:,1:,:-1] - value[:,:-1,1:])) / (torch.sum(w4) + 1e-6)

    return (L1+L2+L3+L4) / 4
