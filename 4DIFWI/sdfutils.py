import torch
import torch.nn.functional as F
import numpy as np

def smooth_indicator(phi, epsilon=0.05):
    """
    Implements the transition function a(x) to delineate salt from sediment.
    """
    a = torch.zeros_like(phi)
    
    # Mask for the transition region: -epsilon <= phi <= epsilon
    mask = (phi >= -epsilon) & (phi <= epsilon)
    
    # Equation 4: Smooth transition logic
    pi = np.pi
    val = 0.5 * (1 + phi[mask]/epsilon + (1/pi) * torch.sin(pi * phi[mask] / epsilon))
    
    a[mask] = val
    a[phi > epsilon] = 1.0
    a[phi < -epsilon] #remains 0.0
    
    return a

def batch_tv(data):
    """
    Calculate the total variation (TV) score for a batch of images or volumes.
    It supports 3D data, interpreted as a batch of 2D images (batch size, height, width), and 4D data,
    interpreted as a batch of 3D volumes (batch size, depth, height, width).

    Parameters
    ----------
    data : torch.Tensor or np.ndarray
        The input data for which to compute the total variation score. 

    Returns
    -------
    int or float
        The total variation score for the batch. This score is the sum of the absolute differences
        for all adjacent pixel pairs in 2D images, or adjacent voxel pairs in 3D volumes,
        across the entire batch.
    """
    
    dims = data.shape
    score = 0
    if len(dims) == 3:
        for i in range(data.shape[0]):
            vol = data[i]       
            diff1 = vol[1:] - vol[:-1]
            diff2 = vol[:, 1:] - vol[:, :-1]
            res1 = diff1.abs().sum()
            res2 = diff2.abs().sum()
            score += res1 + res2 

    elif len(dims) == 4:
        for i in range(data.shape[0]):
            vol = data[i]        
            diff1 = vol[1:, :, :] - vol[:-1, :, :]
            diff2 = vol[:, 1:, :] - vol[:, :-1, :]
            diff3 = vol[:, :, 1:] - vol[:, :, :-1]
            res1 = diff1.abs().sum()
            res2 = diff2.abs().sum()
            res3 = diff3.abs().sum()
            score += res1 + res2 + res3 

    else:
        raise ValueError("Unsupported data dimensionality. Expected 3 or 4 dimensions, got {}.".format(data.dim()))
        
    return score

def gradient(phi):
    # phi: (H, W)

    dx = phi[:, 1:] - phi[:, :-1]   # horizontal (x-direction)
    dy = phi[1:, :] - phi[:-1, :]   # vertical (y-direction)

    # pad to original size
    dx = F.pad(dx, (0,1,0,0))  # pad last column
    dy = F.pad(dy, (0,0,0,1))  # pad last row

    return dx, dy
    
def laplacian(phi):
    # Replicate borders before differencing
    phi_pad = F.pad(phi.unsqueeze(0).unsqueeze(0), 
                    (1,1,1,1), mode='replicate').squeeze()
    lap = (
        -4 * phi
        + phi_pad[1:-1, 2:]    # right
        + phi_pad[1:-1, :-2]   # left
        + phi_pad[2:,  1:-1]   # down
        + phi_pad[:-2, 1:-1]   # up
    )
    return torch.norm(lap, 1)

    
def sdf_loss(phi):
    dx, dy = gradient(phi)
    grad_norm = torch.sqrt(dx**2 + dy**2 + 1e-8)
    return torch.norm(grad_norm-torch.ones_like(grad_norm),2)
    
# def sign_loss(phi, mask_neg, mask_pos):
#     loss_neg = mask_neg*phi
#     loss_neg = torch.maximum(loss_neg,torch.zeros_like(loss_neg))**2
#     loss_neg = loss_neg.sum()

#     loss_pos = mask_pos*phi
#     loss_pos = torch.maximum(-loss_pos,torch.zeros_like(loss_neg))**2
#     loss_pos = loss_pos.sum()

    return loss_neg+loss_pos
    
def total_variation_loss(x):
    """
    x: (B, C, H, W)
    """
    dx = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
    dy = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])

    return dx.sum()+dy.sum()

# def sign_loss(phi,img,threshold=-5):
#     mask_pos = (img<threshold).float()
#     mask_neg = 1-mask_pos

#     loss_neg = mask_neg*phi
#     loss_neg = torch.maximum(loss_neg,torch.zeros_like(loss_neg))**2
#     loss_neg = loss_neg.sum()

#     loss_pos = mask_pos*phi
#     loss_pos = torch.maximum(-loss_pos,torch.zeros_like(loss_neg))**2
#     loss_pos = loss_pos.sum()

#     return loss_neg+loss_pos

def sign_loss(phi,prior,threshold=-5):
    mask_pos = (prior>0).float()
    mask_neg = (prior<0).float()

    loss_neg = mask_neg*phi
    loss_neg = torch.maximum(loss_neg,torch.zeros_like(loss_neg))**2
    loss_neg = loss_neg.sum()

    loss_pos = mask_pos*phi
    loss_pos = torch.maximum(-loss_pos,torch.zeros_like(loss_neg))**2
    loss_pos = loss_pos.sum()

    return loss_neg+loss_pos

def gaussian_random_field(shape, corr_length=5.0, std=1.0, mean=0.0, seed=None):
    """
    Generate a zero-mean Gaussian random field with approximate
    Gaussian spatial correlation using an FFT-based filter.

    Parameters
    ----------
    shape : tuple of int
        Grid shape, e.g. (nx, ny) or (nx, ny, nz).
    corr_length : float
        Correlation length in grid units (larger = smoother field).
    std : float
        Desired standard deviation of the final field.
    mean : float
        Desired mean of the final field.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    field : ndarray
        Gaussian random field of shape `shape`.
    """
    rng = np.random.default_rng(seed)
    # 1. White noise
    white = rng.normal(size=shape)

    # 2. FFT of white noise
    f_white = np.fft.fftn(white)

    # 3. Build Gaussian filter in k-space
    k_axes = [2 * np.pi * np.fft.fftfreq(n) for n in shape]
    k_grids = np.meshgrid(*k_axes, indexing="ij")
    k2 = np.zeros(shape, dtype=float)
    for k in k_grids:
        k2 += k**2

    # Gaussian in k-space corresponds to Gaussian correlation in x-space
    filt = np.exp(-0.5 * (corr_length**2) * k2)

    # 4. Apply filter and inverse FFT
    f_colored = f_white * filt
    field = np.fft.ifftn(f_colored).real

    # 5. Normalize to desired mean/std
    field -= field.mean()
    curr_std = field.std()
    if curr_std > 0:
        field *= (std / curr_std)
    field += mean

    return field
