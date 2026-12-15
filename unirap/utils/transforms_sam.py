import torch
import torchvision.transforms as T
import torch.nn.functional as F

HIERA_MEAN = [123.675, 116.28, 103.53]
HIERA_STD = [58.395, 57.12, 57.375]


class ToTensor:
    def __call__(self, images):
        return images.float().permute(0, 3, 1, 2) # [B, C, H, W]


class ResizeLongestSide:
    def __init__(self, target_length):
        self.target_length = target_length

    def get_size(self, oldh, oldw):
        scale = self.target_length * 1.0 / max(oldh, oldw)
        return int(oldh * scale + 0.5), int(oldw * scale + 0.5)

    def __call__(self, images):
        _, _, H, W = images.shape
        newh, neww = self.get_size(H, W)

        return F.interpolate(
            images,
            size=(newh, neww),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )


class Normalize:
    def __call__(self, images):
        mean = images.new_tensor(HIERA_MEAN)[None, :, None, None]
        std = images.new_tensor(HIERA_STD)[None, :, None, None]
        return (images - mean) / std


class PadToSquareLeftUp:
    def __init__(self, size):
        self.size = size

    def __call__(self, images):
        _, _, H, W = images.shape
        padh = self.size - H
        padw = self.size - W

        return F.pad(images, (0, padw, 0, padh), value=0.0)

class PadToSquareCenter:
    """
    Pad image to a square of target size, using centered padding.
    """
    def __init__(self, size, pad_value=0.0):
        self.size = size
        self.pad_value = pad_value

    def __call__(self, images):
        # images: [B, C, H, W]
        _, _, H, W = images.shape
        pad_h = self.size - H
        pad_w = self.size - W

        # split padding for top/bottom and left/right
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # F.pad format: (left, right, top, bottom)
        return F.pad(images, (pad_left, pad_right, pad_top, pad_bottom), value=self.pad_value)

def get_sam2_transform(size):
    return T.Compose([
        ToTensor(),
        ResizeLongestSide(size),
        Normalize(),
        PadToSquareCenter(size),  # Center padding
    ])

# def get_sam2_transform(size):
#     return T.Compose([
#         ToTensor(),
#         ResizeLongestSide(size),
#         Normalize(),
#         PadToSquareLeftUp(size), # left up
#     ])




class PreprocessResizePadMask:
    """
    Resize mask to match image pipeline (ResizeLongestSide + PadToSquare).

    Arguments:
        target_size (int): Target long side size (model input size).
        pad_value (int, optional): Value to fill padding. Default 0 (background).
    """

    def __init__(self, target_size: int, pad_value: int = 0):
        self.target_size = target_size
        self.pad_value = pad_value

    @staticmethod
    def get_resize_size(h: int, w: int, target_size: int):
        scale = target_size / max(h, w)
        return int(h * scale + 0.5), int(w * scale + 0.5)

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mask (torch.Tensor): shape [B, 1, H, W] or [1, 1, H, W], dtype=int/long
        Returns:
            torch.Tensor: resized and padded mask, shape [B, 1, target_size, target_size], dtype=long
        """
        B, C, H, W = mask.shape
        target_h, target_w = self.get_resize_size(H, W, self.target_size)

        # Step 1: resize
        mask_resized = F.interpolate(
            mask.float(),  # convert to float for interpolate
            size=(target_h, target_w),
            mode='nearest'
        )

        # Step 2: pad to square
        pad_h = self.target_size - target_h
        pad_w = self.target_size - target_w

        mask_padded = F.pad(
            mask_resized,
            (0, pad_w, 0, pad_h),  # pad (left, right, top, bottom)
            value=self.pad_value
        )

        return mask_padded.long()

class PreprocessResizePadMaskCenter:
    """
    Resize mask to match image pipeline (ResizeLongestSide + centered PadToSquare).

    Arguments:
        target_size (int): Target long side size (model input size).
        pad_value (int, optional): Value to fill padding. Default 0 (background).
    """

    def __init__(self, target_size: int, pad_value: int = 0):
        self.target_size = target_size
        self.pad_value = pad_value

    @staticmethod
    def get_resize_size(h: int, w: int, target_size: int):
        scale = target_size / max(h, w)
        return int(h * scale + 0.5), int(w * scale + 0.5)

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mask (torch.Tensor): shape [B, 1, H, W] or [1, 1, H, W], dtype=int/long
        Returns:
            torch.Tensor: resized and centered-padded mask, shape [B, 1, target_size, target_size], dtype=long
        """
        B, C, H, W = mask.shape
        target_h, target_w = self.get_resize_size(H, W, self.target_size)

        # Step 1: resize using nearest
        mask_resized = F.interpolate(
            mask.float(),
            size=(target_h, target_w),
            mode='nearest'
        )

        # Step 2: compute centered padding
        pad_h = self.target_size - target_h
        pad_w = self.target_size - target_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # Step 3: pad to target size
        mask_padded = F.pad(
            mask_resized,
            (pad_left, pad_right, pad_top, pad_bottom),
            value=self.pad_value
        )

        return mask_padded.long()