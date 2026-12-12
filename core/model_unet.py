"""3D U-Net model (Person B). Built with MONAI."""
from monai.networks.nets import UNet


def build_unet(in_channels: int = 1, out_channels: int = 2) -> UNet:
    """Return a 3D U-Net. out_channels=2 -> background (0) and lesion (1)."""
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm="INSTANCE",
    )
