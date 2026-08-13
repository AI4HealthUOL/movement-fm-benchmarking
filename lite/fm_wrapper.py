from torch import nn


class FMWrapperBase(nn.Module):
    """Base class for fms wrappers.
    """

    def __init__(self, num_classes, num_output_tokens):
        super().__init__()
        self.num_classes = num_classes
        self.num_output_tokens = num_output_tokens

    def get_model_transforms(self, tfms_lst):
        """
        Note: before ToTensor (ts, ch) -> output (ch, ts).
        """
        return tfms_lst
