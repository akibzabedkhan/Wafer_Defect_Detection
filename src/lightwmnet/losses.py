"""
Loss functions, Section 3.4.

L = L_Dice + L_Cross   (Eq. 13)

L_Dice (Eq. 14) is defined per-pixel in the paper; we apply it per
segmentation class and average (standard multi-class Dice), which reduces
to Eq. 14 exactly in the binary case.

L_Cross (Eq. 15) is defined for an 8-bit one-hot label. Because WM38K
labels are *multi-label* (several bits can be 1 for mixed defects), the
literal categorical cross-entropy in Eq. 15 doesn't directly apply once
more than one bit is active; we implement it as binary cross-entropy per
bit (BCEWithLogits), which is the standard multi-label generalisation of
that formula and reduces to it in the single-label case.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes: int, smooth: float = 1.0, ignore_background: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_background = ignore_background

    def forward(self, logits, target):
        """logits: (B, C, H, W); target: (B, H, W) int64 class indices."""
        probs = F.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        start = 1 if self.ignore_background else 0
        probs = probs[:, start:]
        target_oh = target_oh[:, start:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_oh, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(target_oh, dim=dims)
        dice_per_class = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice_per_class.mean()


class LightWMNetLoss(nn.Module):
    def __init__(self, num_seg_classes: int, dice_weight: float = 1.0,
                 cls_weight: float = 1.0, ignore_background_in_dice: bool = False):
        super().__init__()
        self.dice = MultiClassDiceLoss(num_seg_classes, ignore_background=ignore_background_in_dice)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.cls_weight = cls_weight

    def forward(self, seg_logits, cls_logits, seg_target, cls_target):
        l_dice = self.dice(seg_logits, seg_target)
        l_cross = self.bce(cls_logits, cls_target.float())
        total = self.dice_weight * l_dice + self.cls_weight * l_cross
        return total, {"dice": l_dice.item(), "cross": l_cross.item(), "total": total.item()}
