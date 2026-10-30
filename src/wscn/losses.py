"""
Losses from the official WSCN repo (src/models/loss.py), in PyTorch.

* npairs_contrastive_loss : tfa.losses.npairs_loss on l2-normalised
  embeddings with temperature (SupervisedContrastiveLoss, T=0.05).
* bce_dice_loss           : mean per-pixel BCE + (1 - Dice), Dice computed
  over the whole batch (Keras flatten), smooth = keras epsilon (1e-7).
* classification          : categorical cross-entropy on the 38-way softmax.
"""
import torch
import torch.nn.functional as F

EPS = 1e-7


def npairs_contrastive_loss(embeddings, class_ids, temperature=0.05):
    z = F.normalize(embeddings, dim=1)
    logits = z @ z.t() / temperature
    same = (class_ids[:, None] == class_ids[None, :]).float()
    target = same / same.sum(dim=1, keepdim=True)
    return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def dice_coef(y_true, y_pred, smooth=EPS):
    t, p = y_true.flatten(), y_pred.flatten()
    inter = (t * p).sum()
    return (2.0 * inter + smooth) / ((t * t).sum() + (p * p).sum() + smooth)


def bce_dice_loss(seg_logits, mask):
    prob = torch.sigmoid(seg_logits.float())
    bce = F.binary_cross_entropy_with_logits(seg_logits.float(), mask, reduction="mean")
    return bce + (1.0 - dice_coef(mask, prob))


class WSCNLoss(torch.nn.Module):
    """Keras compiled the two outputs with weight 1 each: total = seg + cls."""
    def forward(self, seg_logits, cls_logits, mask, class_ids):
        seg = bce_dice_loss(seg_logits, mask)
        cls = F.cross_entropy(cls_logits.float(), class_ids)
        return seg + cls, {"seg": seg.item(), "cls": cls.item(), "total": (seg + cls).item()}
