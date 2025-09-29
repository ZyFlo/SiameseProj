import torch

class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, input1, input2, y):
        diff = input1 - input2
        dist_sq = torch.sum(torch.pow(diff, 2), dim=1)
        dist = torch.sqrt(dist_sq)
        # y==0 -> similar, use dist_sq loss; y==1 -> different, use max(margin - dist, 0) squared
        loss = (1 - y) * dist_sq + y * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2)
        loss = torch.sum(loss) / (2.0 * input1.size(0))
        return loss
