import torch.nn as nn


class BasicCNNModule(nn.Module):
    def __init__(
            self,
            num_in_channel:int,
            num_out_channel:int,
            kernel_size:int|tuple[int,int],
            pooling_size:int|tuple[int,int],
            padding:int=1,
            bias:bool=True
    ) -> None:
        super(BasicCNNModule,self).__init__()

        self.module=nn.Sequential(
            nn.Conv2d(
                in_channels=num_in_channel,
                out_channels=num_out_channel,
                kernel_size=kernel_size,
                padding=padding,
                bias=bias
            ),
            nn.BatchNorm2d(num_features=num_out_channel),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pooling_size)
        )

    def forward(self,x):
        out=self.module(x)
        return out
