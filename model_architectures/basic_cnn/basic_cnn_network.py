import math
import torch.nn as nn

from model_architectures.basic_cnn.basic_cnn_module import BasicCNNModule

from settings import Settings


class BasicCnnNetwork(nn.Module):
    def __init__(
            self,
            num_out_channels:list=Settings.CNN_NETWORK_HYPERPARAMS["num_out_channels"],
            kernel_sizes:list=Settings.CNN_NETWORK_HYPERPARAMS["kernel_sizes"],
            pooling_sizes:list=Settings.CNN_NETWORK_HYPERPARAMS["pooling_sizes"],
            paddings:list=Settings.CNN_NETWORK_HYPERPARAMS["paddings"],
            biases:list=Settings.CNN_NETWORK_HYPERPARAMS["biases"],
            linear_hidden_dim:int=Settings.CNN_NETWORK_HYPERPARAMS["linear_hidden_dim"],
            out_dim:int=Settings.CNN_NETWORK_HYPERPARAMS["out_dim"],
            kaiming_initialization:bool=Settings.CNN_NETWORK_HYPERPARAMS["kaiming_initialization"]

    ):
        super(BasicCnnNetwork,self).__init__()

        self.num_out_channels=num_out_channels
        self.kernel_sizes=kernel_sizes
        self.pooling_sizes=pooling_sizes
        self.paddings=paddings
        self.biases=biases
        self.kaiming_init=kaiming_initialization

        self.linear_hidden_dim=linear_hidden_dim
        self.out_dim=out_dim

        self.num_in_channels=[1]
        self.num_in_channels.extend(num_out_channels[1:])

        self.cnn_network=nn.Sequential(
            *[
                BasicCNNModule(
                    num_in_channel=in_channel,
                    num_out_channel=out_channel,
                    kernel_size=ksize,
                    pooling_size=p_size,
                    padding=pad,
                    bias=b


                )
                for in_channel,out_channel,ksize,p_size,pad,b in zip(
                    self.num_in_channels,
                    self.num_out_channels,
                    self.kernel_sizes,
                    self.pooling_sizes,
                    self.paddings,
                    self.biases
                )
            ]
        )

        self.img_dim_after_conv=Settings.INPUT_IMG_DIM
        for ksize in kernel_sizes:
            if isinstance(ksize,list):
                self.img_dim_after_conv[1]/=ksize[0]
                self.img_dim_after_conv[2]/=ksize[1]

            else:
                self.img_dim_after_conv[1]/=ksize
                self.img_dim_after_conv[2]/=ksize

        self.img_dim_after_conv[0]=int(self.num_out_channels[-1])
        self.img_dim_after_conv[1]=int(self.img_dim_after_conv[1])
        self.img_dim_after_conv[2]=int(self.img_dim_after_conv[2])

        self.linear_layer_in_features=(
            self.img_dim_after_conv[0]*
            self.img_dim_after_conv[1]*
            self.img_dim_after_conv[2]
        )

        self.linear_hidden_linear=nn.Linear(
            in_features=self.linear_layer_in_features,
            out_features=self.linear_hidden_dim
        )
        self.relu=nn.ReLU(inplace=True)
        self.out_layer=nn.Linear(
            in_features=self.linear_hidden_dim,
            out_features=self.out_dim
        )

        if self.kaiming_init:
            self._init_weights()


    def _init_weights(self):
        for m in self.modules():
            if type(m) in {
                nn.Linear,nn.Conv2d
            }:
                nn.init.kaiming_normal_(
                    m.weight.data,
                    a=0,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if m.bias is not None:
                    fan_in,fan_out=nn.init._calculate_fan_in_and_fan_out(
                        m.weight.data
                    )
                    bound=1/math.sqrt(fan_out)
                    nn.init.normal_(m.bias,-bound,bound)



    def forward(self,x):
        out=self.cnn_network(x)
        out=out.view(-1,self.linear_layer_in_features)
        out=self.linear_hidden_linear(out)
        out=self.relu(out)
        out=self.out_layer(out)

        return out


if __name__=="__main__":
    print(50*"-")
    print("Basic CNN Network")
    print(50 * "-")

    model=BasicCnnNetwork()

    numel_list=[p.numel() for p in model.parameters()]
    num_params=sum(numel_list)
    model_size=num_params*4/10**3

    print(f"Number of Parameters: {num_params}")
    print(f"Model Size (In KB): {model_size:.2f}")
