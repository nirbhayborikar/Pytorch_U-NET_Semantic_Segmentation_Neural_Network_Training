import torch # its as main pytorch library, it provides tensor operation, device management and core functions.
import torch.nn as nn # importing the neural network module from PyTorch. 
import torchvision.transforms.functional as TF # import image tranfrom utilities from torchvision. It is commonly used for image preprocessing or augmentation.

class DoubleConv(nn.Module): # Define new class named DoubleConv, inherits from nn.Module, which is a base class for all PyTorch Models and layers.
    def __init__(self, in_channels, out_channels): # Declare constructor method, init is a method called automatic when created class object
        super(DoubleConv, self).__init__() # calls the parent class nn.Module Constructor, this is required so the parent can initialize internal state used by PyTorch
        self.conv = nn.Sequential( # creates a seq. container, it stacks modules in order and runs input through them one after other. This makes block reusable as a single layer(cobination of layer) in the network.
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),# adds a 2d convolution layer
            #   no. of input channels, no. of filters/output channels, kernel size 3x3, stride of 1(moves one pixel at a time), padding of 1(keep) 
            # bias=False, a convolution layer normally has weights (the main filter values), a bias term (a pre output channel offset added after convolution)
            # output =conv(input) + bias, if false the lyer layer does not use the extra offset

            nn.BatchNorm2d(out_channels), 
            #1. BatchNorm2d it normalize the output channel values to have mean 0 and variance 1
            #2. then optionally scales and shifts them with learned parameters (gamma and beta)
            #3. As batch normalization already does a learned shift, the convolution's own bias becomes redundant.
            #4. It just adds extra parameters and is usually unnecessary
            #5. so we set bias=False to keep the model simpler

            
            nn.ReLU(inplace=True), 
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

        ) # this container behave like one combined layer in the network.


