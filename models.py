import torch
import torch.nn as nn
import torch.nn.functional as F

class SimplePerceptron(nn.Module):
    def __init__(self, num_classes, input_width=64, input_height=32):
        """
        A simple single-layer perceptron (Linear Classifier).
        
        Args:
            num_classes (int): The number of bird species in your dataset.
            input_width (int): The width of the resized image (default 128).
            input_height (int): The height of the resized image (default 128).
        """
        super(SimplePerceptron, self).__init__()
        
        # Calculate the total number of features after flattening the image
        # 1 channel (grayscale) * width * height
        self.input_size = 1 * input_width * input_height
        
        # PyTorch utility to flatten a tensor from (Batch, Channels, Height, Width) 
        # to (Batch, Channels * Height * Width)
        self.flatten = nn.Flatten()
        
        # The single linear layer mapping directly from pixels to class scores
        self.fc = nn.Linear(self.input_size, num_classes)



    def forward(self, x):
        """
        Defines the forward pass of the model.
        """
        # x comes in with shape: (batch_size, 1, 128, 128)
        x = self.flatten(x) 
        # x is now shape: (batch_size, 16384)
        
        out = self.fc(x)
        # out is shape: (batch_size, num_classes)
        
        # Note: We do not apply Softmax here because the Pipeline uses 
        # nn.CrossEntropyLoss(), which internally combines nn.LogSoftmax() and nn.NLLLoss()
        return out

class myCNN(nn.Module):
    def __init__(self, num_classes):
        """
        A Convolutional Neural Network designed for 64x32 grayscale spectrograms.
        """
        super(myCNN, self).__init__()
        
        # --- Feature Extraction Block ---
        
        # Block 1
        # Input: (Batch, 1, H, W) -> e.g., (32, 1, 32, 64)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Output spatial dimensions halved: (16, 16, 32)
        
        # Block 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Output spatial dimensions halved again: (32, 8, 16)
        
        # Block 3
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Output spatial dimensions halved a third time: (64, 4, 8)

        # --- Classification Block ---
        
        # Calculate flattened size: 64 channels * 4 height * 8 width = 2048
        self.flatten_size = 64 * 4 * 8 
        
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.dropout = nn.Dropout(0.5) # 50% probability to drop a neuron
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        Defines the forward pass of the CNN.
        """
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        # Flatten for Dense Layers
        # x.size(0) is the batch size. -1 tells PyTorch to figure out the remaining dimension (2048)
        x = x.view(x.size(0), -1) 
        
        # Dense Layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        
        # Note: No Softmax here, as CrossEntropyLoss handles it in the pipeline
        return out

class ResidualBlock(nn.Module):
    """
    A standard pre-activation residual block with a projection shortcut
    if in/out channels differ.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.bn1   = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1, bias=False)

        # Projection shortcut when dimensions change
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        out = out + self.shortcut(x)
        return out


class BirdCallCNN(nn.Module):
    """
    A residual CNN tuned for 64×32 (W×H) grayscale birdcall spectrograms.

    Key design decisions vs. the original:
      - Asymmetric pooling: pool time axis faster than frequency axis to
        preserve harmonic structure.
      - Residual blocks: easier gradient flow, better feature reuse.
      - Progressive channel widening: 32 → 64 → 128 → 256.
      - Global Average Pooling: spatial-size agnostic, strong regularizer.
      - Lightweight classifier head: GAP already compresses well; one FC
        layer suffices. Dropout kept mild (0.3) since the block structure
        already regularizes.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()

        # ── Stem ────────────────────────────────────────────────────────────
        # Initial conv to lift from 1 → 32 channels without pooling yet,
        # so we keep full resolution for the first residual stage.
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Output: (B, 32, 32, 64)

        # ── Stage 1 ─────────────────────────────────────────────────────────
        # Asymmetric pool: halve time (W) only → (B, 64, 32, 32)
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 64),
            ResidualBlock(64, 64),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),  # time ÷2
        )
        # Output: (B, 64, 32, 32)

        # ── Stage 2 ─────────────────────────────────────────────────────────
        # Halve both axes → (B, 128, 16, 16)
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128),
            ResidualBlock(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Output: (B, 128, 16, 16)

        # ── Stage 3 ─────────────────────────────────────────────────────────
        # Halve both axes again → (B, 256, 8, 8)
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256),
            ResidualBlock(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Output: (B, 256, 8, 8)

        # ── Head ─────────────────────────────────────────────────────────────
        # GAP collapses spatial dims → (B, 256)
        self.gap        = nn.AdaptiveAvgPool2d(1)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, num_classes)

        self._initialize_weights()

    # ── Weight init ──────────────────────────────────────────────────────────
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ── Optional SpecAugment-style masking (call during training only) ───────
    @staticmethod
    def spec_augment(x: torch.Tensor,
                     freq_mask_param: int = 8,
                     time_mask_param: int = 16) -> torch.Tensor:
        """
        Randomly zero out a horizontal (frequency) and vertical (time) band.
        Call as:  x = BirdCallCNN.spec_augment(x)  inside your training loop.
        """
        _, _, H, W = x.shape
        # Frequency mask
        f  = torch.randint(0, freq_mask_param + 1, (1,)).item()
        f0 = torch.randint(0, max(H - f, 1), (1,)).item()
        x[:, :, f0:f0 + f, :] = 0
        # Time mask
        t  = torch.randint(0, time_mask_param + 1, (1,)).item()
        t0 = torch.randint(0, max(W - t, 1), (1,)).item()
        x[:, :, :, t0:t0 + t] = 0
        return x

    # ── Forward ──────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x)          # (B, 256, 1, 1)
        x = x.flatten(1)         # (B, 256)
        x = self.dropout(x)
        return self.classifier(x)  # raw logits; use CrossEntropyLoss

class myCNN2(nn.Module):
    def __init__(self, num_classes):
        super(myCNN2, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Spatial Dropout: Randomly drops 20% of the 32 feature maps 
        self.drop2d = nn.Dropout2d(p=0.2)
        
        # Block 3
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classification Block
        self.flatten_size = 64 * 4 * 8 
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.dropout = nn.Dropout(0.5) 
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.drop2d(x) # Apply spatial dropout here
        
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        x = x.view(x.size(0), -1) 
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        
        return out


class ResidualBlock(nn.Module):
    """
    A standard Residual Block with two convolutional layers and a skip connection.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        
        # First convolutional layer of the block
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # The Shortcut (Skip Connection)
        self.shortcut = nn.Sequential()
        # If the spatial dimensions change (stride != 1) or the number of channels change,
        # we need to adjust the shortcut so the dimensions match before we add them together.
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 1. Save the original input for the shortcut
        identity = self.shortcut(x)
        
        # 2. Pass data through the convolutions
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # 3. Add the shortcut back BEFORE the final ReLU
        out += identity
        out = F.relu(out)
        
        return out


class myResNet(nn.Module):
    def __init__(self, num_classes):
        """
        A custom lightweight ResNet tailored for 64x32 spectrograms.
        """
        super(myResNet, self).__init__()
        
        # 1. Initial Processing (Keep spatial dimensions 64x32)
        # Input: (Batch, 1, H, W)
        self.in_channels = 16
        self.conv1 = nn.Conv2d(1, self.in_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        
        # 2. Residual Layers
        # Layer 1: No size reduction. Output: 16 channels, 64x32
        self.layer1 = self._make_layer(16, num_blocks=2, stride=1)
        
        # Layer 2: Halve dimensions. Output: 32 channels, 32x16
        self.layer2 = self._make_layer(32, num_blocks=2, stride=2)
        
        # Layer 3: Halve dimensions. Output: 64 channels, 16x8
        self.layer3 = self._make_layer(64, num_blocks=2, stride=2)
        
        # Layer 4: Halve dimensions. Output: 128 channels, 8x4
        self.layer4 = self._make_layer(128, num_blocks=2, stride=2)
        
        # 3. Global Average Pooling & Classification
        # AdaptiveAvgPool2d forces the spatial dimensions to 1x1, regardless of input size
        # This converts our (128, 8, 4) tensor into a tight (128, 1, 1) vector
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        """Helper to stack multiple ResidualBlocks"""
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        # Initial layer
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global Pooling and Classifier
        x = self.avg_pool(x)
        
        # Flatten the 1x1 spatial dimensions so it's just (Batch, 128)
        x = x.view(x.size(0), -1)
        
        x = self.dropout(x)
        out = self.fc(x)
        
        return out 


class myResNet2(nn.Module):
    def __init__(self, num_classes):
        """
        A deeper, wider ResNet inspired by ResNet34, tailored for 64x32 spectrograms.
        """
        super(myResNet2, self).__init__()
        
        # 1. Initial Processing
        # Increased initial feature maps from 16 to 32
        self.in_channels = 32
        self.conv1 = nn.Conv2d(1, self.in_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        
        # 2. Residual Layers (Scaling Width and Depth)
        # Layer 1: 3 blocks. Output: 32 channels, 64x32 spatial
        self.layer1 = self._make_layer(32, num_blocks=3, stride=1)
        
        # Layer 2: 4 blocks. Output: 64 channels, 32x16 spatial
        self.layer2 = self._make_layer(64, num_blocks=4, stride=2)
        
        # Layer 3: 6 blocks (Heavy feature extraction). Output: 128 channels, 16x8 spatial
        self.layer3 = self._make_layer(128, num_blocks=6, stride=2)
        
        # Layer 4: 3 blocks. Output: 256 channels, 8x4 spatial
        self.layer4 = self._make_layer(256, num_blocks=3, stride=2)
        
        # 3. Global Average Pooling & Classification
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Increased dropout to combat the higher capacity network's tendency to overfit
        self.dropout = nn.Dropout(0.5)
        
        # Final fully connected layer takes the 256 channels
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        """Helper to stack multiple ResidualBlocks"""
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        # Initial layer
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global Pooling and Classifier
        x = self.avg_pool(x)
        
        # Flatten the 1x1 spatial dimensions: (Batch, 256)
        x = x.view(x.size(0), -1)
        
        x = self.dropout(x)
        out = self.fc(x)
        
        return out
    
class SeparableConv2d(nn.Module):
    """Depthwise Separable Convolution for massive efficiency gains."""
    def __init__(self, in_channels, out_channels, stride=1):
        super(SeparableConv2d, self).__init__()
        # Depthwise pass (spatial)
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=stride, groups=in_channels, bias=False)
        # Pointwise pass (channel mixing)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention mechanism."""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class AdvancedResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(AdvancedResidualBlock, self).__init__()
        
        # Uses efficient separable convolutions
        self.conv1 = SeparableConv2d(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = SeparableConv2d(out_channels, out_channels, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Attention block
        self.se = SEBlock(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out) # Apply attention before adding shortcut
        out += identity
        return F.relu(out)

class myResNet3(nn.Module):
    def __init__(self, num_classes):
        super(myResNet3, self).__init__()
        
        # Increased to 64 initial channels
        self.in_channels = 64
        self.conv1 = nn.Conv2d(1, self.in_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        
        # Depths: [3, 4, 6, 3] | Widths: [64, 128, 256, 512]
        self.layer1 = self._make_layer(64, num_blocks=3, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=4, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=6, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=3, stride=2)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(AdvancedResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)