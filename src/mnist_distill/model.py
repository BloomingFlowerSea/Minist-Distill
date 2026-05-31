from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MLP(nn.Module):
    """用于 MNIST 蒸馏实验的全连接网络。

    Hinton 等 2015 年论文里的 MNIST 实验使用的是多层全连接 ReLU 网络：
    - 大模型 teacher: 两个隐藏层，每层 1200 个 ReLU 单元，使用 dropout 和权重约束。
    - 小模型 student: 两个隐藏层，每层 800 个 ReLU 单元，不使用额外正则。

    这里把网络写成可配置 MLP，teacher/student 只是在隐藏层宽度和 dropout 上不同。
    forward 返回的是 logits，也就是未经过 softmax 的原始输出。训练时：
    - 普通监督学习使用 nn.CrossEntropyLoss，它内部会处理 softmax。
    - 蒸馏学习使用 softmax(logits / temperature) 或 log_softmax(logits / temperature)。
    """

    def __init__(
        self,
        *,
        input_dim: int = 28 * 28,
        hidden_sizes: Sequence[int] = (1200, 1200),
        num_classes: int = 10,
        dropout: float = 0.0,
        input_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.num_classes = num_classes
        self.dropout = dropout
        self.input_dropout = input_dropout

        layers: list[nn.Module] = []

        # 输入 dropout 只在训练模式下生效；eval() 时 PyTorch 会自动关闭。
        if input_dropout > 0.0:
            layers.append(nn.Dropout(p=input_dropout))

        in_features = input_dim
        for hidden_size in self.hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU(inplace=True))

            # hidden dropout 放在 ReLU 后，是全连接网络里常见的写法。
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))

            in_features = hidden_size

        # 最后一层输出 10 个类别的 logits，不加 softmax。
        layers.append(nn.Linear(in_features, num_classes))

        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """初始化线性层参数。

        ReLU 网络使用 Kaiming 初始化更合适；bias 初始化为 0。
        """

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # DataLoader 可以返回 (N, 1, 28, 28)，也可以在 dataset 中 flatten 成 (N, 784)。
        # 这里兼容两种输入，方便后面训练脚本切换数据预处理方式。
        if x.ndim > 2:
            x = x.view(x.size(0), -1)
        return self.net(x)

    @torch.no_grad()
    def apply_max_norm(self, max_norm: float = 4.0) -> None:
        """对 Linear 层的输入权重向量施加 max-norm 约束。

        论文中的 teacher 使用了 dropout 论文里的 weight constraints。
        这个方法不会自动运行；训练脚本里需要在 optimizer.step() 之后调用：

            optimizer.step()
            model.apply_max_norm(4.0)

        Linear.weight 的形状是 (out_features, in_features)，每一行对应一个输出单元
        的输入权重向量，所以这里按 dim=1 约束每一行的 L2 范数。
        """

        if max_norm <= 0:
            raise ValueError(f"max_norm must be positive, got {max_norm}")

        for module in self.modules():
            if isinstance(module, nn.Linear):
                norms = module.weight.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
                desired = norms.clamp(max=max_norm)
                module.weight.mul_(desired / norms)


def create_teacher_model(
    *,
    dropout: float = 0.5,
    input_dropout: float = 0.2,
) -> MLP:
    """创建论文 MNIST 实验中的大模型 teacher。

    论文描述为 two hidden layers of 1200 rectified linear hidden units，并使用 dropout
    和 weight constraints。weight constraints 需要在训练脚本里调用 apply_max_norm。
    """

    return MLP(
        hidden_sizes=(1200, 1200),
        dropout=dropout,
        input_dropout=input_dropout,
    )


def create_student_model(hidden_size: int = 800) -> MLP:
    """创建两层 ReLU student。

    默认 hidden_size=800，对应论文中提到的 smaller net。也可以传 300 或 30，
    用来复现实验里不同容量的 distilled net。
    """

    return MLP(
        hidden_sizes=(hidden_size, hidden_size),
        dropout=0.0,
        input_dropout=0.0,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """统计模型中需要训练的参数数量。"""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

