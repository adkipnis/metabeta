import torch
from torch import nn
from torch.nn import functional as F

from metabeta.utils.activations import get_activation
from metabeta.utils.initializers import (
    get_initializer,
    zero_initializer,
    last_zero_initializer,
    weight_norm_initializer,
)


class ResidualBlock(nn.Module):
    """Residual Block with optional GLU or FiLM context conditioning:
    Linear -> Norm -> Activation -> Dropout -> Linear -> Norm -> (GLU | FiLM ->) Residual Sum

    use_glu:  context is projected to d_hidden, gated with h via GLU.
    use_film: context produces (gamma, beta); h <- (1 + gamma) * h + beta before residual.
              Zero-initialized so FiLM starts as identity.
    """

    def __init__(
        self,
        d_hidden: int,
        d_context: int = 0,
        use_bias: bool = True,
        layer_norm: bool = False,
        pre_norm: bool = False,
        eps: float = 1e-3,  # numerical stability in layer norm denominator
        activation: str = 'ReLU',
        dropout: float = 0.0,
        use_glu: bool = False,
        use_film: bool = False,
        rscale: float = 0.1,  # residual scale
        cscale: float = 0.1,  # context scale
    ):
        super().__init__()
        self._rscale = nn.Parameter(torch.tensor(rscale))
        self.cscale = cscale

        # main layers
        layers = []
        if layer_norm and pre_norm:
            layers += [nn.LayerNorm(d_hidden, eps=eps, elementwise_affine=True)]
        layers += [nn.Linear(d_hidden, d_hidden, bias=use_bias)]
        if layer_norm and not pre_norm:
            layers += [nn.LayerNorm(d_hidden, eps=eps, elementwise_affine=True)]
        layers += [get_activation(activation)]
        if dropout:
            layers += [nn.Dropout(dropout)]
        layers += [nn.Linear(d_hidden, d_hidden, bias=use_bias)]
        self.layers = nn.Sequential(*layers)

        # projection layer for GLU
        self.proj = None
        if d_context and use_glu:
            self.proj = nn.Linear(d_context, d_hidden, bias=use_bias)

        # FiLM modulation: context -> (gamma, beta), h <- (1 + gamma) * h + beta
        self.film_proj = None
        if d_context and use_film:
            self.film_proj = nn.Linear(d_context, 2 * d_hidden, bias=True)

    @property
    def rscale(self) -> torch.Tensor:
        return F.softplus(self._rscale).clamp(max=1)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        h = self.layers(x)
        if context is not None:
            if self.film_proj is not None:
                gamma, beta = self.film_proj(context).chunk(2, dim=-1)
                h = (1 + gamma) * h + beta
            elif self.proj is not None:
                ctx = self.cscale * self.proj(context)
                h = torch.cat([h, ctx], dim=-1)
                h = F.glu(h, dim=-1)
        h = x + self.rscale * h
        return h


class ResidualNet(nn.Module):
    """Residual Feedforward Network:
    Linear -> Dropout -> [RB] * depth -> Linear -> Dropout
    """

    def __init__(
        self,
        d_input: int,
        d_hidden: int,
        d_output: int,
        depth: int,
        d_context: int = 0,
        use_bias: bool = True,
        layer_norm: bool = False,
        pre_norm: bool = False,
        activation: str = 'ReLU',
        dropout: float = 0.01,
        use_glu: bool = False,
        use_film: bool = False,
        weight_init: tuple[str, str] | None = None,
        zero_init: bool = False,
        weight_norm: bool = False,
    ):
        super().__init__()

        # input and output projection
        self.proj_in = nn.Sequential(
            nn.Linear(d_input + d_context, d_hidden, bias=use_bias), nn.Dropout(dropout)
        )
        self.proj_out = nn.Sequential(
            nn.Linear(d_hidden, d_output, bias=use_bias), nn.Dropout(dropout)
        )

        # main blocks
        blocks = [
            ResidualBlock(
                d_hidden=d_hidden,
                d_context=d_context,
                use_bias=use_bias,
                layer_norm=layer_norm,
                pre_norm=pre_norm,
                activation=activation,
                dropout=dropout,
                use_glu=use_glu,
                use_film=use_film,
            )
            for _ in range(depth)
        ]
        self.blocks = nn.ModuleList(blocks)

        # optionally initialize weights
        if weight_init is not None:
            initializer = get_initializer(*weight_init)
            self.apply(initializer)

        # optionally zero-init final layer; also zero-init FiLM projections so they start as identity
        if zero_init:
            zero_initializer(self.proj_out[0])
            for block in self.blocks:
                last_zero_initializer(block.layers)   # type: ignore
                if block.film_proj is not None:
                    nn.init.zeros_(block.film_proj.weight)
                    nn.init.zeros_(block.film_proj.bias)

        # optionally apply weight norm to linear layers
        if weight_norm:
            self.apply(weight_norm_initializer)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if context is not None:
            x = torch.cat([x, context], dim=-1)
        h = self.proj_in(x)
        for block in self.blocks:
            h = block(h, context)
        h = self.proj_out(h)
        return h


class FlowResidualNet(nn.Module):
    def __init__(
        self,
        d_input: int,
        d_hidden: int,
        d_output: int,
        depth: int,
        d_context: int = 0,
        use_bias: bool = True,
        use_glu: bool = False,
        use_film: bool = False,
        activation: str = 'ReLU',
        dropout: float = 0.0,
        zero_init: bool = True,
    ):
        super().__init__()
        self.net = ResidualNet(
            d_input=d_input,
            d_hidden=d_hidden,
            d_output=d_output,
            depth=depth,
            d_context=d_context,
            use_bias=use_bias,
            use_glu=use_glu if not use_film else False,
            use_film=use_film,
            activation=activation,
            dropout=dropout,
            zero_init=zero_init,
            # defaults:
            layer_norm=False,
            pre_norm=False,
            weight_init=('lecun', 'normal'),
            weight_norm=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is not None and context is not None:
            context = torch.cat([mask, context], dim=-1)
        elif mask is not None:
            context = mask
        return self.net(x, context)


# -----------------------------------------------------------------------------
if __name__ == '__main__':

    def run(cls):
        model = cls(**cfg)
        out = model(x, context)
        model = torch.compile(model)
        return out

    # dims
    b = 64
    d_input = 16
    d_hidden = 32
    d_output = 8
    depth = 3
    d_context = 5

    context = torch.randn(b, d_context)
    x = torch.randn(b, d_input)

    # --- Flow Residual Net
    cfg = {
        'd_input': d_input,
        'd_hidden': d_hidden,
        'd_output': d_output,
        'depth': depth,
        'd_context': d_context,
    }
    model = FlowResidualNet(**cfg)
    out = model(x, context)
