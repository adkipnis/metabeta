import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return 'gpu'
    return 'cpu'


def set_device(device: str = ''):
    if not device:
        return torch.device(get_device())
    elif device == 'mps':
        raise ValueError('MPS is not supported; use cpu or cuda')
    elif device == 'cuda':
        assert torch.cuda.is_available(), 'cuda is not available'
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def synchronize_device(device: torch.device) -> None:
    """Block until queued device work finishes (no-op on CPU) so timings are accurate."""
    if device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == 'mps' and hasattr(torch, 'mps'):
        torch.mps.synchronize()
