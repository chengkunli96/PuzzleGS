"""Optional per-process CUDA allocator cap for shared GPUs."""


def limit_allocator(gib):
    if gib is None:
        return
    import torch

    fraction = gib * 2**30 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Allocator budget must be positive and fit on the visible GPU")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
