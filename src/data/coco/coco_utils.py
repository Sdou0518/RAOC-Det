import torch.utils.data


def get_coco_api_from_dataset(dataset):
    """Return the COCO API from a paired dataset or a subset wrapper."""
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    return dataset.coco
