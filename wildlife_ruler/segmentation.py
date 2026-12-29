import torch
from transformers import Sam3Model, Sam3Processor


def initialize_sam3(
    model_name: str = "facebook/sam3",
    device: str | None = None
) -> tuple[Sam3Model, Sam3Processor]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = Sam3Model.from_pretrained(model_name, dtype=dtype).to(device).eval()
    processor = Sam3Processor.from_pretrained(model_name)
    return model, processor
