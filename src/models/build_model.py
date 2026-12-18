from src.models.full_models.vit_mask import MaskViT

def build_model(model_config):
    model_architecture = model_config.get('model_architecture')
    if model_architecture == "maskvit":
        model = MaskViT(model_config)
    else:
        raise NotImplementedError(f"Model architecture '{model_architecture}' is not implemented.")
    return model
