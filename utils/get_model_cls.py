from models import CaTRNet, CaTR_Net, ATCNet


model_dict = {
    "catrnet": CaTRNet,
    "catr_net": CaTRNet,
    "CaTRNet": CaTRNet,
    "CaTR_Net": CaTR_Net,
    # Backward-compatible aliases for old commands/configs.
    "ATCNet": ATCNet,
    "atcnet": ATCNet,
}


def get_model_cls(model_name):
    key = str(model_name).replace("-", "_")
    if key in model_dict:
        return model_dict[key]
    key_lower = key.lower()
    if key_lower in model_dict:
        return model_dict[key_lower]
    raise KeyError(
        f"Unknown model name: {model_name}. Available models: {list(model_dict.keys())}"
    )
