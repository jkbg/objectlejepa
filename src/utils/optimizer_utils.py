import torch

def initialize_optimizer(train_config, param_group_dict, probe_dict=None):
    if train_config["optimizer"] == "Adam":
        optimizer_class = torch.optim.Adam
    elif train_config["optimizer"] == "AdamW":
        optimizer_class = torch.optim.AdamW
    else:
        raise NotImplementedError(f"Optimizer {train_config['optimizer']} not implemented.")
    
    param_groups = []
    for group_name, params in param_group_dict.items():
        param_groups.append({
            "params": params,
            "lr": train_config["learning_rate"],
            "name": group_name,
            "weight_decay": train_config.get("weight_decay", 0.0)
        })
    if probe_dict is not None:
        assert isinstance(probe_dict, dict), "Probes should be provided as a dictionary with probe names as keys and probe modules as values."
        for probe_name in probe_dict:
            probe_params = probe_dict[probe_name].parameters()
            param_groups.append({
                "params": probe_params,
                "lr": 1e-3,
                "weight_decay": 1e-7
            })
    
    return optimizer_class(param_groups, )

