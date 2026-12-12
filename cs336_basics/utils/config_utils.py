import yaml
from typing import Any

# def update_config(config: dict, kwargs: dict[str, Any]) -> dict:
#     for key, value in kwargs.items():
#         keys = key.split(".")
#         current = config

#         for k in keys[:-1]:
#             if k not in current or not isinstance(current[k], dict):
#                 raise KeyError(f"Invalid config key: {key}")
#             current = current[k]

#         if keys[-1] not in current:
#             raise KeyError(f"Invalid config key: {key}")

#         current[keys[-1]] = value

#     return config

def update_config(config: dict, kwargs: dict[str, Any]) -> dict:
    for key, value in kwargs.items():
        keys = key.split(".")
        current = config
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        current[keys[-1]] = value
    return config

def load_config(config_path: str, updates: dict = dict()) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    #update_config(config, updates)
    return config