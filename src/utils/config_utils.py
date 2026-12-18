from pathlib import Path
import importlib.util
import warnings
import inspect

class WarnDict(dict):
    """ A dictionary that warns when a key is missing."""
    def get(self, key, default=None):
        if key not in self:
            # Inspect the call stack
            frame = inspect.stack()[1]  # caller frame
            filename = frame.filename
            lineno = frame.lineno
            funcname = frame.function

            # Emit warning with location info
            warnings.warn(
                f"Key '{key}' not found in dictionary; returning default={default!r}. "
                f"(Called from {filename}:{lineno} in {funcname}())",
                stacklevel=2
            )
        return super().get(key, default)
    

def load_module(path, module_name="config_mod"):
    path = str(path) if isinstance(path, Path) else path
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)  # executes the file
    return mod

REPO_ROOT = Path(__file__).resolve().parents[2]
STANDARD_CONFIG_PATH = REPO_ROOT / "configs" / "standard_config.py"

def load_config(config_path):
    standard_config = load_module(STANDARD_CONFIG_PATH, 'standard')
    standard_path_config = standard_config.path_config

    config = load_module(config_path, 'config')
    assert hasattr(config, 'model_config'), f"Config file {config_path} must define 'model_config'"
    assert hasattr(config, 'train_config'), f"Config file {config_path} must define 'train_config'"

    config.model_config = WarnDict(config.model_config)
    config.train_config = WarnDict(config.train_config)

    if not hasattr(config, 'path_config'):
        config.path_config = WarnDict()
    for key, value in standard_path_config.items():
        if key not in config.path_config:
            config.path_config[key] = value
            
    return config