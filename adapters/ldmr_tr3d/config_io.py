"""Write resolved legacy configs without optional formatter dependencies."""
from pathlib import Path
import pprint


def write_resolved_config(cfg, path):
    """Keep native Config.fromfile round trips across installed YAPF versions.

    MMCV1.6 calls removed YAPF's verify argument. Formatting should not prevent
    training, and no shared package change is needed to serialize config data.
    """
    values = cfg.to_dict()
    def check(value):
        if isinstance(value, dict):
            for key,item in value.items():
                check(key);check(item)
        elif isinstance(value, (list,tuple)):
            for item in value:check(item)
        elif value is not None and type(value) not in (str,bool,int,float):
            raise ValueError(f'unsupported resolved config value: {type(value).__name__}')
    check(values)
    if any(not key.isidentifier() for key in values):
        raise ValueError('resolved config keys must be Python identifiers')
    text='\n\n'.join(key+' = '+pprint.pformat(value,width=100,sort_dicts=False)
                      for key,value in values.items())+'\n'
    with Path(path).open('x') as stream:
        stream.write(text)
