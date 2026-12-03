"""Dataset-incremental extensions for UniDet3D.

Importing this package (configs use custom_imports=['unidet3d',
'incremental']) registers the incremental transform, metrics and model into
the mmdet3d registries. Shipped unidet3d/ files are never modified.

A new method registers itself here: add its import below so configs that
name its model type can build it.
"""
from .transforms import RemapToRevealedClasses
from .metric import IndoorMetricIncremental, IndoorMetricPooled
from .model import UniDet3DIncremental
from .manifest import Manifest, get_manifest

__all__ = [
    'RemapToRevealedClasses', 'IndoorMetricIncremental', 'IndoorMetricPooled',
    'UniDet3DIncremental', 'Manifest', 'get_manifest'
]

