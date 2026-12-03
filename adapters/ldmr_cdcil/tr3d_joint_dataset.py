"""Native partitioned joint data with full-union training labels from epoch1."""
from mmdet3d.datasets.builder import DATASETS
from mmdet3d.datasets import build_dataset
from torch.utils.data import ConcatDataset
from .tr3d_dataset import CDCILTR3DDataset
from .contract import ORDER,stage_spec,SAMPLES_PER_EPOCH


@DATASETS.register_module()
class CDCILTR3DJointSource(CDCILTR3DDataset):
    def __init__(self,**kwargs):
        if kwargs.get('test_mode') or kwargs.get('pseudo_options'):raise ValueError('joint source is native training only')
        super().__init__(**kwargs)
        self.CLASSES=stage_spec(6)['classes']

    def prepare_train_data(self,index):
        result=super().prepare_train_data(index)
        if result is not None:
            canonical=self.protocol.classes[self.spec['dataset']]
            result['img_metas'].data['cdcil_joint_class_indices']=[self.CLASSES.index(name) for name in canonical]
        return result


@DATASETS.register_module()
class CDCILTR3DJointDataset(ConcatDataset):
    def __init__(self,datasets):
        children=[build_dataset(cfg) for cfg in datasets]
        if (len(children)!=6 or [d.stage for d in children]!=list(range(1,7))
                or any(not isinstance(d,CDCILTR3DJointSource) for d in children)
                or [len(d) for d in children]!=list(SAMPLES_PER_EPOCH)):
            raise ValueError('joint requires all six native partition populations')
        super().__init__(children);self.CLASSES=stage_spec(6)['classes']
