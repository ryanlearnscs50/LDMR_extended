"""Legacy-callable versions of the shared native point/color transforms."""
import numpy as np
from mmdet3d.datasets.builder import PIPELINES


@PIPELINES.register_module()
class CDCILTR3DPointSample:
    def __init__(self,num_points):self.num_points=num_points
    def __call__(self,results):
        points=results['points']
        # The actual reference PointSample_ uses capped sampling with replacement.
        chosen=np.random.choice(range(len(points)),min(self.num_points,len(points)))
        results['points']=points[chosen]
        return results


@PIPELINES.register_module()
class CDCILTR3DColor:
    def __init__(self,mean,std,inverse=False):self.mean,self.std,self.inverse=mean,std,inverse
    def __call__(self,results):
        points=results['points'];value=points.color
        if self.inverse:
            value=value*value.new_tensor(self.std)
            if self.mean is not None:value=value+value.new_tensor(self.mean)
        else:
            if self.mean is not None:value=value-value.new_tensor(self.mean)
            value=value/value.new_tensor(self.std)
        points.color=value
        return results
