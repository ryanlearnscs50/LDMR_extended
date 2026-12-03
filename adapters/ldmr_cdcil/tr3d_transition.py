"""Name-based TR3D transitions for the shared revealed-vocabulary protocol.

TR3D uses sigmoid classes without a no-object output. Fresh columns retain its
normal(.01)/prior(.01) initialization, with isolated seed 0. This is the
TR3D-specific adaptation of reference head surgery, not a UniDet3D linear head.
"""
from collections import OrderedDict
from copy import deepcopy
import math
from pathlib import Path
import torch
from .contract import PROTOCOL_ID,stage_spec

HEAD_W='head.cls_conv.kernel'
HEAD_B='head.cls_conv.bias'


def expand_state_dict(state,old_classes,new_classes):
    old,new=list(old_classes),list(new_classes)
    if (not old or len(set(old))!=len(old) or len(set(new))!=len(new)
            or not set(old)<=set(new)):
        raise ValueError('TR3D transition needs unique growing class names')
    weight,bias=state[HEAD_W],state[HEAD_B]
    if (weight.ndim!=2 or weight.shape[1]!=len(old) or bias.shape!=(1,len(old))
            or weight.device.type!='cpu' or bias.device.type!='cpu'
            or not weight.is_floating_point() or bias.dtype!=weight.dtype):
        raise ValueError('TR3D checkpoint must have CPU Minkowski classifier columns without background')
    # Draw only CPU randomness; preserve the caller and do not initialize CUDA.
    generator=torch.Generator(device='cpu').manual_seed(0)
    fresh=torch.empty(weight.shape[0],len(new),dtype=weight.dtype)
    fresh.normal_(std=.01,generator=generator)
    fresh_bias=bias.new_full((1,len(new)),-math.log((1-.01)/.01))
    old_index={name:i for i,name in enumerate(old)}
    for i,name in enumerate(new):
        if name in old_index:
            fresh[:,i]=weight[:,old_index[name]]
            fresh_bias[:,i]=bias[:,old_index[name]]
    result=OrderedDict(state.items())
    if hasattr(state,'_metadata'):result._metadata=deepcopy(state._metadata)
    result[HEAD_W],result[HEAD_B]=fresh,fresh_bias
    return result


def expand_checkpoint(source,source_stage,target_stage,output):
    if target_stage!=source_stage+1 or not 1<=source_stage<6:
        raise ValueError('TR3D transitions must advance one reference stage')
    source,output=Path(source),Path(output)
    checkpoint=torch.load(source,map_location='cpu')
    result=expand_state_dict(checkpoint['state_dict'],stage_spec(source_stage)['classes'],
                             stage_spec(target_stage)['classes'])
    from .preflight import sha256
    payload=dict(state_dict=result,meta=dict(cdcil_protocol_id=PROTOCOL_ID,
        cdcil_detector='tr3d',initialization_only=True,
        head_surgery=dict(source=str(source.resolve()),source_sha256=sha256(source),
            source_stage=source_stage,target_stage=target_stage,seed=0,
            initialization='tr3d_normal_std0.01_prior0.01',copy='exact_class_name')))
    # Fresh optimizer and no inherited completed-stage metadata, including 4→5.
    with output.open('xb') as stream:torch.save(payload,stream)
    return payload['meta']
