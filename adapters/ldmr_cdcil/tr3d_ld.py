"""Native TR3D LD plans and isolated live-student observations.

Plans bind full native candidate pools and exact saved replay paths. No random
training partition, pseudo targets, or validation examples enter measurement.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
import numpy as np
import torch
from .contract import ORDER, PROTOCOL_ID, stage_spec
from .contexts import prediction_context, replay_context
from .ld_context import validate_context as shared_validate
from .learning_dynamics import scoring_protocol, measure_scene
from .labels import remap
from .preflight import sha256
from .tr3d_pseudo import READOUT
from ldmr_unidet3d.sequence import verify_hashes


def validate_context(context, stage, *, allow_diagnostic=False):
    shared_validate(context,stage,allow_diagnostic=allow_diagnostic,detector='tr3d')
    if context.get('readout') != READOUT:
        raise ValueError('TR3D LD readout differs')
    if set(context.get('datasets',{})) != set(ORDER[:stage]):
        raise ValueError('TR3D LD native inference routes incomplete')
    for domain, cfg in context['datasets'].items():
        saved=ORDER.index(domain)+1
        if (cfg.get('type')!='CDCILTR3DDataset' or cfg.get('stage')!=saved
                or cfg.get('test_mode',False) or cfg.get('pseudo_options')):
            raise ValueError('LD must use native train geometry without pseudo targets')
        def inspect(items):
            for step in items:
                if step['type'].startswith('LoadAnnotations') or 'Pseudo' in step['type']:
                    raise ValueError('LD inference pipeline contains targets')
                if step['type']=='Collect3D' and step['keys']!=['points']:
                    raise ValueError('LD inference must collect only points')
                inspect(step.get('transforms',[]))
        inspect(cfg['pipeline'])
    return context


def prepare(base,exports,upstream,stage,replay_seats,output,*,seed=0,scene_limit=None,exports_path=None):
    from mmdet3d.datasets import build_dataset
    from .tr3d_configuration import stage_config
    from . import tr3d_dataset,tr3d_transforms
    from ldmr_unidet3d.dataset_collection import dataset_seat_pool
    from ldmr_unidet3d.reviewing import review_boundaries
    out=Path(output).resolve()
    if out.exists():raise ValueError('LD plan already exists')
    protocol=scoring_protocol();records=[];datasets={};rows={};inputs={}
    if exports_path is not None:
        path=Path(exports_path).resolve()
        if json.loads(path.read_text())!=exports:raise ValueError('export manifest differs')
        inputs[str(path)]=sha256(path)
    for saved,domain in enumerate(ORDER[:stage],1):
        cfg=stage_config(base,exports,upstream,saved,out/'unused',previous='unused' if saved>1 else None,workers=0)
        data=dict(cfg['data']['train'],pipeline=cfg['test_pipeline'])
        ds=build_dataset(data);val=build_dataset(cfg['data']['val'])
        forbidden={str(Path(r['lidar_points']['lidar_path']).resolve()) for r in val.data_infos}
        for row in ds.data_infos:
            path=str(Path(row['lidar_points']['lidar_path']).resolve())
            if path in rows or path in forbidden:raise ValueError('LD train overlap or duplicate')
            rows[path]=row
        records.extend(ds.data_infos);datasets[domain]=data
        import pickle
        for split in ('train','val'):
            path=Path(exports[domain][split]).resolve();inputs[str(path)]=sha256(path)
            inputs.update(pickle.loads(path.read_bytes())['annotations_sha256'])
    requested=[]
    for seat in replay_seats:
        ctx=seat['context'];saved=ctx['saved_stage'];domain=ctx['dataset']
        if ctx!=replay_context(domain,saved,'revealed') or not 1<=saved<stage:
            raise ValueError('LD replay context differs')
        requested.append(dict(scene_id=protocol.scene_key(domain,Path(seat['lidar_path']).name),save_stage=saved))
    seats=dataset_seat_pool(records,protocol,stage,requested,scene_limit)
    if {str(Path(s['lidar_path']).resolve()) for s in seats if s['save_stage']<stage}!={str(Path(s['lidar_path']).resolve()) for s in replay_seats}:
        raise ValueError('LD replay paths differ from saved seats')
    geometry=[]
    for seat in seats:
        path=str(Path(seat['lidar_path']).resolve());seat['lidar_path']=path;row=rows[path]
        seat['target_context']=replay_context(seat['dataset'],seat['save_stage'],'native')
        seat['box_dim']=row['annos']['gt_boxes_upright_depth'].shape[1]
        geometry.append(dict(lidar_path=path,lidar_points=dict(lidar_path=path),
            axis_align_matrix=row['annos']['axis_align_matrix'].tolist()))
        inputs[path]=sha256(path)
    model=stage_config(base,exports,upstream,stage,out/'unused',previous='unused' if stage>1 else None,workers=0)['model']
    model['test_cfg']=dict(READOUT)
    repo=Path(__file__).resolve().parents[2]
    sources=list((repo/'adapters').rglob('*.py'))+list((repo/'mmdet3d').rglob('*.py'))
    sources.append(Path(upstream)/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py')
    context=dict(version=2,detector='tr3d',cdcil_protocol_id=PROTOCOL_ID,protocol_id=protocol.identity,
        stage=stage,dataset_classes=protocol.classes,prediction_context=prediction_context(stage,list(ORDER[:stage])),
        expected_steps=review_boundaries(stage_spec(stage)['epochs']),seed=seed,inputs=inputs,
        sources={str(p.resolve()):sha256(p) for p in sources},seats=seats,geometry=geometry,datasets=datasets,
        model=model,readout=dict(READOUT),iou_thr=.25,q_metric='f1',eps=1e-9,diagnostic_scene_limit=scene_limit)
    context=json.loads(json.dumps(context,allow_nan=False))
    validate_context(context,stage,allow_diagnostic=scene_limit is not None)
    verify_hashes(inputs,'TR3D LD plan')
    out.mkdir(parents=True);path=out/'context.json';path.write_text(json.dumps(context,indent=2)+'\n')
    return dict(path=str(path),sha256=sha256(path),seats=len(seats),analysis_only=scene_limit is not None)


@contextmanager
def isolated_measurement(model):
    modes=[(m,m.training) for m in model.modules()]
    cpu,numpy_state,python_state=torch.get_rng_state(),np.random.get_state(),random.getstate()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        model.eval()
        with torch.inference_mode():yield
    finally:
        for m,mode in modes:m.training=mode
        torch.set_rng_state(cpu);np.random.set_state(numpy_state);random.setstate(python_state)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)


class TR3DLDObserver:
    def __init__(self,context,*,allow_diagnostic=False):
        from mmdet3d.datasets import build_dataset
        from . import tr3d_dataset,tr3d_transforms
        validate_context(context,context['stage'],allow_diagnostic=allow_diagnostic)
        self.context=context;self.protocol=scoring_protocol();self.datasets={};self.lookup={}
        for key in ('sources','inputs'):verify_hashes(context[key],'TR3D LD '+key)
        for domain,cfg in context['datasets'].items():
            cfg=deepcopy(cfg)
            for step in cfg["pipeline"]:
                if step["type"]=="MultiScaleFlipAug3D":step["img_scale"]=tuple(step["img_scale"])
            ds=build_dataset(cfg);self.datasets[domain]=ds
            for i,row in enumerate(ds.data_infos):
                self.lookup[str(Path(row['lidar_points']['lidar_path']).resolve())]=(domain,i)
        for seat,geometry in zip(context['seats'],context['geometry']):
            domain,i=self.lookup[seat['lidar_path']];row=self.datasets[domain].data_infos[i]
            if (domain!=seat['dataset'] or row['sample_idx']!=seat['scene_id']
                    or not np.array_equal(row['annos']['gt_boxes_upright_depth'],np.asarray(seat['boxes']).reshape(-1,seat['box_dim']))
                    or not np.array_equal(row['annos']['class'],seat['labels'])
                    or not np.array_equal(row['annos']['axis_align_matrix'],geometry['axis_align_matrix'])):
                raise ValueError('LD seat differs from native training record')

    def close(self):pass

    def measure(self,live_model):
        from mmcv import Config
        from mmcv.parallel import MMDataParallel,collate
        from mmdet3d.models import build_model
        from mmdet3d.core.bbox import DepthInstance3DBoxes,Box3DMode
        ctx=self.context;stage=ctx['stage'];measured=[]
        distributed=torch.distributed.is_initialized()
        rank=torch.distributed.get_rank() if distributed else 0
        world=torch.distributed.get_world_size() if distributed else 1
        for key in ('sources','inputs'):verify_hashes(ctx[key],'TR3D LD '+key)
        with isolated_measurement(live_model):
            probe=build_model(Config(dict(model=ctx['model'])).model)
            probe.load_state_dict(live_model.state_dict(),strict=True)
            if any(not torch.equal(v.cpu(),probe.state_dict()[k].cpu()) for k,v in live_model.state_dict().items()):
                raise ValueError('LD probe tensors differ from student')
            device=next(live_model.parameters()).device
            probe=probe.to(device).eval().requires_grad_(False)
            # DDP leaves running BN statistics rank-local (broadcast_buffers=False).
            # Measure one canonical rank-0 checkpoint on every probe, while
            # preserving each live student's own buffers and training state.
            if distributed:
                for value in probe.state_dict().values():
                    # Gloo's worker thread writes outside Python's inference
                    # context; broadcast normal tensors, then copy into probe.
                    with torch.inference_mode(False):canonical=value.detach().clone()
                    torch.distributed.broadcast(canonical,src=0)
                    value.copy_(canonical)
            probe=MMDataParallel(probe,device_ids=[device.index])
            for index in range(rank,len(ctx['seats']),world):
                seat=ctx['seats'][index];domain,native=self.lookup[seat['lidar_path']]
                seed=ctx['seed']+index;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                sample=self.datasets[domain].prepare_test_data(native)
                if set(sample)!={'points','img_metas'} or sample['img_metas'][0].data['pts_filename']!=seat['lidar_path']:
                    raise ValueError('LD probe input targets or scene identity differ')
                result=probe(return_loss=False,rescale=True,**collate([sample],samples_per_gpu=1))[0]
                boxes=result['boxes_3d']
                pred=dict(boxes=torch.cat((boxes.gravity_center,boxes.tensor[:,3:]),1).cpu().numpy(),
                    labels=result['labels_3d'].cpu().numpy(),scores=result['scores_3d'].cpu().numpy())
                target=seat['target_context']
                labels=remap(np.asarray(seat['labels'],dtype=np.int64),self.protocol.global_classes,target['source_classes'])
                measured.append(measure_scene(pred,ctx['prediction_context'],np.asarray(seat['boxes'],dtype=np.float32).reshape(-1,seat['box_dim']),
                    labels,target,stage=stage,scene_id=seat['scene_id'],box_type_3d=DepthInstance3DBoxes,box_mode_3d=Box3DMode.DEPTH))
            del probe
        if distributed:
            shards=[None]*world;torch.distributed.all_gather_object(shards,measured)
            measured=[s for shard in shards for s in shard]
        expected={(s['scene_id'],s['save_stage']) for s in ctx['seats']}
        if len(measured)!=len(expected) or {(s['scene_id'],s['save_stage']) for s in measured}!=expected:
            raise ValueError('LD distributed seat coverage differs')
        return sorted(measured,key=lambda s:(s['save_stage'],s['scene_id']))
