"""Prepare and preflight a fresh standalone native joint experiment."""
import argparse,json,pickle
from pathlib import Path
from .preflight import sha256
from .joint_contract import contract,identity
from .joint_configuration import tr3d_config,unidet_config
from ldmr_unidet3d.sequence import verify_hashes


def prepare(detector,base,exports_path,upstream,roots,backbone,output,seed=0,workers=2):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);exports_path=Path(exports_path).resolve()
    exports=json.loads(exports_path.read_text());inputs={str(exports_path):sha256(exports_path)}
    if detector=='tr3d':
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        from mmdet3d.models import build_model
        from . import tr3d_joint_dataset,tr3d_joint_head,tr3d_transforms
        from ldmr_tr3d.config_io import write_resolved_config
        base=Path(base).resolve();inputs[str(base)]=sha256(base)
        cfg=Config(tr3d_config(Config.fromfile(str(base)).to_dict(),exports,upstream,out/'training',seed,workers))
        ds=build_dataset(cfg.data.train);model=build_model(cfg.model)
        assert model.head.n_classes==99
        populations=[]
        for child in ds.datasets:
            populations.append(len(child.data_infos))
            for i,row in enumerate(child.data_infos):
                labels=child.get_ann_info(i)['gt_labels_3d']
                assert all(child.CLASSES[int(label)]==child.protocol.global_classes[int(stable)] for label,stable in zip(labels,row['annos']['class']))
            child[0]
        path=out/'config.py';write_resolved_config(cfg,path)
    else:
        from .configuration import activate
        activate(upstream)
        from mmengine import Config
        from mmengine.registry import init_default_scope
        from mmdet3d.registry import DATASETS,MODELS
        import unidet3d,incremental
        from .sequence import REFERENCE_BACKBONE_SHA256
        init_default_scope('mmdet3d')
        backbone=Path(backbone).resolve()
        if sha256(backbone)!=REFERENCE_BACKBONE_SHA256:raise ValueError('joint backbone differs from prescribed initialization')
        inputs[str(backbone)]=sha256(backbone)
        cfg=unidet_config(roots,upstream,backbone,out/'training',seed,workers)
        ds=DATASETS.build(cfg.train_dataloader.dataset);model=MODELS.build(cfg.model)
        assert model.state_dict()['decoder.outs_cls.2.weight'].shape[0]==100
        populations=[]
        for child in ds.datasets:
            n=len(child.data_address) if child.serialize_data else len(child.data_list)
            populations.append(n);child[0]
        path=out/'config.py';cfg.dump(str(path))
    c=contract(detector)
    if len(ds)!=c['samples_per_epoch'] or sum(populations)!=6687:raise ValueError('joint populations differ')
    for domain,files in exports.items():
        for split in ('train','val'):
            p=Path(files[split]).resolve();inputs[str(p)]=sha256(p);inputs.update(pickle.loads(p.read_bytes())['annotations_sha256'])
    repo=Path(__file__).resolve().parents[2]
    for folder in ('adapters','mmdet3d','configs','tools'):
        inputs.update({str(p.resolve()):sha256(p) for p in (repo/folder).rglob('*.py')})
    for folder in ('unidet3d','configs','tools'):
        inputs.update({str(p.resolve()):sha256(p) for p in (Path(upstream)/folder).rglob('*.py')})
    inputs[str(path)]=sha256(path);verify_hashes(inputs,'native joint preparation')
    (out/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    receipt=dict(status='prepared',detector=detector,joint_protocol_id=identity(detector),config=str(path),inputs=inputs,
        inputs_path=str(out/'inputs.json'),upstream=str(upstream),roots=roots,base=str(base),exports=str(exports_path),
        contract=c,preflight=dict(native_scenes=sum(populations),epoch_samples=len(ds),steps_per_epoch=225,head_classes=99))
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--detector',choices=['tr3d','unidet3d'],required=True)
    for key in ('base','exports','upstream','roots','backbone','output'):p.add_argument('--'+key)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();prepare(a.detector,a.base,a.exports,a.upstream,json.loads(Path(a.roots).read_text()) if a.roots else None,a.backbone,a.output,a.seed,a.workers)


if __name__=='__main__':main()
