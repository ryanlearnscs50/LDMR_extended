"""Context and bank boundaries for the aligned six-stage LDMR driver."""
import json
import os
from pathlib import Path
import subprocess
from .contract import ORDER, REFERENCE
from .preflight import sha256
from .bank import replay_seats
from ldmr_unidet3d.sequence import verify_hashes


def prepare_dependencies(exports, legacy_python):
    exports = Path(exports).resolve()
    # Preserve the virtualenv entry point: resolving its symlink loses site-packages.
    python = Path(legacy_python).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('legacy bank Python must be executable')
    manifest = json.loads(exports.read_text())
    inputs = {str(exports): sha256(exports), str(python): sha256(python)}
    for domain in ORDER:
        path = Path(manifest[domain]['train']).resolve()
        inputs[str(path)] = sha256(path)
    repo = REFERENCE.parent.parent.parent
    # Include original selector and all of its maintained Python dependencies.
    source = {str(p.resolve()): sha256(p) for folder in ('mmdet3d', 'tools', 'configs')
              for p in (repo/folder).rglob('*.py')}
    return dict(exports=str(exports), legacy_python=str(python),
                ldmr_inputs=inputs, ldmr_sources=source, banks=[], ld_contexts=[])


def verify_dependencies(receipt):
    verify_hashes(receipt['ldmr_inputs'], 'LDMR inputs')
    verify_hashes(receipt['ldmr_sources'], 'LDMR original selector source')
    for context in receipt['ld_contexts']:
        verify_hashes({context['path']: context['sha256']}, 'LDMR context')
    for bank in receipt['banks']:
        replay_seats(bank['path'], bank['stage'], bank['sha256'])
        verify_bank_boundary(bank, receipt['stages'])


def verify_bank_boundary(bank, stages):
    """Keep the published bank tied to its teacher at every later consumer."""
    boundary=bank.get('final_observation')
    matches=[entry for entry in stages if entry['stage']==bank['stage']]
    if not boundary or len(matches)!=1:
        raise ValueError('bank lacks a unique completed student boundary')
    checkpoint=matches[0]
    aligned=json.loads((Path(bank['path'])/'aligned.json').read_text())
    if (boundary.get('checkpoint_sha256')!=checkpoint['sha256']
            or boundary.get('collection_sha256')!=aligned['collection_sha256']
            or aligned['evidence'].get(boundary['path'])!=boundary['sha256']):
        raise ValueError('bank final observation differs from its completed student boundary')
    verify_hashes({checkpoint['checkpoint']:checkpoint['sha256'],
                   boundary['path']:boundary['sha256']}, 'bank student boundary')


def configure_stage(output, stage, receipt, cfg, options):
    from .ld_context import prepare
    from .ldmr_configuration import configure
    if len(receipt['banks']) != stage-1:
        raise ValueError('LDMR stage requires exactly the completed preceding bank chain')
    bank = receipt['banks'][-1] if stage > 1 else None
    seats = replay_seats(bank['path'], stage-1, bank['sha256']) if bank else []
    context = prepare(stage, receipt['roots'], receipt['exports'], seats,
                      output/f'ld_context_stage{stage}', seed=receipt['seed'])
    result = configure(cfg, receipt['roots'], context, artifact_options=options, bank=bank)
    receipt['ld_contexts'].append(context)
    return result


def publish_bank(output, stage, receipt, env, save):
    from .sequence import verify_inputs
    verify_inputs(receipt)
    checkpoint = receipt['stages'][-1]
    if sha256(checkpoint['checkpoint']) != checkpoint['sha256']:
        raise ValueError('completed LDMR checkpoint changed before bank publication')
    collection = output/f'stage{stage}'/'aligned_ld'
    boundary = verify_final_observation(collection, stage, checkpoint)
    bank = output/f'bank_stage{stage}'
    command = [receipt['legacy_python'], str(REFERENCE.parent.parent/'tools/update_cdcil_bank.py'),
               '--stage', str(stage), '--exports', receipt['exports'],
               '--collection', str(collection), '--collection-sha256', sha256(collection/'complete.json'),
               '--output', str(bank), '--budget', '120', '--seed', str(receipt['seed'])]
    if stage > 1:
        previous = receipt['banks'][-1]
        command += ['--previous', previous['path'], '--previous-sha256', previous['sha256']]
    repo = REFERENCE.parent.parent.parent
    bank_env = dict(env, CUDA_VISIBLE_DEVICES='', PYTHONPATH=os.pathsep.join(
        [str(repo), str(repo/'adapters'), str(repo/'configs/_base_/class_mappings')]))
    with (output/f'bank_stage{stage}.log').open('w') as log:
        subprocess.run(command, env=bank_env, cwd=str(repo), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    digest = sha256(bank/'aligned.json')
    replay_seats(bank, stage, digest)
    receipt['banks'].append(dict(path=str(bank), stage=stage, sha256=digest,
                                final_observation=boundary))
    verify_inputs(receipt)
    save()


def verify_final_observation(collection, stage, checkpoint, detector="unidet3d"):
    """Require bank scores and the next teacher to use identical final weights."""
    import torch
    from .contract import PROTOCOL_ID, stage_spec
    from .methods import validate_completed
    collection = Path(collection)
    completion_path = collection/'complete.json'
    completion_digest = sha256(completion_path)
    complete = json.loads(completion_path.read_text())
    final_path = collection/f"epoch_{stage_spec(stage)['epochs']}.pth"
    final_digest = complete.get('checkpoints', {}).get(str(final_path.resolve()))
    if not final_digest or complete.get('cdcil_protocol_id') != PROTOCOL_ID:
        raise ValueError('bank collection lacks the final aligned observation')
    hashes = {str(completion_path): completion_digest,
              str(final_path): final_digest,
              checkpoint['checkpoint']: checkpoint['sha256']}
    verify_hashes(hashes, 'LDMR final observation boundary')
    trained = torch.load(checkpoint['checkpoint'], map_location='cpu')
    measured = torch.load(final_path, map_location='cpu')
    if detector=='tr3d':
        from .tr3d_pseudo import validate_teacher
        validate_teacher(trained,stage,'ldmr')
    elif detector=='unidet3d':validate_completed(trained['meta'],stage,'ldmr')
    else:raise ValueError('unknown detector')
    meta = measured['meta']
    if (meta.get('cdcil_detector','unidet3d') != detector or meta.get('cdcil_protocol_id') != PROTOCOL_ID or meta.get('cdcil_stage') != stage
            or meta.get('cdcil_method') != 'ldmr_observation' or meta.get('analysis_only')
            or meta.get('epoch') != trained['meta']['epoch']
            or meta.get('iter') != trained['meta']['iter']):
        raise ValueError('final LD observation has different training progress')
    left, right = trained['state_dict'], measured['state_dict']
    if set(left) != set(right) or any(not torch.equal(left[k], right[k]) for k in left):
        raise ValueError('final LD observation differs from completed student weights')
    verify_hashes(hashes, 'LDMR final observation boundary')
    return dict(path=str(final_path), sha256=final_digest,
                collection_sha256=completion_digest, checkpoint_sha256=checkpoint['sha256'])
