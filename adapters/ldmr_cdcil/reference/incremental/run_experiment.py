"""Sequential driver for one incremental run on a fixed GPU pair.

Per stage k: [head surgery from stage k-1] -> train (torchrun DDP) ->
per-stage eval -> DONE marker. After the last stage: the pooled stage-6
evaluation, which is the reported number. Idempotent: completed stages
(marker file + result JSON) are skipped, so a crashed run is relaunched with
the same command.

Stage 1 (ScanNet only, 512 epochs from the OneFormer3D backbone weights at
work_dirs/tmp/oneformer3d_1xb4_scannet.pth) is trained by default, about
15 h on 2 GPUs. `--stage1-ckpt <path>` instead links an existing stage-1
network in as the run's stage 1, e.g. to start a second seed or a new
method from the same network.

CLI:
  python -m incremental.run_experiment --run ft_seed0 --seed 0 --gpus 0,1
  python -m incremental.run_experiment --run ft_seed1 --seed 1 --gpus 0,1 \
      --stage1-ckpt work_dirs/incremental/ft_seed0/stage1/epoch_512.pth
  python -m incremental.run_experiment --run ft_seed0 --seed 0 --gpus 0,1 \
      --stages 2-3 --no-stage-eval          # partial run, no monitoring eval
Configs are generated on first use under incremental/configs/{run}/
(regenerate with `python -m incremental.gen_configs`).
"""
import argparse
import os
import os.path as osp
import subprocess
import sys
import time

from .manifest import get_manifest

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
ENV_BIN = osp.dirname(sys.executable)
STAGE1_EPOCHS = 512
BACKBONE = osp.join(REPO, 'work_dirs', 'tmp', 'oneformer3d_1xb4_scannet.pth')
# method name -> registry name of its detector. A new method adds a row here
# (and its import in incremental/__init__.py); see incremental/methods/README.md
METHODS = {
    'finetune': 'UniDet3DIncremental',
    'm1': 'UniDet3DIncremental',  # the name of this method in our papers
}


def sh(cmd, env, log_path=None):
    print(f'[run_experiment] $ {" ".join(cmd)}', flush=True)
    if log_path:
        with open(log_path, 'a') as log:
            log.write(f'\n$ {" ".join(cmd)}\n')
            log.flush()
            ret = subprocess.run(cmd, env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
    else:
        ret = subprocess.run(cmd, env=env)
    if ret.returncode != 0:
        raise RuntimeError(f'command failed ({ret.returncode}): {cmd}'
                           + (f' — see {log_path}' if log_path else ''))


def parse_stage_range(s):
    """'2-5' -> (2, 5); '4' -> (4, 4). Inclusive bounds."""
    lo, hi = (int(x) for x in s.split('-')) if '-' in s else (int(s), int(s))
    return lo, hi


def base_env(gpus):
    env = dict(os.environ)
    extra = [q for q in (env.get('PYTHONPATH') or '').split(os.pathsep)
             if q and q != REPO]
    env['PYTHONPATH'] = os.pathsep.join(extra + [REPO])
    env['LD_LIBRARY_PATH'] = osp.join(osp.dirname(ENV_BIN), 'lib')
    env['OMP_NUM_THREADS'] = '8'
    env['CUDA_VISIBLE_DEVICES'] = gpus
    return env


def last_ckpt(work_dir):
    with open(osp.join(work_dir, 'last_checkpoint')) as f:
        path = f.read().strip()
    if not osp.isabs(path):
        path = osp.join(work_dir, osp.basename(path))
    return path


def seed_stage1(run_root, ckpt):
    """Make `ckpt` the run's finished stage 1: a stage1/ work dir holding a
    link to it, a `last_checkpoint` pointer and the DONE marker."""
    work_dir = osp.join(run_root, 'stage1')
    assert osp.exists(ckpt), (
        f'stage-1 checkpoint not found: {ckpt}')
    os.makedirs(work_dir, exist_ok=True)
    link = osp.join(work_dir, osp.basename(ckpt))
    if not osp.exists(link):
        os.symlink(osp.abspath(ckpt), link)
    with open(osp.join(work_dir, 'last_checkpoint'), 'w') as f:
        f.write(link)
    with open(osp.join(work_dir, 'DONE'), 'w') as f:
        f.write(f'seeded from {osp.abspath(ckpt)} {time.ctime()}\n')
    return work_dir


def build_torchrun_cmd(cfg_path, work_dir, gpus, nproc, port_offset=0):
    """The DDP launch command. Under Slurm every job sees its GPUs numbered
    from 0, so two 2-GPU jobs on one node would collide on the formula's
    port; slurm/job.sh sets INCREMENTAL_MASTER_PORT from the job id."""
    base = os.environ.get('INCREMENTAL_MASTER_PORT')
    port = (int(base) if base else 29600 + int(gpus.split(',')[0]) * 7) \
        + port_offset
    return [osp.join(ENV_BIN, 'torchrun'), f'--nproc_per_node={nproc}',
            f'--master_port={port}', osp.join(REPO, 'tools/train.py'),
            cfg_path, '--launcher', 'pytorch', '--work-dir', work_dir]


def snapshot_env(work_dir, env):
    try:
        freeze = subprocess.check_output(
            [osp.join(ENV_BIN, 'pip'), 'freeze'], env=env).decode()
        sha = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=REPO).decode().strip()
        diff = subprocess.check_output(
            ['git', 'status', '--short'], cwd=REPO).decode()
        with open(osp.join(work_dir, 'env_freeze.txt'), 'w') as f:
            f.write(freeze)
        with open(osp.join(work_dir, 'run_meta.txt'), 'w') as f:
            f.write(f'git_sha: {sha}\ngit_status:\n{diff}\n'
                    f'argv: {sys.argv}\ntime: {time.ctime()}\n')
    except Exception as e:  # snapshot must never kill a run
        print(f'[run_experiment] env snapshot failed: {e}')


def train_stage(cfg_path, work_dir, init_from, gpus, env, nproc,
                extra_cfg_options):
    os.makedirs(work_dir, exist_ok=True)
    snapshot_env(work_dir, env)
    cfg_options = []
    if init_from is not None:
        cfg_options += [f'load_from={init_from}']
    if nproc > 1:
        # the recipe's batch size is 8 in total: 4 per GPU on 2 GPUs
        cfg_options += [f'train_dataloader.batch_size={8 // nproc}']
    cfg_options += extra_cfg_options
    log = osp.join(work_dir, 'driver_stdout.log')
    if nproc > 1:
        cmd = build_torchrun_cmd(cfg_path, work_dir, gpus, nproc)
    else:
        cmd = [sys.executable, osp.join(REPO, 'tools/train.py'), cfg_path,
               '--work-dir', work_dir]
    if cfg_options:
        cmd += ['--cfg-options'] + cfg_options
    sh(cmd, env, log)


def ensure_configs(args, cfg_dir, m):
    missing = [s for s in range(1, len(m.stage_order) + 1)
               if not osp.exists(osp.join(
                   cfg_dir, f'stage{s}_{m.dataset_at(s)}.py'))]
    if missing:
        from .gen_configs import gen_stages
        gen_stages(args.method, args.run, args.seed, args.epochs,
                   args.val_interval, model_type=args.model_type)


def pooled_eval(args, run_root, eval_env, stage):
    """The reported number: unified vocabulary, uniform geometry, pooled."""
    out = osp.join(REPO, 'incremental', 'results', args.run + '_p3b',
                   f'stage_{stage}.json')
    if osp.exists(out):
        print(f'[run_experiment] pooled result exists: {out}')
        return
    ckpt = last_ckpt(osp.join(run_root, f'stage{stage}'))
    sh([sys.executable, '-m', 'incremental.eval_stage',
        '--run', args.run, '--stage', str(stage), '--ckpt', ckpt,
        '--task-id-mode', 'unified', '--geometry', 'uniform', '--pooled',
        '--passes', str(args.eval_passes), '--sched', args.sched], eval_env)


def run_incremental(args):
    m = get_manifest()
    env = base_env(args.gpus)
    eval_env = base_env(args.gpus.split(',')[0])
    run_root = osp.join(REPO, 'work_dirs', 'incremental', args.run)
    cfg_dir = osp.join(REPO, 'incremental', 'configs', args.run)
    ensure_configs(args, cfg_dir, m)
    lo, hi = parse_stage_range(args.stages)
    n_stages = len(m.stage_order)

    if lo > 1 and not osp.exists(osp.join(run_root, 'stage1', 'DONE')):
        if args.stage1_ckpt:
            seed_stage1(run_root, args.stage1_ckpt)
            print(f'[run_experiment] stage1 seeded from {args.stage1_ckpt}')
        else:
            lo = 1

    for stage in range(lo, hi + 1):
        name = m.dataset_at(stage)
        work_dir = osp.join(run_root, f'stage{stage}')
        marker = osp.join(work_dir, 'DONE')
        eval_json = osp.join(REPO, 'incremental', 'results', args.run,
                             f'stage_{stage}.json')
        want_eval = args.stage_eval and not (stage == 1 and
                                             args.stage1_ckpt)
        if osp.exists(marker) and (osp.exists(eval_json) or not want_eval):
            print(f'[run_experiment] stage {stage} ({name}) already DONE')
            continue

        t0 = time.time()
        if not osp.exists(marker):
            if stage == 1 and args.stage1_ckpt:
                seed_stage1(run_root, args.stage1_ckpt)
            else:
                init_from = None
                stage_opts = list(args.cfg_options)
                if stage == 1:
                    # the config's load_from is relative: launch from the repo root
                    assert osp.exists(BACKBONE), (
                        f'backbone weights not found: {BACKBONE} '
                        '(see README: Data and backbone weights)')
                    # first, so that --cfg-options can still override them
                    stage_opts = [f'train_cfg.max_epochs={STAGE1_EPOCHS}',
                                  f'param_scheduler.end={STAGE1_EPOCHS}'
                                  ] + stage_opts
                else:
                    prev = last_ckpt(osp.join(run_root, f'stage{stage - 1}'))
                    os.makedirs(work_dir, exist_ok=True)
                    init_from = osp.join(work_dir, 'init_from_prev.pth')
                    from .head_surgery import expand_checkpoint
                    info = expand_checkpoint(prev, stage - 1, stage,
                                             init_from)
                    print(f'[run_experiment] surgery {stage-1}->{stage}: '
                          f'{info}')
                cfg_path = osp.join(cfg_dir, f'stage{stage}_{name}.py')
                train_stage(cfg_path, work_dir, init_from, args.gpus, env,
                            args.nproc, stage_opts)
                with open(marker, 'w') as f:
                    f.write(f'{time.ctime()}\n')

        if want_eval and not osp.exists(eval_json):
            # per-stage monitoring: each seen dataset with its own class
            # list, plus unseen datasets on the classes revealed so far
            sh([sys.executable, '-m', 'incremental.eval_stage',
                '--run', args.run, '--stage', str(stage),
                '--ckpt', last_ckpt(work_dir),
                '--passes', str(args.eval_passes), '--sched', args.sched,
                '--all6'], eval_env)
        print(f'[run_experiment] stage {stage} ({name}) finished in '
              f'{(time.time() - t0) / 3600:.2f} h', flush=True)

    if hi == n_stages and args.pooled_eval:
        pooled_eval(args, run_root, eval_env, n_stages)
    print(f'[run_experiment] run {args.run} complete')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=sorted(METHODS), default='finetune')
    p.add_argument('--model-type',
                   help='override the detector registry name of --method')
    p.add_argument('--run', required=True)
    p.add_argument('--seed', type=int, default=0,
                   help='randomness.seed of the generated configs')
    p.add_argument('--gpus', required=True, help='e.g. 0,1')
    p.add_argument('--nproc', type=int, default=2)
    p.add_argument('--stages', default='1-6')
    p.add_argument('--epochs', default='eopt',
                   help="int or 'eopt' (per-stage schedule)")
    p.add_argument('--val-interval', type=int, default=32)
    p.add_argument('--stage1-ckpt',
                   help='link this stage-1 network instead of training '
                        'stage 1')
    p.add_argument('--eval-passes', type=int, default=2)
    p.add_argument('--no-stage-eval', dest='stage_eval',
                   action='store_false',
                   help='skip the per-stage monitoring evaluation')
    p.add_argument('--no-pooled-eval', dest='pooled_eval',
                   action='store_false',
                   help='skip the pooled stage-6 evaluation')
    p.add_argument('--cfg-options', nargs='*', default=[])
    p.add_argument('--sched', default='EOPT',
                   help='schedule label recorded in results (EOPT/256)')
    args = p.parse_args()
    args.model_type = args.model_type or METHODS[args.method]
    run_incremental(args)


if __name__ == '__main__':
    main()

