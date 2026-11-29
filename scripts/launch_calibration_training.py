"""Bounded subprocess queue for the fixed phase-four training protocol.

No test evaluation is launched here. Each worker preserves its own immutable
design, job logs and failed/partial directories. Resumption reuses only verified
complete jobs; it never resumes an optimizer from a partial training file.
"""
from __future__ import annotations
import argparse
import collections
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

from rememtree.utils import save_json

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('etth1', 'exchange_rate', 'illness', 'ecb_fx8', 'weather_clean', 'etth2')
MODELS = ('DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')


def run_queue(jobs, workers, log_root, stage):
    if workers < 1: raise ValueError('Worker count must be positive')
    log_root = Path(log_root); log_root.mkdir(parents=True, exist_ok=True)
    pending = collections.deque(jobs); active = {}; done = []; failed = []
    env = {**os.environ, 'PYTHONPATH': str(ROOT/'src'), 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}
    def status():
        save_json(log_root/f'{stage}_queue_status.json', {
            'stage': stage, 'completed': done, 'failed': failed,
            'active': [{'name': name, 'pid': p.pid} for p, name, stream in active.values()],
            'pending': [name for name, command in pending], 'workers': workers,
            'test_predictions_performed': False})
    try:
        while pending or active:
            while pending and len(active) < workers and not failed:
                name, command = pending.popleft()
                # Append launcher logs on completed-job resumption, never erase.
                stream = (log_root/f'{name}.log').open('a', encoding='utf-8', buffering=1)
                stream.write('\nCOMMAND '+json.dumps(command)+'\n')
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT)
                active[process.pid] = (process, name, stream)
                print(f'Started {name}: pid={process.pid}', flush=True)
            status()
            for pid, (process, name, stream) in list(active.items()):
                code = process.poll()
                if code is not None:
                    stream.close(); del active[pid]
                    (done if code == 0 else failed).append({'name': name, 'exit_code': code})
                    print(f'Finished {name}: exit={code}', flush=True)
            if failed and not active: break
            if active: time.sleep(1)
        status()
        if failed: raise RuntimeError(f'{stage} failed; partial artifacts retained: {failed}')
    except BaseException:
        for process, name, stream in active.values():
            if process.poll() is None: process.terminate()
        for process, name, stream in active.values():
            try: process.wait(timeout=20)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
            stream.close()
        raise


def launch(args):
    root = Path(args.output_root).resolve(); logs = root/'launcher_logs'
    studies, baseline_root = root/'calibration_study', root/'calibration_baselines'
    if args.stage in {'own', 'all'}:
        jobs = [(f'own_{d}', [sys.executable, 'scripts/run_calibration_study.py',
                 '--phase3-results', str(Path(args.phase3_results).resolve()),
                 '--data-root', str(Path(args.data_root).resolve()), '--datasets', d,
                 '--output', str(studies/d), '--stage', 'train']) for d in DATASETS]
        run_queue(jobs, args.own_workers, logs, 'own')
    if args.stage in {'baselines', 'all'}:
        prefix = [sys.executable, 'scripts/run_calibration_baselines.py', '--studies', str(studies),
                  '--output', str(baseline_root)]
        run_queue([('baseline_plan', [*prefix, '--stage', 'plan'])], 1, logs, 'baseline_plan')
        jobs = [(f'baseline_{d}_{m}', [*prefix, '--stage', 'train', '--dataset', d, '--model', m])
                for d in DATASETS for m in MODELS]
        run_queue(jobs, args.baseline_workers, logs, 'baselines')
        run_queue([('baseline_report', [*prefix, '--stage', 'report'])], 1, logs, 'baseline_report')


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(f'Launcher received signal {signum}; stopping active child jobs')
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase3-results', required=True)
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--output-root', default='results')
    parser.add_argument('--stage', choices=['own', 'baselines', 'all'], default='all')
    parser.add_argument('--own-workers', type=int, default=3)
    parser.add_argument('--baseline-workers', type=int, default=2)
    launch(parser.parse_args())
