#!/usr/bin/env python3
"""CHGNet RuO2:Sc 10–70% campaign on a 2x2x5 cell, then repeated 633.15 K MD."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from ase.io import write
from ase.optimize import FIRE

from sc_ruo2_chgnet import candidate, descriptors, get_calculator


def save_csv(path, rows):
    if rows:
        with path.open('w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--percent', type=int, nargs='+', default=[10, 20, 30, 40, 50, 60, 70])
    p.add_argument('--variants', type=int, default=3)
    p.add_argument('--seeds', type=int, nargs='+', default=[101, 202])
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    p.add_argument('--output', type=Path, default=Path('chgnet_trend_10_70'))
    p.add_argument('--force', action='store_true', help='Recompute existing completed jobs')
    args = p.parse_args()
    if any(x < 0 or x > 70 or x % 10 for x in args.percent):
        p.error('For the 2x2x5 cell use concentrations 0,10,...,70%')
    if args.variants < 1 or args.steps < 1 or args.save_every < 1 or not args.seeds:
        p.error('variants, steps, save-every, and seeds must be positive/nonempty')
    args.output.mkdir(parents=True, exist_ok=True)
    # 2x2x5 rutile has 40 Ru sites. Each 10% is 4 Sc; vacancy count is 2 per 10%.
    calc = get_calculator(args.device)
    rows = []
    winners = []
    for pct in sorted(set(args.percent)):
        n_sc = pct * 40 // 100
        candidates = []
        for variant in range(1 if n_sc == 0 else args.variants):
            label = f'sc{pct:02d}_v{variant:02d}'
            folder = args.output / 'relax' / label
            folder.mkdir(parents=True, exist_ok=True)
            result_path = folder / 'result.json'
            if result_path.exists() and not args.force:
                record = json.loads(result_path.read_text())
            else:
                atoms, sc, vacancies = candidate(n_sc, variant, 'vacancy', 42,
                                                  repeats=(2, 2, 5))
                reference = atoms.copy()
                write(folder / 'initial.extxyz', atoms)
                atoms.calc = calc
                opt = FIRE(atoms, logfile=str(folder / 'relax.log'))
                opt.run(fmax=0.05, steps=1000)
                write(folder / 'relaxed.extxyz', atoms)
                d = descriptors(atoms, reference, 2.4)
                record = dict(label=label, percent=pct, n_sc=n_sc,
                              n_oxygen_vacancies=len(vacancies), variant=variant,
                              converged=bool(opt.converged()),
                              energy_eV=float(atoms.get_potential_energy()),
                              metal_site_rms_A=d['metal_site_rms_A'],
                              oxygen_CN_3_fraction=d['oxygen_CN_3_fraction'])
                result_path.write_text(json.dumps(record, indent=2))
            rows.append(record)
            candidates.append((record, folder / 'relaxed.extxyz'))
            save_csv(args.output / 'relax_summary.csv', rows)
            print(f"{label}: converged={record['converged']} E={record['energy_eV']:.3f}", flush=True)
        converged = [x for x in candidates if x[0]['converged']]
        if not converged:
            print(f'{pct}%: no converged variant; skipping MD', flush=True)
            continue
        # Same composition only: total energies can be ranked within this concentration.
        winner = min(converged, key=lambda x: x[0]['energy_eV'])
        winners.append(str(winner[1]))
    (args.output / 'selected_structures.json').write_text(json.dumps(winners, indent=2))
    if not winners:
        raise SystemExit('No converged structures available for MD')
    cmd = [sys.executable, str(Path(__file__).with_name('repeat_md.py')),
           '--inputs', *winners, '--seeds', *map(str, args.seeds),
           '--steps', str(args.steps), '--save-every', str(args.save_every),
           '--device', args.device, '--output', str(args.output / 'md')]
    env = os.environ.copy()
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    subprocess.run(cmd, check=True, env=env)


if __name__ == '__main__':
    main()
