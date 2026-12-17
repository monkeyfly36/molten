#!/usr/bin/env python3
"""Repeat 633.15 K CHGNet MD from already relaxed Sc:RuO2 structures."""

import argparse
import csv
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from sc_ruo2_chgnet import descriptors, get_calculator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', nargs='+', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[101, 202, 303])
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--temperature', type=float, default=633.15)
    p.add_argument('--timestep-fs', type=float, default=0.5)
    p.add_argument('--cutoff', type=float, default=2.4)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', type=Path, default=Path('chgnet_repeat_md'))
    args = p.parse_args()
    if args.steps <= 0 or args.save_every <= 0:
        p.error('steps and save-every must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    calc = get_calculator(args.device)
    rows = []
    for source in args.inputs:
        for seed in args.seeds:
            label = f'{source.parent.name}_seed{seed}'
            out = args.output / label
            out.mkdir(exist_ok=True)
            atoms = read(source)
            reference = read(source.parent / 'initial.extxyz')
            atoms.calc = calc
            MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature,
                                          rng=np.random.RandomState(seed))
            Stationary(atoms)
            dyn = Langevin(atoms, args.timestep_fs * units.fs,
                           temperature_K=args.temperature,
                           friction=10 / (1000 * units.fs))
            frames = []
            with open(out / 'md.csv', 'w', newline='') as fh:
                writer = csv.writer(fh)
                writer.writerow(['step', 'time_ps', 'temperature_K', 'energy_eV',
                                 'metal_site_rms_A', 'metal_site_max_A',
                                 'oxygen_CN_3_fraction', 'sc_O_CN_mean', 'ru_O_CN_mean'])
                for start in range(0, args.steps, args.save_every):
                    n = min(args.save_every, args.steps-start)
                    dyn.run(n)
                    d = descriptors(atoms, reference, args.cutoff)
                    row = [start+n, (start+n)*args.timestep_fs/1000,
                           float(atoms.get_temperature()), float(atoms.get_potential_energy()),
                           d['metal_site_rms_A'], d['metal_site_max_A'],
                           d['oxygen_CN_3_fraction'], d['sc_O_CN_mean'], d['ru_O_CN_mean']]
                    writer.writerow(row)
                    frames.append(row)
                    write(out / 'trajectory.extxyz', atoms, append=True)
            write(out / 'final.extxyz', atoms)
            last = frames[-1]
            rows.append(dict(label=label, source=str(source), seed=seed,
                             steps=args.steps, time_ps=last[1],
                             final_temperature_K=last[2], final_energy_eV=last[3],
                             final_metal_site_rms_A=last[4], final_metal_site_max_A=last[5],
                             final_oxygen_CN_3_fraction=last[6],
                             final_sc_O_CN_mean=last[7], final_ru_O_CN_mean=last[8]))
            with open(args.output / 'summary.csv', 'w', newline='') as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f'{label}: {last[1]:.2f} ps, O3={last[6]:.3f}, metal_RMS={last[4]:.3f} Å', flush=True)


if __name__ == '__main__':
    main()
