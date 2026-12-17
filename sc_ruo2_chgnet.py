#!/usr/bin/env python3
"""Screen Sc-substituted rutile RuO2 with CHGNet at 633.15 K."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.io import write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE


def ideal_cell(repeats=(2, 2, 3)):
    # Rutile conventional cell, two Ru and four O; lattice values in angstrom.
    a, c, u = 4.49, 3.11, 0.305
    positions = [(0, 0, 0), (.5, .5, .5),
                 (u, u, 0), (1-u, 1-u, 0),
                 (.5+u, .5-u, .5), (.5-u, .5+u, .5)]
    return Atoms('Ru2O4', scaled_positions=positions,
                 cell=[a, a, c], pbc=True).repeat(repeats)


def candidate(n_sc, variant, compensation, seed, repeats=(2, 2, 3)):
    atoms = ideal_cell(repeats)
    rng = np.random.default_rng(seed + 1009*n_sc + variant)
    metal = np.array([i for i, atom in enumerate(atoms) if atom.symbol == 'Ru'])
    oxygen = np.array([i for i, atom in enumerate(atoms) if atom.symbol == 'O'])
    chosen_sc = rng.choice(metal, size=n_sc, replace=False)
    for i in chosen_sc:
        atoms[int(i)].symbol = 'Sc'
    removed = []
    if compensation == 'vacancy':
        if n_sc % 2:
            raise ValueError('Odd n_sc cannot use the 2 Sc : 1 oxygen vacancy model')
        available = list(map(int, oxygen))
        for _ in range(n_sc // 2):
            if variant % 2 == 0:
                distances = atoms.get_all_distances(mic=True)[np.ix_(chosen_sc, available)]
                closest = np.min(distances, axis=0)
                pool = np.argsort(closest)[:min(8, len(available))]
                picked = available[int(rng.choice(pool))]
            else:
                picked = int(rng.choice(available))
            removed.append(picked)
            available.remove(picked)
        del atoms[sorted(removed, reverse=True)]
    return atoms, sorted(map(int, chosen_sc)), sorted(removed)


def descriptors(atoms, reference, cutoff):
    metal = [i for i, atom in enumerate(atoms) if atom.symbol in ('Ru', 'Sc')]
    oxygen = [i for i, atom in enumerate(atoms) if atom.symbol == 'O']
    distances = atoms.get_all_distances(mic=True)[np.ix_(metal, oxygen)]
    bonded = distances < cutoff
    metal_cn = bonded.sum(axis=1)
    oxygen_cn = bonded.sum(axis=0)
    bonds = distances[bonded]
    sc_cn = [int(metal_cn[j]) for j, i in enumerate(metal) if atoms[i].symbol == 'Sc']
    ru_cn = [int(metal_cn[j]) for j, i in enumerate(metal) if atoms[i].symbol == 'Ru']
    # Fixed NVT cell: reference metal indices remain unchanged after O deletion.
    diff = atoms.positions[metal] - reference.positions[metal]
    fractional = diff @ np.linalg.inv(atoms.cell.array)
    fractional -= np.round(fractional)
    disp = np.linalg.norm(fractional @ atoms.cell.array, axis=1)
    return {
        'metal_site_rms_A': float(np.sqrt(np.mean(disp**2))),
        'metal_site_max_A': float(np.max(disp)),
        'sc_O_CN_mean': float(np.mean(sc_cn)) if sc_cn else None,
        'ru_O_CN_mean': float(np.mean(ru_cn)) if ru_cn else None,
        'metal_CN_lt4_fraction': float(np.mean(metal_cn < 4)),
        'oxygen_CN_3_fraction': float(np.mean(oxygen_cn == 3)),
        'metal_O_bond_mean_A': float(np.mean(bonds)) if len(bonds) else None,
        'metal_O_bond_std_A': float(np.std(bonds)) if len(bonds) else None,
        'sc_CN_histogram': {str(k): sc_cn.count(k) for k in sorted(set(sc_cn))},
    }


def get_calculator(device):
    try:
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
    except ImportError as exc:
        raise SystemExit('Install dependencies: python -m pip install -r requirements.txt') from exc
    return CHGNetCalculator(model=CHGNet.load(), use_device=device)


def run_one(args, calc, n_sc, variant, compensation):
    label = f'sc{n_sc:02d}_{compensation}_v{variant:02d}'
    out = args.output / label
    out.mkdir(parents=True, exist_ok=True)
    atoms, sc_sites, vacancies = candidate(n_sc, variant, compensation, args.seed)
    reference = atoms.copy()
    write(out / 'initial.extxyz', atoms)
    (out / 'configuration.json').write_text(json.dumps({
        'n_sc': n_sc, 'x_ru_sites': n_sc/24, 'compensation': compensation,
        'sc_original_indices': sc_sites, 'vacancy_original_indices': vacancies,
        'temperature_K': args.temperature, 'seed': args.seed + 1009*n_sc + variant
    }, indent=2))
    atoms.calc = calc
    opt = FIRE(atoms, logfile=str(out / 'relax.log'))
    opt.run(fmax=args.fmax, steps=args.max_relax_steps)
    relaxed = opt.converged()
    energy = float(atoms.get_potential_energy())
    write(out / 'relaxed.extxyz', atoms)
    before = descriptors(atoms, reference, args.cn_cutoff)
    if args.steps:
        rng = np.random.RandomState(args.seed + 1009*n_sc + variant)
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)
        Stationary(atoms)
        dyn = Langevin(atoms, args.timestep_fs*units.fs,
                       temperature_K=args.temperature,
                       friction=args.friction_ps/(1000*units.fs))
        with open(out / 'md.csv', 'w', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(['step', 'time_ps', 'T_K', 'potential_eV',
                             'metal_site_rms_A', 'sc_O_CN_mean', 'ru_O_CN_mean'])
            for start in range(0, args.steps, args.save_every):
                count = min(args.save_every, args.steps-start)
                dyn.run(count)
                d = descriptors(atoms, reference, args.cn_cutoff)
                done = start + count
                writer.writerow([done, done*args.timestep_fs/1000,
                                 float(atoms.get_temperature()),
                                 float(atoms.get_potential_energy()),
                                 d['metal_site_rms_A'], d['sc_O_CN_mean'], d['ru_O_CN_mean']])
                write(out / 'trajectory.extxyz', atoms, append=True)
    write(out / 'final.extxyz', atoms)
    after = descriptors(atoms, reference, args.cn_cutoff)
    return {'label': label, 'n_sc': n_sc, 'x_ru_sites': n_sc/24,
            'compensation': compensation, 'variant': variant,
            'n_atoms': len(atoms), 'relax_converged': relaxed,
            'relaxed_energy_eV': energy,
            **{f'relaxed_{k}': v for k, v in before.items()},
            **{f'final_{k}': v for k, v in after.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('chgnet_outputs'))
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--temperature', type=float, default=633.15)
    p.add_argument('--n-sc', type=int, nargs='+', default=list(range(0, 13, 2)))
    p.add_argument('--compensation', choices=['vacancy', 'none', 'both'], default='both')
    p.add_argument('--variants', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=0, help='MD steps; default 0 = relaxation only')
    p.add_argument('--timestep-fs', type=float, default=0.5)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--friction-ps', type=float, default=10.0)
    p.add_argument('--fmax', type=float, default=0.05)
    p.add_argument('--max-relax-steps', type=int, default=1000)
    p.add_argument('--cn-cutoff', type=float, default=2.4)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if (any(n < 0 or n > 12 for n in args.n_sc) or args.variants < 1 or
            args.steps < 0 or args.save_every < 1 or args.timestep_fs <= 0):
        p.error('Require 0 <= n-sc <= 12, variants >= 1, steps >= 0, save-every >= 1, timestep-fs > 0')
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in args.n_sc:
        comps = ['vacancy', 'none'] if args.compensation == 'both' else [args.compensation]
        for comp in comps:
            if comp == 'vacancy' and n % 2:
                continue
            if n == 0 and comp == 'none' and args.compensation == 'both':
                continue
            for v in range(1 if n == 0 else args.variants):
                jobs.append((n, v, comp))
    if args.dry_run:
        for n, v, comp in jobs:
            atoms, _, _ = candidate(n, v, comp, args.seed)
            write(args.output / f'sc{n:02d}_{comp}_v{v:02d}.extxyz', atoms)
        print(f'Wrote {len(jobs)} initial structures to {args.output}')
        return
    calc = get_calculator(args.device)
    rows = []
    for n, v, comp in jobs:
        row = run_one(args, calc, n, v, comp)
        rows.append(row)
        print(f"{row['label']}: converged={row['relax_converged']} "
              f"site_RMS={row['final_metal_site_rms_A']:.3f} Å", flush=True)
        with open(args.output / 'summary.csv', 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
