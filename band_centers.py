#!/usr/bin/env python3
"""Generate 0–70% Sc:RuO2 cells and integrate Ru 4d / O 2p VASP PDOS."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.io import write

from sc_ruo2_chgnet import candidate


def generate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for percent in range(0, 71, 5):
        # 2x2x5 rutile: 40 Ru sites; 5% = 2 Sc and one O vacancy.
        n_sc = percent * 40 // 100
        for variant in range(args.variants):
            folder = args.output / f'sc{percent:02d}_v{variant:02d}'
            folder.mkdir(parents=True, exist_ok=True)
            atoms, sc, vacancies = candidate(n_sc, variant, 'vacancy', args.seed,
                                              repeats=(2, 2, 5))
            write(folder / 'POSCAR', atoms, format='vasp', direct=True, sort=True)
            write(folder / 'initial.extxyz', atoms)
            metadata = dict(sc_percent=percent, n_sc=n_sc, n_ru=40-n_sc,
                            n_oxygen_vacancies=len(vacancies), variant=variant,
                            composition=atoms.get_chemical_formula(),
                            source='unrelaxed rutile-derived model')
            (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2))
            rows.append(metadata | {'folder': str(folder)})
    with (args.output / 'structures.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Generated {len(rows)} structures at {args.output}')


def center(energy, density, lower, upper):
    mask = (energy >= lower) & (energy <= upper)
    if np.count_nonzero(mask) < 2:
        return None, 0.0
    e = energy[mask]
    d = density[mask]
    weight = float(np.trapezoid(d, e))
    if weight <= 0:
        return None, weight
    return float(np.trapezoid(e*d, e)/weight), weight


def analyze(args):
    from pymatgen.io.vasp.outputs import Vasprun
    from pymatgen.electronic_structure.core import OrbitalType

    rows = []
    for folder in sorted(args.input.glob('sc*_v*')):
        path = folder / 'vasprun.xml'
        if not path.exists():
            continue
        v = Vasprun(str(path), parse_dos=True, parse_eigen=False)
        complete = v.complete_dos
        energy = np.asarray(complete.energies) - complete.efermi
        for element, orbital, name in [('Ru', OrbitalType.d, 'Ru_4d'),
                                       ('O', OrbitalType.p, 'O_2p')]:
            sites = [site for site in complete.structure if site.specie.symbol == element]
            density = np.zeros_like(energy)
            for site in sites:
                dos = complete.get_site_spd_dos(site).get(orbital)
                if dos is None:
                    continue
                for spin_density in dos.densities.values():
                    density += np.asarray(spin_density)
            # Average per site; normalization cancels in the center, but weight is comparable.
            density /= len(sites)
            full, weight = center(energy, density, args.emin, args.emax)
            occupied, occ_weight = center(energy, density, args.emin, 0.0)
            rows.append(dict(folder=folder.name, sc_percent=int(folder.name[2:4]),
                             orbital=name, efermi_eV=float(complete.efermi),
                             full_center_minus_EF_eV=full,
                             occupied_center_minus_EF_eV=occupied,
                             full_integrated_weight_per_site=weight,
                             occupied_integrated_weight_per_site=occ_weight,
                             emin_minus_EF_eV=args.emin, emax_minus_EF_eV=args.emax))
    if not rows:
        raise SystemExit(f'No vasprun.xml found under {args.input}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} orbital centers to {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    g = sub.add_parser('generate', help='Generate 0,5,...,70%% models')
    g.add_argument('--output', type=Path, default=Path('dft_band_centers'))
    g.add_argument('--variants', type=int, default=1)
    g.add_argument('--seed', type=int, default=42)
    a = sub.add_parser('analyze', help='Analyze VASP vasprun.xml projected DOS')
    a.add_argument('--input', type=Path, default=Path('dft_band_centers'))
    a.add_argument('--output', type=Path, default=Path('band_centers.csv'))
    a.add_argument('--emin', type=float, default=-10.0)
    a.add_argument('--emax', type=float, default=5.0)
    args = p.parse_args()
    if args.command == 'generate':
        if args.variants < 1:
            p.error('variants must be >= 1')
        generate(args)
    else:
        if args.emin >= 0 or args.emax <= 0:
            p.error('Use emin < 0 < emax relative to Fermi level')
        analyze(args)


if __name__ == '__main__':
    main()
