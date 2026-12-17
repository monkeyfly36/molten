#!/usr/bin/env python3
"""Refresh DFT concentration recommendations from CHGNet relax/MD summaries."""

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


def _load_relax(path: Path) -> List[dict]:
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        r['percent'] = int(r['percent'])
        r['variant'] = int(r['variant'])
        r['metal_site_rms_A'] = float(r['metal_site_rms_A'])
        r['oxygen_CN_3_fraction'] = float(r['oxygen_CN_3_fraction'])
        r['energy_eV'] = float(r['energy_eV'])
    return rows


def _load_md(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        m = re.match(r'sc(\d+)_v(\d+)_seed', r['label'])
        if not m:
            raise ValueError(f'Unexpected MD label: {r["label"]!r}')
        r['percent'] = int(m.group(1))
        r['variant'] = int(m.group(2))
        r['final_metal_site_rms_A'] = float(r['final_metal_site_rms_A'])
        r['final_oxygen_CN_3_fraction'] = float(r['final_oxygen_CN_3_fraction'])
    return rows


def _piecewise_breakpoint(x: List[int], y: List[float]) -> Optional[dict]:
    n = len(x)
    if n < 4:
        return None
    best = None
    for i in range(1, n - 1):
        if i < 2 or (n - i) < 2:
            continue
        x1, y1 = x[:i], y[:i]
        x2, y2 = x[i:], y[i:]

        def line_sse(xa, ya):
            if len(xa) < 2:
                slope = 0.0
                intercept = sum(ya) / len(ya)
            else:
                xm = sum(xa) / len(xa)
                ym = sum(ya) / len(ya)
                num = sum((a - xm) * (b - ym) for a, b in zip(xa, ya))
                den = sum((a - xm) ** 2 for a in xa) or 1e-12
                slope = num / den
                intercept = ym - slope * xm
            sse = sum((yi - (slope * xi + intercept)) ** 2 for xi, yi in zip(xa, ya))
            return sse, slope, intercept

        s1, m1, _ = line_sse(x1, y1)
        s2, m2, _ = line_sse(x2, y2)
        sse = s1 + s2
        bp = (x[i - 1] + x[i]) / 2
        if best is None or sse < best['sse']:
            best = dict(breakpoint_percent=bp, split_at_percent=x[i],
                        sse=sse, slope_low=m1, slope_high=m2)
    return best


def _slope_change_percent(x: List[int], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    slopes = [(y[i] - y[i - 1]) / (x[i] - x[i - 1]) for i in range(1, len(x))]
    if len(slopes) < 2:
        return None
    jumps = [abs(slopes[i] - slopes[i - 1]) for i in range(1, len(slopes))]
    idx = max(range(len(jumps)), key=lambda i: jumps[i])
    return (x[idx] + x[idx + 1]) / 2


def _winner_by_percent(relax: List[dict]) -> Dict[int, dict]:
    by_pct = defaultdict(list)
    for r in relax:
        by_pct[r['percent']].append(r)
    return {pct: min(grp, key=lambda g: g['energy_eV']) for pct, grp in by_pct.items()}


def _md_means(md: List[dict]) -> Dict[int, dict]:
    by_pct = defaultdict(list)
    for r in md:
        by_pct[r['percent']].append(r)
    out = {}
    for pct, grp in by_pct.items():
        out[pct] = {
            'metal_site_rms_A': sum(g['final_metal_site_rms_A'] for g in grp) / len(grp),
            'oxygen_CN_3_fraction': sum(g['final_oxygen_CN_3_fraction'] for g in grp) / len(grp),
            'n_seeds': len(grp),
        }
    return out


def _dft_grid_pcts(band_centers: Path) -> List[int]:
    if not band_centers.is_dir():
        return []
    pcts = []
    for folder in band_centers.glob('sc*_v00'):
        pcts.append(int(folder.name[2:4]))
    return sorted(set(pcts))


def _round_to_grid(pct: float, grid: List[int]) -> Optional[int]:
    if not grid:
        return None
    return min(grid, key=lambda g: abs(g - pct))


def compute(cfg: dict) -> dict:
    relax_path = Path(cfg['relax_summary'])
    md_path = Path(cfg['md_summary'])
    band_centers = Path(cfg['dft_band_centers'])
    gates = cfg['gates']

    relax = _load_relax(relax_path)
    md = _load_md(md_path)
    winners = _winner_by_percent(relax)
    md_mean = _md_means(md)
    percents = sorted(winners)
    dft_pcts = _dft_grid_pcts(band_centers)

    def winner_metric(metric: str, p: int) -> float:
        return winners[p][metric]

    md_pct_with_data = sorted(md_mean)
    x_md = md_pct_with_data

    series = {
        'relax_winner_metal_site_rms_A': {
            'x': percents,
            'y': [winner_metric('metal_site_rms_A', p) for p in percents],
        },
        'relax_winner_oxygen_CN_3_fraction': {
            'x': percents,
            'y': [winner_metric('oxygen_CN_3_fraction', p) for p in percents],
        },
        'md_mean_metal_site_rms_A': {
            'x': x_md,
            'y': [md_mean[p]['metal_site_rms_A'] for p in x_md],
        },
        'md_mean_oxygen_CN_3_fraction': {
            'x': x_md,
            'y': [md_mean[p]['oxygen_CN_3_fraction'] for p in x_md],
        },
    }

    changepoints = {}
    for name, s in series.items():
        bp = _piecewise_breakpoint(s['x'], s['y'])
        sc = _slope_change_percent(s['x'], s['y'])
        changepoints[name] = {
            'piecewise_two_segment': bp,
            'largest_slope_change_percent': sc,
        }

    bp_vals = [
        changepoints[k]['piecewise_two_segment']['breakpoint_percent']
        for k in changepoints
        if changepoints[k]['piecewise_two_segment']
    ]
    transition_lo = min(bp_vals) if bp_vals else None
    transition_hi = max(bp_vals) if bp_vals else None

    base_rms = winner_metric('metal_site_rms_A', percents[0])
    crossings = {}
    threshold_checks = [
        ('relax_RMS_gt_A', lambda p, i: winner_metric('metal_site_rms_A', p) > gates['relax_rms_A']),
        ('relax_RMS_gt_multiple_of_10pct_winner',
         lambda p, i: winner_metric('metal_site_rms_A', p) > gates['relax_rms_multiple'] * base_rms),
        ('relax_CN3_lt', lambda p, i: winner_metric('oxygen_CN_3_fraction', p) < gates['relax_cn3_95']),
        ('relax_CN3_lt_90', lambda p, i: winner_metric('oxygen_CN_3_fraction', p) < gates['relax_cn3_90']),
        ('md_RMS_gt_A', lambda p, i: p in md_mean and md_mean[p]['metal_site_rms_A'] > gates['md_rms_A']),
        ('md_CN3_lt_90', lambda p, i: p in md_mean and md_mean[p]['oxygen_CN_3_fraction'] < gates['md_cn3_90']),
        ('md_CN3_lt_85', lambda p, i: p in md_mean and md_mean[p]['oxygen_CN_3_fraction'] < gates['md_cn3_85']),
    ]
    for name, fn in threshold_checks:
        first = None
        for i, p in enumerate(percents):
            if fn(p, i):
                first = p
                break
        crossings[name] = first

    def struct_ok(p: int) -> bool:
        if winner_metric('metal_site_rms_A', p) > gates['acceptable_relax_rms_A']:
            return False
        if winner_metric('oxygen_CN_3_fraction', p) < gates['acceptable_relax_cn3']:
            return False
        if p in md_mean:
            if md_mean[p]['metal_site_rms_A'] > gates['acceptable_md_rms_A']:
                return False
            if md_mean[p]['oxygen_CN_3_fraction'] < gates['acceptable_md_cn3']:
                return False
        return True

    conservative_acceptable = [p for p in percents if struct_ok(p)]

    def on_grid(values: List[int]) -> List[int]:
        return sorted({p for p in values if p in dft_pcts})

    minimal = on_grid([0, 10, 20, 30, 40, 50, 60])
    core = on_grid([0, 10, 20, 30, 40] + [p for p in conservative_acceptable if p <= 40])
    refined_extra = []
    if transition_lo is not None:
        refined_extra.append(_round_to_grid(transition_lo, dft_pcts))
    if transition_hi is not None:
        refined_extra.append(_round_to_grid(transition_hi, dft_pcts))
    refined_extra = [x for x in refined_extra if x is not None]
    refined = on_grid(list(set(core + [15, 25, 35, 45] + refined_extra)))
    full_bracket = on_grid(list(set(refined + [50, 55, 60, 65, 70])))

    alignment = []
    for p in percents:
        w = winners[p]
        poscar = band_centers / f'sc{p:02d}_v00' / 'POSCAR'
        alignment.append({
            'percent': p,
            'chgnet_winner_label': w['label'],
            'chgnet_winner_variant': w['variant'],
            'dft_poscar': str(poscar),
            'poscar_exists': poscar.exists(),
            'variant_match': w['variant'] == 0,
        })

    by_percent_rows = []
    for p in percents:
        w = winners[p]
        row = {
            'percent': p,
            'relax_winner': w['label'],
            'relax_winner_RMS_A': w['metal_site_rms_A'],
            'relax_winner_CN3': w['oxygen_CN_3_fraction'],
        }
        if p in md_mean:
            row['md_mean_RMS_A'] = md_mean[p]['metal_site_rms_A']
            row['md_mean_CN3'] = md_mean[p]['oxygen_CN_3_fraction']
            row['md_delta_RMS_A'] = md_mean[p]['metal_site_rms_A'] - w['metal_site_rms_A']
            row['md_n_seeds'] = md_mean[p]['n_seeds']
        else:
            row['md_mean_RMS_A'] = None
            row['md_mean_CN3'] = None
            row['md_delta_RMS_A'] = None
            row['md_n_seeds'] = 0
        by_percent_rows.append(row)

    md_missing = [p for p in percents if p not in md_mean]

    return {
        'schema_version': 1,
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'inputs': {
            'relax_summary': str(relax_path.resolve()),
            'md_summary': str(md_path.resolve()),
            'dft_band_centers': str(band_centers.resolve()),
        },
        'gates': gates,
        'by_percent': by_percent_rows,
        'changepoints': changepoints,
        'transition_zone_percent': {
            'low': transition_lo,
            'high': transition_hi,
            'note': 'Piecewise two-segment min-SSE breakpoints across available metrics.',
        },
        'threshold_first_crossing_percent': crossings,
        'intervals': {
            'conservative_structural_acceptable_percent': conservative_acceptable,
            'early_deviation_percent_from_crossings': {
                'relax_RMS_gt_A': crossings['relax_RMS_gt_A'],
                'md_RMS_or_CN3': crossings['md_RMS_gt_A'] or crossings['md_CN3_lt_90'],
            },
            'working_hypothesis_dft_oer_screen_percent': {'low': 20, 'high': 40,
                                                            'note': 'CHGNet-only; needs DFT/OER for optimum.'},
            'avoid_rutile_carrier_model_percent_ge': 55,
        },
        'recommended_sc_percent': {
            'minimal': minimal,
            'core': core,
            'refined_breakpoint': refined,
            'full_bracket': full_bracket,
        },
        'dft_grid_sc_percent_v00': dft_pcts,
        'chgnet_winner_vs_dft_poscar': alignment,
        'md_missing_percent': md_missing,
        'caveats': [
            'Total energies are not comparable across concentrations.',
            'MD is short (see md_summary time_ps); use trajectories for drift checks.',
            'DFT grid uses variant 0; CHGNet MD winners may use other variants.',
            'Structural intervals are not acidic-OER optima without Pourbaix/adsorption DFT.',
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--relax-summary', type=Path,
                   default=Path('chgnet_trend_10_70/relax_summary.csv'))
    p.add_argument('--md-summary', type=Path,
                   default=Path('chgnet_trend_10_70/md/summary.csv'))
    p.add_argument('--dft-band-centers', type=Path, default=Path('dft_band_centers'))
    p.add_argument('--output', type=Path, default=Path('dft_recommended_percent.json'))
    p.add_argument('--relax-rms-A', type=float, default=0.15)
    p.add_argument('--relax-rms-multiple', type=float, default=3.0)
    p.add_argument('--relax-cn3-95', type=float, default=0.95)
    p.add_argument('--relax-cn3-90', type=float, default=0.90)
    p.add_argument('--md-rms-A', type=float, default=0.35)
    p.add_argument('--md-cn3-90', type=float, default=0.90)
    p.add_argument('--md-cn3-85', type=float, default=0.85)
    p.add_argument('--acceptable-relax-rms-A', type=float, default=0.35)
    p.add_argument('--acceptable-relax-cn3', type=float, default=0.90)
    p.add_argument('--acceptable-md-rms-A', type=float, default=0.45)
    p.add_argument('--acceptable-md-cn3', type=float, default=0.88)
    args = p.parse_args()

    gates = {
        'relax_rms_A': args.relax_rms_A,
        'relax_rms_multiple': args.relax_rms_multiple,
        'relax_cn3_95': args.relax_cn3_95,
        'relax_cn3_90': args.relax_cn3_90,
        'md_rms_A': args.md_rms_A,
        'md_cn3_90': args.md_cn3_90,
        'md_cn3_85': args.md_cn3_85,
        'acceptable_relax_rms_A': args.acceptable_relax_rms_A,
        'acceptable_relax_cn3': args.acceptable_relax_cn3,
        'acceptable_md_rms_A': args.acceptable_md_rms_A,
        'acceptable_md_cn3': args.acceptable_md_cn3,
    }
    cfg = dict(relax_summary=args.relax_summary, md_summary=args.md_summary,
               dft_band_centers=args.dft_band_centers, gates=gates)
    report = compute(cfg)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'Wrote {args.output}', flush=True)
    rec = report['recommended_sc_percent']
    print(f"  core: {rec['core']}", flush=True)
    tz = report['transition_zone_percent']
    print(f"  transition ~{tz['low']}–{tz['high']}%", flush=True)
    print(f"  conservative OK: {report['intervals']['conservative_structural_acceptable_percent']}",
          flush=True)


if __name__ == '__main__':
    main()