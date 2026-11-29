"""Regenerate Milestone 6 results from the repository root.

Usage: python reproduce.py [--all]
Outputs are isolated in results/reproduced/<UTC timestamp>/.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'Data' / 'E0_cleaned.csv'


def plot_results(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    table = summary.sort_values('macro_f1_mean')
    labels = [f'{m} — {s}' for m, s in zip(table.model, table.setting)]
    means = table.macro_f1_mean.to_numpy()
    errors = np.maximum(0, np.vstack([
        means - table.macro_f1_ci_low.to_numpy(),
        table.macro_f1_ci_high.to_numpy() - means,
        ]))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(labels, means, xerr=errors, capsize=4)
    ax.set(xlim=(0, 1), xlabel='Test macro F1 (mean and 95% t-interval)',
           title='Final model comparison — five seeds, fixed test split')
    fig.tight_layout()
    fig.savefig(output / 'main_results.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true',
                        help='Also regenerate tuning and validation diagnostics')
    args = parser.parse_args()
    if not DATA.is_file():
        parser.error(f'Missing dataset: {DATA}. Restore the original cleaned CSV.')

    from src import final_evaluation as final
    from src.data_pipeline import prepare_data

    output = ROOT / 'results' / 'reproduced' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True)
    started = time.perf_counter()
    manifest = {
        'status': 'running', 'python': platform.python_version(),
        'platform': platform.platform(), 'processor': platform.processor(),
        'packages': {p: metadata.version(p) for p in
                     ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib')},
        'data_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__).resolve(), *sorted((ROOT / 'src').glob('*.py'))]},
        'seeds': list(final.SEEDS), 'feature_group': final.FEATURE_GROUP,
        'window': final.WINDOW, 'full_diagnostics': args.all,
    }
    try:
        train, validation, test = prepare_data()
        counts = [len(train), len(validation), len(test)]
        manifest['split_counts'] = counts
        if counts != [125, 28, 27]:
            raise ValueError(f'Expected original split [125, 28, 27], got {counts}')
        if args.all:
            from src import tuning, error_analysis, section46_experiments
            tuning.RESULTS_DIR = output
            tuning.run_tuning()
            error_analysis.OUTPUT_DIR = output / 'error_analysis'
            error_analysis.run_error_analysis()
            section46_experiments.run_section46(output / 'section46')
        final.RESULTS_DIR = output
        summary = final.run_final_evaluation()
        if len(summary) != 8:
            raise ValueError('Expected eight final model configurations.')
        plot_results(summary, output)
        manifest['status'] = 'complete'
        print(f'\nResults saved to {output}')
    except Exception as exc:
        manifest.update(status='failed', error=repr(exc))
        raise
    finally:
        manifest['elapsed_seconds'] = time.perf_counter() - started
        (output / 'regeneration_manifest.json').write_text(
            json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(f'Elapsed: {manifest["elapsed_seconds"]:.2f} seconds')


if __name__ == '__main__':
    main()
