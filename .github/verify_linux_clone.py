import json
import pathlib
import subprocess
from shutil import copyfile
import sys
import hashlib

import numpy as np
import pandas as pd

clone, out, baseline = map(pathlib.Path, sys.argv[1:])
out.mkdir()
scalp_check = "import json\nimport sys\nfrom pathlib import Path\nimport numpy as np\nsys.path.insert(0, 'src')\nimport control_analyses as control\nimport decode_choice as choice\nimport decode_stimulus as decoder\n\nconfig = json.loads(Path('ANALYSIS_CONFIG.json').read_text())\nrows = decoder.load_manifest(config).query(\"recording_id == 's01'\").sort_values('source_row').reset_index(drop=True)\nfor alignment, path in zip(decoder.ALIGNMENTS, choice.epoch_paths(config, 's01')):\n    epochs, _ = decoder.load_epochs(path, 's01', alignment, rows, None)\n    held = control.original_scores(Path('results/choice_decoding'), 's01', alignment, rows)\n    pattern = control.scalp_pattern(epochs, rows, alignment, config, held)\n    assert pattern.shape == (64,) and np.isfinite(pattern).all()\n    print(f'scalp_pattern s01 {alignment}: 64 finite channels', flush=True)\n"
for relative in (
    'results/stimulus_decoding/participant_auc.csv',
    'results/choice_decoding/participant_auc.csv',
    'results/incorrect_decoding/paired_participant_auc.csv',
    'results/temporal_generalization/s01/stimulus_matrices.npz',
    'results/temporal_generalization/s01/response_matrices.npz',
    'results/temporal_generalization/cohort_matrices.npz',
):
    destination = baseline / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(clone / relative, destination)

commands = [
    ('tests', ['-m', 'unittest', 'discover', '-s', 'tests', '-v']),
    ('behavior', ['src/analyze_behavior.py', '--output', str(out/'behavior')]),
    ('stimulus', ['src/decode_stimulus.py', '--aggregate-only']),
    ('choice', ['src/decode_choice.py', '--aggregate-only']),
    ('temporal_aggregate', ['src/temporal_generalization.py', '--aggregate-only']),
    ('temporal_s01', ['src/temporal_generalization.py', '--recording', 's01', '--output', str(out/'temporal')]),
    ('incorrect', ['src/decode_incorrect.py', '--output', str(out/'incorrect')]),
    ('inference', ['src/infer_decoding.py', '--incorrect-output', str(out/'incorrect'), '--output', str(out/'inference')]),
    ('models', ['src/fit_neural_behavior.py', '--output', str(out/'models')]),
    ('random_slopes', ['src/fit_neural_behavior_random_slopes.py', '--trials', str(out/'models/neural_behavior_trials.csv'),
                       '--output', str(out/'models')]),
    ('scalp_s01', ['-c', scalp_check]),
]
status = {}
for name, args in commands:
    print('Running', name, flush=True)
    completed = subprocess.run([sys.executable, '-B', *args], cwd=clone, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    (out / f'{name}.log').write_text(completed.stdout, encoding='utf-8')
    status[name] = completed.returncode
    print(name, 'exit', completed.returncode, flush=True)
    if completed.returncode or name == 'scalp_s01':
        print(completed.stdout[-6500:], flush=True)
(out/'status.json').write_text(json.dumps(status, indent=2))
assert all(code == 0 for code in status.values()), status

config = json.loads((clone/'ANALYSIS_CONFIG.json').read_text())
digest = hashlib.sha256((out/'behavior/fold_assignments.csv').read_bytes()).hexdigest()
assert digest == config['fold_manifest_sha256']
print('Rebuilt fold SHA-256:', digest)

def compare_csv(name, actual, expected, columns):
    fresh, saved = pd.read_csv(actual), pd.read_csv(expected)
    pd.testing.assert_frame_equal(fresh.drop(columns=columns), saved.drop(columns=columns), check_exact=True)
    distance = np.max(np.abs(fresh[columns].to_numpy() - saved[columns].to_numpy()))
    print(name, 'maximum absolute AUC difference', float(distance))
    return float(distance)

tolerance = 1e-12
differences = []
for name, extra in [('stimulus', ['choice_left_auc','choice_right_auc']), ('choice', ['stimulus_left_auc','stimulus_right_auc'])]:
    rel = pathlib.Path('results') / f'{name}_decoding' / 'participant_auc.csv'
    differences.append(compare_csv(name, clone/rel, baseline/rel, ['auc', *extra]))

rel = pathlib.Path('results/incorrect_decoding/paired_participant_auc.csv')
differences.append(compare_csv('incorrect', out/'incorrect/paired_participant_auc.csv', baseline/rel,
                               ['auc_stimulus', 'auc_choice', 'choice_minus_stimulus']))

for alignment in ['stimulus','response']:
    s01 = out/'temporal'/'s01'/f'{alignment}_matrices.npz'
    original = baseline/'results/temporal_generalization/s01'/s01.name
    with np.load(s01) as fresh, np.load(original) as saved:
        a, b = fresh['auc'], saved['auc']
        conditional = np.max(np.abs(fresh['conditional_auc'] - saved['conditional_auc']))
        diagonal = np.max(np.abs(np.diagonal(a,axis1=-2,axis2=-1) - np.diagonal(b,axis1=-2,axis2=-1)))
        maximum = np.max(np.abs(a-b))
        print('s01', alignment, 'refit max AUC difference', float(maximum), 'conditional', float(conditional),
              'diagonal', float(diagonal))
        differences.append(float(diagonal))

temporal_validation = json.loads((clone/'results/temporal_generalization/validation.json').read_text())
print('Temporal aggregate max diagonal AUC difference', temporal_validation['maximum_diagonal_auc_difference'])
differences.append(temporal_validation['maximum_diagonal_auc_difference'])
refit_audit = pd.read_csv(out/'temporal/s01/fit_audit.csv')
print('s01 max archived-margin difference', refit_audit.max_prior_margin_difference.max())
print('s01 max affine-margin difference', refit_audit.max_affine_margin_difference.max())
rel = pathlib.Path('results/temporal_generalization/cohort_matrices.npz')
with np.load(clone/rel) as fresh, np.load(baseline/rel) as saved:
    max_matrix = float(max(np.max(np.abs(fresh[k]-saved[k])) for k in ('stimulus_auc','response_auc')))
    print('Cohort temporal matrices max AUC difference', max_matrix)
    differences.append(max_matrix)

primary = pd.read_csv(out/'inference/primary_tests.csv').set_index('hypothesis')
h = primary.loc[['H1','H2','H3'],'estimate_auc'].to_numpy()
assert [f'{v:.8f}' for v in h] == ['0.04243327','-0.00410795','0.04574954'], h
print('H1, H2, H3:', [f'{v:+.8f}' for v in h])
inference = json.loads((out/'inference/inference_audit.json').read_text())
counts = [inference['significant_clusters'][rq] for rq in ('RQ1','RQ2','RQ3')]
assert counts == [2,0,2], counts
print('Significant clusters:', counts)
slopes = pd.read_csv(out/'models/neural_behavior_random_slopes.csv')
late = slopes.loc[(slopes.outcome=='right_choice') & (slopes.term=='choice_right_z')].iloc[0]
values = [f'{late[key]:.3f}' for key in ('odds_ratio','or_low','or_high')]
assert values == ['1.278','1.127','1.449'], values
print('Right-choice late OR and CI:', values)
assert max(differences) <= tolerance, f'AUC differences {differences} exceed {tolerance}'
print('AUC comparison absolute tolerance:', tolerance)
