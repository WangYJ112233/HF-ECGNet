"""Generate the Markdown of the supplementary tables on the comparator models from figures/data (written to outputs/tables/comparator_tables.json); no number is copied by hand."""
import json, os, sys
import pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..'))  # src/
import config as CFG  # noqa: E402
D = str(CFG.FIG_DATA)
from hflib import statements as ST
m = lambda x: x.replace('-', '−')
def num(x, plus=False):     # a negative value that rounds to zero gets more decimals (−0.0004, never −0.000)
    k = 3
    while x < 0 and round(x, k) == 0 and k < 6: k += 1
    return m(f'{x:+.{k}f}' if plus else f'{x:.{k}f}')
rng = lambda l, h: f'{num(l)} to {num(h)}' if min(l, h) < 0 else f'{num(l)}–{num(h)}'     # AHA: "to" when an end is negative
ci = lambda e, l, h: f'{num(e)} ({rng(l, h)})'
dci = lambda e, l, h: f'{num(e, True)} ({rng(l, h)})'
perf, con = pd.read_csv(f'{D}/performance.csv'), pd.read_csv(f'{D}/contrasts.csv')
lc, ms = pd.read_csv(f'{D}/lvef_clinical.csv'), pd.read_csv(f'{D}/mortality_screened_clinical.csv')
SET = {'test': 'MIMIC-Inpatient test', 'hf_fresh': 'MIMIC-Return-visit test', 'ed_fresh': 'MIMIC-ED test'}
out = {}
def P(task, s, model, with_ci=True):
    r = perf[(perf.task == task) & (perf.set == s) & (perf.model == model)]
    if r.empty: return '—'
    r = r.iloc[0]; return ci(r.auroc, r.auroc_ci_low, r.auroc_ci_high) if with_ci else f'{r.auroc:.3f}'
def PR(task, s, model):
    r = perf[(perf.task == task) & (perf.set == s) & (perf.model == model)].iloc[0]; return ci(r.auprc, r.auprc_ci_low, r.auprc_ci_high)
def C(task, s, contrast):
    r = con[(con.task == task) & (con.set == s) & (con.contrast == contrast)]
    if r.empty: return '—'
    r = r.iloc[0]; return dci(r.delta, r.ci_low, r.ci_high)
# ---- LVEF <50%: HF-ECGNet-EF and the conventional ECG models (Table S4A)
t = ['| Set | n (positive) | HF-ECGNet-EF AUROC | AUPRC | Conventional ECG model | Conventional ECG model, measurements only | Age–sex model | HF-ECGNet-EF − Conventional ECG model |', '|---|---|---|---|---|---|---|---|']
for s, lab in (('test', 'MIMIC-Inpatient test'), ('hf_fresh', 'MIMIC-Return-visit test')):
    r = perf[(perf.task == 'lvef') & (perf.set == s) & (perf.model == 'ecg_v3')].iloc[0]
    t.append(f"| {lab} | {int(r.n):,} ({int(r.events):,}) | {P('lvef', s, 'ecg_v3')} | {PR('lvef', s, 'ecg_v3')} | {P('lvef', s, 'conv_full')} | {P('lvef', s, 'conv_meas')} | {P('lvef', s, 'age_sex_v3', False)} | {C('lvef', s, 'ecg_v3_minus_conv_full')}{'¹' if s == 'test' else ''} |")
out['lvef_conventional_ecg'] = '\n'.join(t)
out['lvef_conventional_ecg_note'] = f"HF-ECGNet-EF minus the conventional ECG model with measurements only: {C('lvef','test','ecg_v3_minus_conv_meas')} and {C('lvef','hf_fresh','ecg_v3_minus_conv_meas')}; conventional ECG model minus the measurements-only model: {C('lvef','test','conv_full_minus_conv_meas')} and {C('lvef','hf_fresh','conv_full_minus_conv_meas')}."
# ---- LVEF <50%: clinical models (Table S4C)
def L(s, model, kind='auroc', what='auroc'):
    r = lc[(lc.set == s) & (lc.model == model) & (lc.kind == kind)].iloc[0]
    return ci(r[what], r[f'{what}_ci_low'], r[f'{what}_ci_high']) if kind == 'auroc' else dci(r.delta, r.delta_ci_low, r.delta_ci_high)
t = ['| Set | n (positive) | HF-ECGNet-EF | Clinical model | Clinical + ECG model | Age–sex model | Age, sex, haemoglobin, creatinine, sodium, AF/flutter | HF-ECGNet-EF − Clinical model | Clinical + ECG model − HF-ECGNet-EF | Clinical model − Age–sex model |', '|---|---|---|---|---|---|---|---|---|---|']
for s, lab in (('test', 'MIMIC-Inpatient test'),):
    r = lc[(lc.set == s) & (lc.kind == 'auroc')].iloc[0]
    t.append(f"| {lab} | {int(r.n):,} ({int(r.events):,}) | " + ' | '.join(L(s, k) for k in ('ecg', 'clinical', 'clin_ecg', 'age_sex', 'clinical6')) + f" | {L(s,'ecg - clinical','delta')} | {L(s,'clin_ecg - ecg','delta')} | {L(s,'clinical - age_sex','delta')} |")
    t.append('| &emsp;AUPRC | | ' + ' | '.join(L(s, k, 'auroc', 'auprc') for k in ('ecg', 'clinical', 'clin_ecg', 'age_sex', 'clinical6')) + ' | | | |')
out['lvef_clinical_models'] = '\n'.join(t)
out['lvef_clinical_models_note'] = f"Clinical model minus the model with only age, sex, Hb, Cr, Na and AF/AFL: {L('test','clinical - clinical6','delta')} (MIMIC-Inpatient test set); HF-ECGNet-EF minus the latter: {L('test','ecg - clinical6','delta')}."
# ---- Clinical-model candidates and screening
c, s = pd.read_csv(f'{D}/clinical_candidates.csv'), pd.read_csv(f'{D}/clinical_screening.csv')
ab = {'lasso': 'L', 'elastic_net': 'E', 'boruta': 'B', 'xgb_shap': 'X', 'svm_rfe': 'S'}
def cell(v, e):
    r = s[(s.variable == v) & (s.endpoint == e)].iloc[0]
    k = ''.join(ab[k] for k in ab if r[k] == 1) or 'none'
    return k + ('†' if r.selected == 1 else ('‡' if r.in_model == 1 else ''))
t = ['| Variable | Unit | Missing, MIMIC-IV training set, % | LVEF <50% | 90-day death | 365-day death |', '|---|---|---|---|---|---|']
for g in ('Demographics', 'Comorbidity', 'Laboratory'):
    t.append(f'| **{g}** | | | | | |')
    for r in c[c.group == g].itertuples():
        u = r.unit if isinstance(r.unit, str) else ''
        cells = [cell(r.variable, e) for e in ('lvef', 'mortality_90d', 'mortality_365d')] if r.kept else ['not screened'] * 3
        t.append(f"| &emsp;{r.label} | {u} | {100*r.missing_mimic_lvef_train:.1f} | " + ' | '.join(cells) + ' |')
out['clinical_candidates'] = '\n'.join(t)
# ---- Machine diagnostic statement categories (Table S2)
prev = json.load(open(os.path.join(CFG.OUT, '3_ef', '25_comparators', 'summary.json')))['conventional_lvef']['statement_prevalence']
order = ['Sinus node rhythm', 'Supraventricular arrhythmia', 'Ventricular arrhythmia', 'Atrioventricular conduction', 'Intraventricular conduction', 'Axis and voltage',
         'Chamber hypertrophy or enlargement', 'ST segment and T wave', 'Myocardial infarction', 'Pacemaker']
t = ['| Category in the statement list | Statement group (one indicator each) | ECGs with the statement, % |', '|---|---|---|']
for cat in order:
    for k, (lab, cat_, _) in ST.CATEGORIES.items():
        if cat_ == cat: t.append(f"| {cat} | {lab} | {100*prev['flag_'+k]:.1f} |")
assert len(t) - 2 == len(ST.CATEGORIES)
out['machine_statement_categories'] = '\n'.join(t)
# ---- Mortality: EFFECT-HF variables plus screened variables
def M(task, s_, model, kind='auroc'):
    r = ms[(ms.task == task) & (ms.set == s_) & (ms.model == model) & (ms.kind == kind)].iloc[0]
    return ci(r.auroc, r.auroc_ci_low, r.auroc_ci_high) if kind == 'auroc' else dci(r.delta, r.delta_ci_low, r.delta_ci_high)
t = ['| Endpoint | Set | n | Clinical model | Clinical + ECG model | Increment | Clinical model with screened variables | With HF-ECGNet-Mort added | Increment | Screened − Clinical model |', '|---|---|---|---|---|---|---|---|---|---|']
for task, tl in (('mortality_90d', '90-day'), ('mortality_365d', '365-day')):
    for s_ in ('test', 'ed_fresh'):
        n = int(ms[(ms.task == task) & (ms.set == s_)].n.iloc[0])
        t.append(f"| {tl} | {SET[s_]} | {n:,} | {M(task,s_,'clin_clin_e')} | {M(task,s_,'fusion_v2')} | {M(task,s_,'fusion_v2 - clin_clin_e','delta')} | {M(task,s_,'clin_s')} | {M(task,s_,'fusion_s')} | {M(task,s_,'fusion_s - clin_s','delta')} | {M(task,s_,'clin_s - clin_clin_e','delta')} |")
out['mortality_screened_clinical'] = '\n'.join(t)
os.makedirs(os.path.join(CFG.OUT, 'tables'), exist_ok=True)
json.dump(out, open(os.path.join(CFG.OUT, 'tables', 'comparator_tables.json'), 'w'), ensure_ascii=False, indent=1)
for k, v in out.items(): print(f'--- {k}\n{v}\n')
