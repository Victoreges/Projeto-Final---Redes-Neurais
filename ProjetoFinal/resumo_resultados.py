"""Resumo legível da avaliação V6.8X, calculado a partir dos CSVs gerados."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METHODS = {
    'G1_equal_ensemble': 'G1',
    'P1_regime_detector': 'P1',
    'Q3_post_weighted_calibrated_detector': 'Q3',
}
Q3 = 'Q3_post_weighted_calibrated_detector'
POLICIES = {'original': 'Ataques originais', 'nonnegative': 'Ataques não negativos'}
CHANNELS = {
    'kWh_to_installation': 'Energia ativa consumida',
    'kvarh_to_installation': 'Energia reativa consumida',
    'kvarh_to_grid': 'Energia reativa injetada',
}
DETECTION = {
    'f1': 'F1', 'precision': 'Precisão', 'recall': 'Recall', 'pr_auc': 'PR-AUC',
    'false_positive_rate': 'FPR', 'post_attack_false_positive_rate': 'FPR pós',
}
KEYS = ['meter_id', 'window_size_total', 'lambda_reg', 'weight_config',
        'history_corruption_rate', 't_train_seed_offset', 'attack_type', 'magnitude',
        'n_attacked', 'r_attack_policy', 'r_seed_offset']


def percent(value):
    return 'N/D' if pd.isna(value) else f'{100*value:.2f}%'


def number(value, digits=3):
    return 'N/D' if pd.isna(value) else f'{value:.{digits}f}'


def summary_tables(det, loc, per_var, cost):
    """Somente agregação descritiva; não modifica os dados nem os modelos."""
    tables = {}
    for policy, title in POLICIES.items():
        d = det[det.r_attack_policy == policy]
        l = loc[loc.r_attack_policy == policy]
        if d.empty:
            continue
        averages = d.groupby('method')[list(DETECTION)].mean()
        averages['gated_macro_f1'] = l.groupby('localization_method').gated_macro_f1.mean()
        averages = averages.reindex([m for m in METHODS if m in averages.index])
        table = averages.rename(index=METHODS, columns={**DETECTION, 'gated_macro_f1': 'F1 loc.'})
        tables[title + ' — médias por cenário (%)'] = table.apply(lambda c: c.map(percent))
    # Detalhamento da arquitetura principal, sem misturar políticas de ataque.
    policy = 'nonnegative' if 'nonnegative' in set(det.r_attack_policy) else 'original'
    d = det[(det.method == Q3) & (det.r_attack_policy == policy)]
    v = per_var[(per_var.localization_method == Q3) & (per_var.r_attack_policy == policy)]
    if not d.empty:
        mag = d.groupby('magnitude')[['f1', 'recall']].mean().rename(columns={'f1':'F1','recall':'Recall'})
        mag.index = [f'{100*m:g}%' for m in mag.index]
        tables[f'Q3 — magnitude ({POLICIES[policy]})'] = mag.apply(lambda c: c.map(percent))
    if not v.empty:
        channels = v.groupby('feature').gated_f1.mean().reindex(list(CHANNELS)).rename(index=CHANNELS)
        tables[f'Q3 — identificação individual ({POLICIES[policy]})'] = channels.map(percent).to_frame('F1')
    # Comparação pareada dentro da mesma execução, uma janela por vez.
    lat = cost[(cost.w_batch_windows == 1) & cost.stage.isin([
        'legacy_end_to_end_prepared_windows', 'end_to_end_prepared_windows'])]
    if not lat.empty:
        key = ['meter_id','lambda_reg','history_corruption_rate','window_size_total','t_train_seed_offset','method']
        paired = lat.pivot(index=key, columns='stage', values='w_latency_mean_ms').dropna()
        if not paired.empty:
            averages = paired.groupby('method')[['legacy_end_to_end_prepared_windows','end_to_end_prepared_windows']].mean()
            averages = averages.reindex([m for m in METHODS if m in averages.index])
            old, new = averages.iloc[:,0], averages.iloc[:,1]
            tables['Latência média por janela — mesma execução'] = pd.DataFrame({
                'Anterior (ms)': old.map(number), 'Otimizada (ms)': new.map(number),
                'Redução': (1-new/old).map(percent),
            }).rename(index=METHODS)
    inv = cost[cost.stage == 'inventory']
    if not inv.empty:
        size = inv.groupby('method')[['w_total_trainable_parameters','w_total_numeric_payload_bytes']].mean()
        size = size.reindex([m for m in METHODS if m in size.index])
        tables['Complexidade média por medidor'] = pd.DataFrame({
            'Parâmetros': size.w_total_trainable_parameters.map(lambda v:number(v,0)),
            'Carga numérica (MB)': (size.w_total_numeric_payload_bytes/1e6).map(lambda v:number(v,2)),
        }).rename(index=METHODS)
    return tables


# Rótulos explícitos para a apresentação; summary_tables permanece inalterada.
METRIC_LABELS = {
    'F1': 'F1-score de detecção',
    'Precisão': 'Precisão',
    'Recall': 'Recall (sensibilidade)',
    'PR-AUC': 'Área sob curva precisão-recall',
    'FPR': 'Taxa de falsos positivos',
    'FPR pós': 'Falsos positivos pós-ataque',
    'F1 loc.': 'Macro-F1 de identificação',
}
METHOD_LABELS = {'G1': 'G1 (referência)', 'P1': 'P1', 'Q3': 'Q3 (proposta)'}


def display_value(value):
    """Localiza separadores apenas na saída, sem alterar os CSVs."""
    return str(value).replace('.', ',')


def print_table(headers, rows):
    """Tabela de texto com cabeçalhos únicos, sem nomes de índices do pandas."""
    rows = [[str(cell) for cell in row] for row in rows]
    headers = [str(h) for h in headers]
    widths = [max(len(h), *(len(row[i]) for row in rows)) if rows else len(h)
              for i, h in enumerate(headers)]
    def line(row):
        return '  '.join(cell.ljust(w) if i == 0 else cell.rjust(w)
                         for i, (cell, w) in enumerate(zip(row, widths))).rstrip()
    print(line(headers))
    print('  '.join('-' * w for w in widths))
    for row in rows:
        print(line(row))


def section(title):
    print('\n' + '-' * 78)
    print(title)
    print('-' * 78)


def print_summary(det, loc, per_var, cost, *, quick=False, timing=None, output_dir=None):
    tables = summary_tables(det, loc, per_var, cost)
    print('\n' + '=' * 78)
    print('ALoRa-FDI V6.8X | RESULTADOS DA AVALIAÇÃO')
    print('=' * 78)
    if quick:
        print('Modo rápido: teste de funcionamento, não reproduz o artigo.')
    elif 'u_protocol' in det and det.u_protocol.eq('custom_test_q3_optimized').any():
        print('Avaliação personalizada: não equivale ao experimento original do artigo.')
    else:
        print('Avaliação experimental (consulte a configuração abaixo).')
    print(f'Medidores avaliados: {det.meter_id.nunique()}')
    print('Magnitudes de teste: ' + ', '.join(display_value(f'{100*m:g}%') for m in sorted(det.magnitude.unique())))
    print('Grandezas atacadas simultaneamente: ' + ', '.join(str(k) for k in sorted(det.n_attacked.unique())))
    print(f'Cenários distintos: {len(det[KEYS].drop_duplicates()):,}'.replace(',', '.'))
    print(f'Avaliações de detecção (todos os métodos): {len(det):,}'.replace(',', '.'))
    print('G1: ensemble de referência.')
    print('P1: detector com atributos de regime de consumo e especialistas locais.')
    print('Q3: proposta final; ponderação e calibração específicas do pós-ataque.')
    primary = 'nonnegative' if 'nonnegative' in set(det.r_attack_policy) else 'original'
    primary_title = POLICIES[primary]
    primary_table = tables.get(primary_title + ' — médias por cenário (%)')
    if primary_table is not None and 'Q3' in primary_table.index:
        row = primary_table.loc['Q3']
        section(f'1. DESTAQUES DA Q3 | {primary_title}')
        for label, metric in [('Detecção (F1-score)', 'F1'),
                              ('Identificação (macro-F1)', 'F1 loc.'),
                              ('Precisão', 'Precisão'),
                              ('Recall (sensibilidade)', 'Recall'),
                              ('Taxa de falsos positivos', 'FPR')]:
            print(f"  {label:<32}: {display_value(row[metric])}")
        lat = tables.get('Latência média por janela — mesma execução')
        if lat is not None and 'Q3' in lat.index:
            print(f"  {'Latência otimizada por janela':<32}: {display_value(lat.loc['Q3', 'Otimizada (ms)'])} ms")
        # Diferenças calculadas sobre os valores numéricos, antes do arredondamento.
        means = det[det.r_attack_policy == primary].groupby('method')[['f1','false_positive_rate']].mean()
        ref = 'G1_equal_ensemble'
        if Q3 in means.index and ref in means.index:
            delta = 100 * (means.loc[Q3] - means.loc[ref])
            print('  Q3 em relação à G1: F1 ' + display_value(f"{delta['f1']:+.2f}")
                  + ' p.p. | falsos positivos ' + display_value(f"{delta['false_positive_rate']:+.2f}") + ' p.p.')
    section('2. COMPARAÇÃO ENTRE OS MÉTODOS')
    print('Médias aritméticas por cenário (%).')
    for policy in dict.fromkeys([primary, *POLICIES]):
        title = POLICIES[policy]
        table = tables.get(title + ' — médias por cenário (%)')
        if table is None:
            continue
        print('\n' + title + (' (sem valores adulterados negativos)' if policy == 'nonnegative' else ' (sem essa restrição)'))
        print_table(['Métrica', *[METHOD_LABELS.get(m, m) for m in table.index]],
                    [[METRIC_LABELS.get(metric, metric), *[display_value(v) for v in table[metric]]]
                     for metric in table.columns])
    section(f'3. Q3 | DESEMPENHO POR INTENSIDADE — {primary_title}')
    d = det[(det.method == Q3) & (det.r_attack_policy == primary)]
    l = loc[(loc.localization_method == Q3) & (loc.r_attack_policy == primary)]
    if not d.empty:
        mag = d.groupby('magnitude')[['f1','recall','post_attack_false_positive_rate']].mean()
        if 'magnitude' in l.columns:
            mag['loc'] = l.groupby('magnitude').gated_macro_f1.mean()
        else:
            mag['loc'] = float('nan')
        print_table(['Ataque', 'F1 det.', 'Recall', 'Macro-F1 ident.', 'FPR pós-ataque'],
                    [[display_value(f'{100*m:g}%'), *[display_value(percent(v)) for v in row]]
                     for m, row in mag[['f1','recall','loc','post_attack_false_positive_rate']].iterrows()])
    else:
        print('N/D')
    section(f'4. Q3 | IDENTIFICAÇÃO POR GRANDEZA — {primary_title}')
    table = tables.get(f'Q3 — identificação individual ({primary_title})')
    if table is not None:
        print_table(['Grandeza monitorada', 'F1-score'], [[name, display_value(row['F1'])] for name, row in table.iterrows()])
    else:
        print('N/D')
    section('5. CUSTO COMPUTACIONAL | ANTES E DEPOIS DA OTIMIZAÇÃO')
    lat = tables.get('Latência média por janela — mesma execução')
    if lat is not None:
        print('Latência média por janela individual (mesma execução):')
        print_table(['Método', 'Anterior (ms)', 'Otimizada (ms)', 'Redução (%)'],
                    [[METHOD_LABELS.get(m, m), *[display_value(v) for v in row]] for m, row in lat.iterrows()])
    inv = tables.get('Complexidade média por medidor')
    if inv is not None:
        print('\nComplexidade média por medidor:')
        print_table(['Método', 'Parâmetros', 'Carga numérica (MB)'],
                    [[METHOD_LABELS.get(m, m), f"{int(float(row['Parâmetros'])):,}".replace(',', '.') if row['Parâmetros'] != 'N/D' else 'N/D',
                      display_value(row['Carga numérica (MB)'])] for m, row in inv.iterrows()])
    print('\nLatência: janela preparada; não inclui transmissão nem leitura dos CSVs.')
    print('Carga numérica: estimativa, não tamanho total do arquivo serializado.')
    print('Macro-F1 de identificação: média dos F1 dos três canais após o alarme global.')
    print('FPR pós-ataque: falsos alarmes nos alvos normais imediatamente após ataque.')
    print('p.p. = pontos percentuais | N/D = não disponível.')
    if timing is not None or output_dir is not None:
        section('6. TEMPO DE EXECUÇÃO E ARQUIVOS')
        if timing is not None:
            for label, value in timing.items():
                print(f'{label}: {value}')
        if output_dir is not None:
            print(f'Resultados (5 CSVs): {Path(output_dir).resolve()}')
    print('=' * 78, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', default='resultados_alora_fdi_v68x')
    args = parser.parse_args()
    path = Path(args.output_dir)
    det, loc, per_var, cost = (pd.read_csv(path / name, low_memory=False) for name in (
        'metrics_by_scenario.csv', 'metrics_localizacao.csv',
        'metrics_localizacao_por_variavel.csv', 'computational_cost.csv'))
    quick = 'u_protocol' in det and det.u_protocol.eq('quick_smoke').any()
    times = {}
    timing_path = path / 'training_times.csv'
    if timing_path.is_file():
        frame = pd.read_csv(timing_path, low_memory=False)
        for method, label in [('sum_of_measured_fits', 'Tempo acumulado dos ajustes'),
                              ('end_to_end_before_timing_export', 'Tempo registrado até a exportação')]:
            rows = frame[(frame.stage == 'run') & (frame.method == method)]
            if not rows.empty:
                times[label] = rows.iloc[-1]['elapsed_time']
    print_summary(det, loc, per_var, cost, quick=quick, timing=times or None, output_dir=path)


if __name__ == '__main__':
    main()
