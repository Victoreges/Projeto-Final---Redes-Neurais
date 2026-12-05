import unittest
import io
from contextlib import redirect_stdout
import pandas as pd
from resumo_resultados import summary_tables, print_summary, KEYS, Q3


class TestResumoResultados(unittest.TestCase):
    def test_policy_separation_and_paired_latency(self):
        det = pd.DataFrame([
            dict(method=Q3, r_attack_policy=policy, magnitude=.02, f1=f1,
                 precision=.7, recall=.5, pr_auc=.6, false_positive_rate=.02,
                 post_attack_false_positive_rate=.04)
            for policy, f1 in [('original', .8), ('nonnegative', .4)]])
        loc = pd.DataFrame([dict(localization_method=Q3, r_attack_policy=p,
                                 gated_macro_f1=x) for p,x in [('original', .6), ('nonnegative', .3)]])
        var = pd.DataFrame([dict(localization_method=Q3,r_attack_policy='nonnegative',feature='kWh_to_installation',gated_f1=.2)])
        meta = dict(meter_id='1',lambda_reg=.025,history_corruption_rate=.3,window_size_total=16,t_train_seed_offset=0,method=Q3)
        cost = pd.DataFrame([{**meta,'stage':stage,'w_batch_windows':1,'w_latency_mean_ms':ms}
                             for stage,ms in [('legacy_end_to_end_prepared_windows',10.),('end_to_end_prepared_windows',6.)]])
        tables=summary_tables(det,loc,var,cost)
        self.assertEqual(tables['Ataques originais — médias por cenário (%)'].loc['Q3','F1'],'80.00%')
        self.assertEqual(tables['Ataques não negativos — médias por cenário (%)'].loc['Q3','F1 loc.'],'30.00%')
        self.assertEqual(tables['Latência média por janela — mesma execução'].loc['Q3','Redução'],'40.00%')
        self.assertEqual(tables['Q3 — identificação individual (Ataques não negativos)'].loc['Energia reativa injetada','F1'],'N/D')

    def test_rendered_report_custom_magnitudes_and_policy(self):
        ref = 'G1_equal_ensemble'
        meta = dict(meter_id='1', window_size_total=16, lambda_reg=.025,
                    weight_config='equal', history_corruption_rate=.3,
                    t_train_seed_offset=0, attack_type='relative', n_attacked=1,
                    r_attack_policy='nonnegative', r_seed_offset=0,
                    u_protocol='custom_test_q3_optimized')
        det = pd.DataFrame([{**meta,'method':method,'magnitude':m,'f1':f1,
                             'precision':.7,'recall':.5,'pr_auc':.6,
                             'false_positive_rate':fpr,'post_attack_false_positive_rate':.04}
                            for m in [.02,.30,.40,.50] for method,f1,fpr in [(ref,.4,.04),(Q3,.5,.02)]])
        loc = pd.DataFrame([{**{key:r[key] for key in KEYS},'localization_method':r['method'],
                             'gated_macro_f1':.3} for _,r in det.iterrows()])
        var = pd.DataFrame([dict(localization_method=Q3,r_attack_policy='nonnegative',
                                 feature='kWh_to_installation',gated_f1=.2)])
        cmeta = {**meta,'method':Q3,'w_batch_windows':1}
        cost = pd.DataFrame([{**cmeta,'stage':stage,'w_latency_mean_ms':ms}
                             for stage,ms in [('legacy_end_to_end_prepared_windows',10.),('end_to_end_prepared_windows',6.)]])
        before = det.copy(deep=True)
        out = io.StringIO()
        with redirect_stdout(out):
            print_summary(det,loc,var,cost,timing={'Tempo acumulado dos ajustes':'1 min : 00 seg'},output_dir='resultados')
        report = out.getvalue()
        for fragment in ['Avaliação personalizada','Magnitudes de teste: 2%, 30%, 40%, 50%',
                         'Cenários distintos: 4','Avaliações de detecção (todos os métodos): 8',
                         '50,00%', 'F1 +10,00 p.p. | falsos positivos -2,00 p.p.',
                         '30,00%', '6,000 ms','40,00%', 'N/D', 'Tempo acumulado dos ajustes: 1 min : 00 seg']:
            self.assertIn(fragment,report)
        self.assertNotIn('Ataques originais (sem essa restrição)',report)
        self.assertNotIn('method ',report)
        self.assertNotIn('feature ',report)
        pd.testing.assert_frame_equal(det,before)
