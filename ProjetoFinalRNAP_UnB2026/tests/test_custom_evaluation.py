import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from main_alora_fdi_v68x import (parser, validate_test_selection, configure_interactive, is_full_evaluation, make_datasets, S_COHORT, TRAIN_MAGNITUDES, DEFAULT_TEST_MAGNITUDES, eligible_meter_count, main)
from pipeline import load_meter
import numpy as np
import pandas as pd

class TestCustomEvaluation(unittest.TestCase):
    def setUp(self):
        from pipeline import read_approved_meter_ids
        from s_validation import DEVELOPMENT_IDS
        ids = tuple(sorted(set(read_approved_meter_ids(Path('smart_meters_aprovados.txt'))) - DEVELOPMENT_IDS))
        mock = patch('main_alora_fdi_v68x.available_meter_ids', return_value=ids)
        mock.start()
        self.addCleanup(mock.stop)

    def test_defaults_and_custom(self):
        a = parser().parse_args([])
        validate_test_selection(a)
        self.assertEqual(a.magnitudes, DEFAULT_TEST_MAGNITUDES)
        self.assertTrue(is_full_evaluation(a, S_COHORT))
        self.assertTrue(is_full_evaluation(parser().parse_args(["--magnitudes", TRAIN_MAGNITUDES]), S_COHORT))
        a = parser().parse_args(['--n_meters','5','--magnitudes','0.05,0.10','--attacked_counts','1,2'])
        validate_test_selection(a)
        self.assertFalse(is_full_evaluation(a, S_COHORT[:5]))
        validate_test_selection(parser().parse_args(['--n_meters','50']))
        self.assertEqual(eligible_meter_count(parser().parse_args([])), 2428)
        for opts in (['--n_meters','2429'], ['--n_meters','0'], ['--magnitudes','5'], ['--magnitudes','nan'], ['--magnitudes','0.02,0.02'], ['--attacked_counts','4']):
            with self.assertRaises(ValueError): validate_test_selection(parser().parse_args(opts))
    def test_interactive(self):
        a=parser().parse_args(['--interactive'])
        with patch('builtins.input',side_effect=['5','5 10','1,2']): configure_interactive(a)
        self.assertEqual((a.n_meters,a.magnitudes,a.attacked_counts),(5,'0.05,0.1','1,2'))
        b=parser().parse_args(['--interactive'])
        with patch('builtins.input',side_effect=['','','']): configure_interactive(b)
        self.assertEqual(b.magnitudes, DEFAULT_TEST_MAGNITUDES)
        self.assertTrue(is_full_evaluation(b,S_COHORT))
    def test_interactive_additional_magnitudes(self):
        a = parser().parse_args(["--interactive"])
        with patch("builtins.input", side_effect=["20", "2 5 10 15 20", "1,2,3"]):
            configure_interactive(a)
        self.assertEqual([float(x) for x in a.magnitudes.split(",")], [.02,.05,.10,.15,.20])
        self.assertEqual(TRAIN_MAGNITUDES, "0.02,0.05,0.10,0.20")
        self.assertFalse(is_full_evaluation(a, S_COHORT))

    def test_magnitude_limit_cli(self):
        self.assertEqual(DEFAULT_TEST_MAGNITUDES, "0.02,0.05,0.10,0.20")
        for value in ("0.001", "0.15", "0.20", "0.02,0.20"):
            validate_test_selection(parser().parse_args(["--magnitudes", value]))
        for value in ("0", "-0.01", "0.200001", "0.30", "0.40", "0.50", "0.02,0.30", "1"):
            for quick in ([], ["--quick"]):
                a = parser().parse_args(["--magnitudes", value, *quick])
                with self.assertRaisesRegex(ValueError, r"20%"):
                    main(a)

    def test_magnitude_limit_interactive(self):
        a = parser().parse_args(["--interactive"])
        with patch("builtins.input", side_effect=["5", "30", "2,50", "20.01", "15,20", "1,2,3"]) as ask:
            configure_interactive(a)
        self.assertEqual(a.n_meters, 5)
        self.assertEqual(a.magnitudes, "0.15,0.2")
        self.assertEqual(a.attacked_counts, "1,2,3")
        prompts = [c.args[0] for c in ask.call_args_list]
        self.assertEqual(len(prompts), 6)
        self.assertTrue(all(p.startswith("Magnitudes") for p in prompts[1:5]))
        self.assertTrue(all("até 20" in p for p in prompts[1:5]))

    def test_interactive_retries_only_current_field(self):
        a = parser().parse_args(['--interactive'])
        responses = ['0','2429','5.5','abc','5',
                     '0','101','2%','2,,5','5,5','NaN','2.5, 5 10',
                     '(1,2,3)','4','1,1','1,,2','1.5','1, 2, 3']
        with patch('builtins.input', side_effect=responses) as ask, patch('builtins.print') as out:
            configure_interactive(a)
        prompts = [c.args[0] for c in ask.call_args_list]
        self.assertEqual(len(prompts), len(responses))
        self.assertTrue(all(p.startswith('Quantidade') for p in prompts[:5]))
        self.assertTrue(all(p.startswith('Magnitudes') for p in prompts[5:12]))
        self.assertTrue(all(p.startswith('Grandezas') for p in prompts[12:]))
        self.assertEqual((a.n_meters,a.magnitudes,a.attacked_counts),(5,'0.025,0.05,0.1','1,2,3'))
        self.assertEqual(sum('Entrada inválida:' in c.args[0] for c in out.call_args_list),15)
        self.assertEqual(out.call_args_list[-1].args[0], 'Configuração validada.')

    def test_interactive_screenshot_regression(self):
        a = parser().parse_args(['--interactive'])
        with patch('builtins.input', side_effect=['5','2 5 10 20','(1,2,3)','1,2,3']) as ask:
            configure_interactive(a)
        self.assertEqual(a.n_meters,5)
        self.assertEqual(a.magnitudes,'0.02,0.05,0.1,0.2')
        self.assertEqual(a.attacked_counts,'1,2,3')
        self.assertEqual(ask.call_args_list[2].args[0],ask.call_args_list[3].args[0])

    def test_interactive_defaults_after_error(self):
        a = parser().parse_args(['--interactive'])
        with patch('builtins.input', side_effect=['-1','','100.1','','1,4','']) as ask:
            configure_interactive(a)
        self.assertEqual(a.magnitudes, DEFAULT_TEST_MAGNITUDES)
        self.assertTrue(is_full_evaluation(a,S_COHORT))
        for i in (0,2,4):
            self.assertEqual(ask.call_args_list[i].args[0],ask.call_args_list[i+1].args[0])

    def test_interactive_invalid_cli_defaults(self):
        a = parser().parse_args(['--interactive','--n_meters','0','--magnitudes','bad','--attacked_counts','9'])
        with patch('builtins.input', side_effect=['','50','','2.5','','3']):
            configure_interactive(a)
        self.assertEqual((a.n_meters,a.magnitudes,a.attacked_counts),(50,'0.025','3'))

    def test_expanded_selection_preserves_prefix(self):
        from s_validation import select_cohort, DEVELOPMENT_IDS, digest
        from t_validation import S_COHORT_HASH
        from pipeline import read_approved_meter_ids
        approved = Path(__file__).resolve().parents[1] / 'smart_meters_aprovados.txt'
        ids = read_approved_meter_ids(approved)
        self.assertEqual(len(ids), 2439)
        with TemporaryDirectory() as d:
            root = Path(d)
            # Cabeçalhos sintéticos suficientes para validar a seleção, sem treinar.
            for mid in ids:
                (root / f'{mid}.csv').write_text('timestamp_utc;kWh_to_installation;kvarh_to_installation;kvarh_to_grid\n', encoding='utf-8')
            base = select_cohort(root, approved, 20)
            expanded = select_cohort(root, approved, 50)
            self.assertEqual(base.selected, S_COHORT)
            self.assertEqual(digest(base.selected), S_COHORT_HASH)
            self.assertEqual(expanded.selected[:20], S_COHORT)
            self.assertEqual(len(set(expanded.selected)), 50)
            self.assertFalse(set(expanded.selected) & DEVELOPMENT_IDS)
            a = parser().parse_args(['--n_meters','50','--approved_meters_file',str(approved),'--data_dir',str(root),'--output_dir',str(root/'out')])
            self.assertFalse(is_full_evaluation(a, expanded.selected))
            # Chega à carga do primeiro medidor sem o antigo bloqueio de 20.
            with patch('main_alora_fdi_v68x.load_meter', side_effect=RuntimeError('selection_passed')):
                with self.assertRaisesRegex(RuntimeError, 'selection_passed'):
                    main(a)
            self.assertEqual(a.cohort_ids, expanded.selected)
            self.assertEqual(a.cohort_metadata['u_protocol'], 'custom_test_q3_optimized')
            self.assertEqual(a.epochs, 20)
    def test_interactive_expanded(self):
        a=parser().parse_args(['--interactive'])
        with patch('builtins.input',side_effect=['50','5 10','1,2']): configure_interactive(a)
        self.assertEqual(a.n_meters,50)
    def test_training_and_calibration_fixed(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'999001.csv'
            rng=np.random.default_rng(11)
            f=pd.DataFrame({'timestamp_utc':pd.date_range('2024-01-01',periods=8000,freq='15min',tz='UTC'), 'kWh_to_installation':rng.uniform(.1,2,8000),'kvarh_to_installation':rng.uniform(.1,1,8000),'kvarh_to_grid':rng.uniform(.1,.5,8000)})
            f.to_csv(p,sep=';',index=False)
            meter=load_meter(p)
            a=parser().parse_args([]); b=parser().parse_args(['--magnitudes','0.05','--attacked_counts','1'])
            x=make_datasets(a,meter,16); y=make_datasets(b,meter,16)
            self.assertEqual(x[0],y[0]); np.testing.assert_array_equal(x[-1],y[-1])
