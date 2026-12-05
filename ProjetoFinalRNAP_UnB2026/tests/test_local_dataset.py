import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from main_alora_fdi_v68x import parser, configure_interactive, available_meter_ids, main, is_full_evaluation
from s_validation import select_cohort, DEVELOPMENT_IDS, digest
from t_validation import S_COHORT, S_COHORT_HASH
from pipeline import read_approved_meter_ids
from hashlib import sha256

class TestLocalDataset(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.approved = Path(__file__).resolve().parents[1] / 'smart_meters_aprovados.txt'
        self.ranked = sorted(set(read_approved_meter_ids(self.approved)) - DEVELOPMENT_IDS,
                             key=lambda m: (sha256(f'20261202:{m}'.encode()).hexdigest(), m))
    def files(self, ids):
        for mid in ids:
            (self.root/f'{mid}.csv').write_text('timestamp_utc;kWh_to_installation;kvarh_to_installation;kvarh_to_grid\n')
    def args(self, *opts):
        return parser().parse_args(['--data_dir',str(self.root),'--approved_meters_file',str(self.approved),'--output_dir',str(self.root/'out'),*opts])
    def test_100_and_historical_hash(self):
        self.files(self.ranked[:100]); self.files(['100003','999999'])
        self.assertEqual(len(available_meter_ids(self.args())),100)
        c=select_cohort(self.root,self.approved,20,available_only=True)
        self.assertEqual(c.selected,S_COHORT); self.assertEqual(digest(c.selected),S_COHORT_HASH)
        self.assertTrue(is_full_evaluation(self.args(),c.selected))
        a=self.args('--interactive')
        with patch('builtins.input',side_effect=['101','100','','']) as ask: configure_interactive(a)
        self.assertEqual(a.n_meters,100); self.assertIn('1 a 100',ask.call_args_list[0].args[0])
    def test_full_dataset(self):
        self.files(self.ranked)
        self.assertEqual(len(available_meter_ids(self.args())),2428)
        self.assertEqual(select_cohort(self.root,self.approved,20,available_only=True).selected,S_COHORT)
    def test_missing_original_custom(self):
        self.files(self.ranked[1:25]); a=self.args()
        with patch('main_alora_fdi_v68x.load_meter',side_effect=RuntimeError('selection_passed')):
            with self.assertRaisesRegex(RuntimeError,'selection_passed'): main(a)
        self.assertEqual(a.cohort_ids,tuple(self.ranked[1:21]))
        self.assertEqual(a.cohort_metadata['u_protocol'],'custom_test_q3_optimized')
    def test_small_folder_and_excess(self):
        self.files(self.ranked[:3]); a=self.args('--interactive')
        with patch('builtins.input',side_effect=['','','']): configure_interactive(a)
        self.assertEqual(a.n_meters,3)
        with self.assertRaisesRegex(ValueError,'apenas 3'): main(self.args('--n_meters','4'))
    def test_empty_and_absent(self):
        with self.assertRaisesRegex(ValueError,'Nenhum CSV'): configure_interactive(self.args('--interactive'))
        with self.assertRaises(FileNotFoundError): available_meter_ids(self.args('--data_dir',str(self.root/'missing')))
