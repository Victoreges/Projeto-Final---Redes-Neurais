import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from s_validation import select_cohort, DEVELOPMENT_IDS
from main_alora_fdi_v68x import parser, METHOD_NAMES, main

class TestS(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.approved=self.root/'approved.txt'
        self.ids=[str(900000+i) for i in range(25)]
        self.write(self.ids+sorted(DEVELOPMENT_IDS))
    def write(self, ids):
        self.approved.write_text('\n'.join(ids), encoding='utf-8')
        for mid in ids:
            (self.root/f'{mid}.csv').write_text('timestamp_utc;kWh_to_installation;kvarh_to_installation;kvarh_to_grid\n', encoding='utf-8')
    def test_reproducible_independent(self):
        a=select_cohort(self.root,self.approved,20)
        self.write(list(reversed(self.ids+sorted(DEVELOPMENT_IDS))))
        b=select_cohort(self.root,self.approved,20)
        self.assertEqual(a.selected,b.selected)
        self.assertEqual(a.metadata(),b.metadata())
        self.assertEqual(len(set(a.selected)),20)
        self.assertFalse(set(a.selected)&DEVELOPMENT_IDS)
    def test_extra_exclusions(self):
        a=select_cohort(self.root,self.approved,20)
        b=select_cohort(self.root,self.approved,20,extra_excluded=[a.selected[0]])
        self.assertNotIn(a.selected[0],b.selected)
        self.assertNotEqual(a.metadata()['s_cohort_sha256'],b.metadata()['s_cohort_sha256'])
    def test_insufficient_and_manual(self):
        with self.assertRaises(ValueError): select_cohort(self.root,self.approved,26)
        with self.assertRaises(ValueError): select_cohort(self.root,self.approved,1,['100003'])
        with self.assertRaises(ValueError): select_cohort(self.root,self.approved,1,['123456'])
        with self.assertRaises(ValueError): select_cohort(self.root,self.approved,2,[self.ids[0]]*2)
        a=select_cohort(self.root,self.approved,2,self.ids[:2])
        self.assertEqual(a.selected,tuple(self.ids[:2]))
    def test_missing_selected_no_replacement(self):
        a=select_cohort(self.root,self.approved,20)
        a.paths[0].unlink()
        with self.assertRaises(FileNotFoundError): select_cohort(self.root,self.approved,20)
    def test_protocol(self):
        self.assertEqual(parser().parse_args([]).n_meters,20)
        self.assertEqual(len(METHOD_NAMES),3)
        with self.assertRaisesRegex(ValueError,'congelado'):
            main(parser().parse_args(['--lambda_regs','0.1']))

if __name__=='__main__': unittest.main()
