import unittest
from t_validation import (TRAIN_OFFSETS, S_COHORT, S_COHORT_HASH, training_seeds,
                          validate_training_offsets, validate_cohort)
from s_validation import digest
from main_alora_fdi_v68x import parser, main, KEYS, CONFIG_KEYS, METHOD_NAMES

class TestT(unittest.TestCase):
    def test_cohort(self):
        validate_cohort(S_COHORT)
        self.assertEqual(digest(S_COHORT), S_COHORT_HASH)
        with self.assertRaises(ValueError): validate_cohort(S_COHORT[::-1])
        with self.assertRaises(ValueError): validate_cohort(S_COHORT[:-1])
    def test_seeds(self):
        a,b,c = (training_seeds(262,offset) for offset in TRAIN_OFFSETS)
        self.assertEqual([x['train_seed'] for x in (a,b,c)],[262,100262,200262])
        self.assertEqual({x['t_history_seed'] for x in (a,b,c)},{700262})
        self.assertEqual([x['t_classifier_seed'] for x in (a,b,c)],[262,100262,200262])
        for offsets in ((),(0,0),(-1,), (10000001,)):
            with self.assertRaises(ValueError): validate_training_offsets(offsets)
    def test_protocol(self):
        self.assertEqual(parser().parse_args([]).train_seed_offsets,'0')
        self.assertIn('t_train_seed_offset',KEYS)
        self.assertIn('t_train_seed_offset',CONFIG_KEYS)
        self.assertEqual(len(METHOD_NAMES),3)
        for args in (['--train_seed_offsets','0,1'],['--epochs','1']):
            with self.assertRaisesRegex(ValueError,'congelado'): main(parser().parse_args(args))
