import unittest
from training_timing import FitTimer
class TimingTests(unittest.TestCase):
    def test_count_and_return(self):
        rows=[]; timer=FitTimer(rows,{'meter_id':'test'},'cpu'); start=timer.start()
        self.assertEqual(timer.measure('stage','model',lambda x:x+1,2),3)
        timer.finish_config(start,0)
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]['elapsed_seconds'],rows[1]['elapsed_seconds'])
        self.assertGreaterEqual(rows[2]['elapsed_seconds'],rows[0]['elapsed_seconds'])
        self.assertEqual(rows[1]['n_fit_calls'],1)
