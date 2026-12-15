import unittest
from unittest.mock import patch

from rdkit import Chem

from analysis import docking


class SminaTests(unittest.TestCase):
    @patch('analysis.docking.subprocess.run')
    @patch('analysis.docking.shutil.which', side_effect=[None, '/bin/smina'])
    def test_batch_ranking(self, which, run):
        run.return_value.returncode = 0
        run.return_value.stdout = 'Affinity: -6.0 (kcal/mol)\nAffinity: -8.5 (kcal/mol)\n'
        molecules = [Chem.MolFromSmiles(smiles) for smiles in ['CC', 'CCC']]
        scores = docking.smina_objective(molecules, 'a b.pdbqt')
        self.assertEqual(scores, [6.0, 8.5])
        run.assert_called_once()
        command = run.call_args[0][0]
        self.assertEqual(command[0], '/bin/smina')
        self.assertEqual(command[-3:], ['-r', 'a b.pdbqt', '--score_only'])

    @patch('analysis.docking.smina_score')
    def test_invalid_batch(self, score):
        for result in [[], [-7], [-6, float('nan')]]:
            score.return_value = result
            with self.assertRaises(ValueError):
                docking.smina_objective([None, None], 'r.pdbqt')

    @patch('analysis.docking.shutil.which', return_value=None)
    def test_missing_binary(self, which):
        with self.assertRaises(FileNotFoundError):
            docking.calculate_smina_score('r', 'l')

    @patch('analysis.docking.shutil.which', return_value='/bin/smina.static')
    @patch('analysis.docking.subprocess.run')
    def test_failed_process(self, run, which):
        run.return_value.returncode = 1
        run.return_value.stderr = 'invalid receptor'
        with self.assertRaisesRegex(RuntimeError, 'invalid receptor'):
            docking.calculate_smina_score('r', 'l')
        self.assertEqual(run.call_args[0][0][0], '/bin/smina.static')
