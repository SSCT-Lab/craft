import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from xamt_adapter import plan_bindings,render_target,UnsupportedAdaptation
from xamt_docs import infer_type,parse_parameters
from xamt_validation import validate_pair
from xamt_oracles import compare_outputs
from run_experiment import assert_authorized

class AdapterProtocolTests(unittest.TestCase):
    def test_explicit_semantic_control_is_not_dropped(self):
        ref={'parameters':[{'name':'input','required':True}],'kind':'function'}
        with self.assertRaisesRegex(UnsupportedAdaptation,'unrepresented_source_parameters'):
            plan_bindings({'x':2,'axis':0},ref,{'input':'x'})
    def test_alias_and_dtype_bindings(self):
        ref={'parameters':[{'name':'input'},{'name':'dim'},{'name':'dtype','required':False}],'kind':'function'}
        result=plan_bindings({'x':2,'axis':0,'dtype':'int64'},ref,{'input':'x','dim':'axis'})
        self.assertEqual(result,{'input':2,'dim':0,'dtype':'int64'})
    def test_scalar_prose_does_not_become_tensor(self):
        self.assertEqual(infer_type('dim','int',description='dimension of input tensor'),'int')
        self.assertEqual(infer_type('stable',description='the input tensor ordering'),'bool')
    def test_variadic_and_empty_signatures(self):
        values=parse_parameters({'api':'torch.fake','signature':'(x, *args, **kwargs)','doc':''})
        self.assertEqual([x['kind'] for x in values[0]][-2:],['VAR_POSITIONAL','VAR_KEYWORD'])
        self.assertEqual(parse_parameters({'api':'torch.nn.Sigmoid','signature':'()','doc':''}),[[]])
    def test_canonical_positionals_and_optional_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'frozen.json';p.write_text(json.dumps({'x':1,'shape':[3,3]}))
            case={'frozen_case_path':str(p),'inputs_path':'unused.npz'}
            reference={'name':'torch.broadcast_to','parameters':[{'name':'input'},{'name':'shape'}]}
            code=render_target(case,reference,{'input':'x','shape':'shape'})
            self.assertIn("positional_names = ['input', 'shape']",code)
            reference={'name':'torch.fake','parameters':[{'name':'input'},{'name':'optional','required':False},{'name':'shape','required':False}]}
            code=render_target(case,reference,{'input':'x','shape':'shape'})
            self.assertIn("positional_names = ['input']",code)
    def test_documented_optional_output_buffer(self):
        from xamt_matching import CONTROL_PARAMETERS_2025
        self.assertIn('out',CONTROL_PARAMETERS_2025)
        variants=parse_parameters({'api':'torch.abs','signature':'(input: Tensor, *, out: Optional[Tensor])',
            'doc':'Args:\n input (Tensor): the input tensor\n out (Tensor, optional): the output tensor'})
        self.assertFalse(variants[0][1]['required'])
    def test_ten_trial_validation_strict_threshold(self):
        report=validate_pair(lambda x:x,lambda x:x,lambda i:np.array([i]),count=10)
        self.assertTrue(report['passed']); self.assertEqual(len(report['trials']),10)
        self.assertFalse(validate_pair(lambda x:x,lambda x:x+.001,lambda _:np.array([0.]))['passed'])
    def test_oracles_not_execution_success(self):
        self.assertEqual(compare_outputs([np.array([0.]),np.array([1.])])['kind'],'inconsistency')
        self.assertEqual(compare_outputs([np.array([np.nan]),np.array([0.])])['kind'],'nan_discrepancy')
        self.assertEqual(compare_outputs([{'a':[1.]},{'b':[1.]}])['kind'],'structural_discrepancy')
        self.assertEqual(compare_outputs([np.array([1.])],errors={'tf':'TypeError'})['kind'],'execution_error')
        self.assertEqual(compare_outputs({'torch':[1.]},crashed_libraries=['tf'])['kind'],'crash')
    def test_unauthorized_commands_stop_before_data_access(self):
        with patch('run_experiment.read',return_value={'pilot':False,'full':False}):
            for phase in ['pilot','full']:
                with self.assertRaises(PermissionError): assert_authorized(phase)

if __name__=='__main__': unittest.main()
