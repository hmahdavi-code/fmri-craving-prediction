import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import importlib.util

def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1]/'scripts'/file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

stats=load_script('stats11','11_statistics.py')

def test_participant_bootstrap():
    data=pd.DataFrame({'subject':np.repeat([0,1,2],8),'prediction':range(24)})
    boot=stats.participant_bootstrap(data, lambda d:len(d),n=20)
    assert len(boot)==20 and np.all(boot==24)

def test_permutation_p_convention(tmp_path):
    path=tmp_path/'permutation_regression.csv'
    pd.DataFrame({'kind':['observed','permuted','permuted','permuted'], 'score':[0.7,0.1,0.3,0.8]}).to_csv(path,index=False)
    x=stats.permutation_summary(path)
    assert x['empirical_p_one_sided']==0.5

