"""评分后读取已冻结权重。只输出估计指数，不接触任何浓度。"""
from pathlib import Path
import torch,pandas as pd,numpy as np,hashlib
o=Path('other/v163')
v=Path('code/v163/代码实现163')
ref=pd.read_csv(o/'预测冻结.csv',index_col='tag')
print('profile,fold,exponent')
for profile in ['full','reduced']:
    for fold in pd.read_csv(o/'分折.csv').fold:
        tag=f'{profile}_N_{fold}'
        path=v/f'model/{tag}.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref.loc[tag,'weights']
        z=torch.load(path,map_location='cpu',weights_only=True)['state']['net.size_logit']
        y=float(torch.sigmoid(z))
        assert 0<y<1 and abs(y-1/(1+np.exp(-float(z))))<1e-6
        print(profile,fold,y,sep=',')
