import copy,math
import numpy as np
import pytest
import torch
from rememtree.context import ContextConfig,make_context_frame
from rememtree.data import Segment,Scaler
from rememtree.model import ModelConfig,ReMemTree
from rememtree.train_context import physical_loss,predict_context,train_context,checkpoint_load_context
from rememtree.train import checkpoint_load


@pytest.mark.parametrize('kind',['mse','balanced'])
def test_physical_loss_ignores_missing_nan_values_and_gradients(kind):
    prediction=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
    target=torch.tensor([[0.,float('nan')],[1.,float('nan')]])
    mask=torch.tensor([[True,False],[True,False]])
    loss,mse=physical_loss(prediction,target,mask,kind,{'mse':2.,'mae':1.})
    assert torch.isfinite(loss);assert mse.item()==2.5
    loss.backward();assert torch.isfinite(prediction.grad).all();assert torch.all(prediction.grad[:,1]==0)


def test_empty_supervised_batch_has_zero_gradient():
    prediction=torch.ones((4,2),requires_grad=True)
    loss,_=physical_loss(prediction,torch.full_like(prediction,float('nan')),torch.zeros_like(prediction,dtype=torch.bool),
        'balanced',{'mse':1.,'mae':1.})
    loss.backward();assert torch.all(prediction.grad==0)


@pytest.mark.parametrize('mode',['identity','last','mean','revin'])
def test_context_torch_numpy_and_causal_predictions(mode):
    torch.manual_seed(4);rng=np.random.default_rng(4);z=rng.normal(size=(40,3));cfg=ContextConfig(mode=mode)
    def frame(z):
        return make_context_frame(Segment('val',z/np.sqrt(3),z,np.arange(len(z)),0,4,2),Scaler(np.zeros(3),np.ones(3)),cfg)
    f=frame(z);m=ReMemTree(ModelConfig(p=3,lookback=4,feature_dim=8,state_dim=8,basis='complete',
        readout_mode='directional',r_y=6.,r_b=6.,r_c=2.)).double()
    pred=predict_context(m,f)
    with torch.no_grad():raw=m.forward_window(torch.tensor(f.x)[None])[0].numpy()
    np.testing.assert_allclose(pred,f.restore(raw),rtol=1e-12,atol=1e-12)
    z[23:]+=30.;altered=predict_context(m,frame(z))
    np.testing.assert_array_equal(pred[:23],altered[:23])


def test_context_train_save_reload_and_format_guard(tmp_path,monkeypatch):
    import rememtree.train_context as module
    rng=np.random.default_rng(3);segments={}
    for name in ['train','val','test']:
        z=rng.normal(size=(32,2));segments[name]=Segment(name,z/np.sqrt(2),z,np.arange(32),0,4,2)
    monkeypatch.setattr(module,'load_dataset',lambda *a,**kw:(segments,Scaler(np.zeros(2),np.ones(2)),{'p':2}))
    cfg={'dataset':'synthetic','data_root':'unused','lookback':4,'horizon':2,'clip':1000.,
        'context':ContextConfig(mode='last').to_dict(),'selection_normalizers':{'mse':2.,'mae':1.},
        'seed':17,'debug':True,'threads':1,'reference':{'ridge':1.,'coupling':'full','loss':'mse'},
        'training_loss':'balanced','feature_dim':4,'state_dim':4,'steps':2,'validate_every':1,'burn_in':2,
        'score_length':3,'batch_size':2}
    checkpoint=train_context(cfg,tmp_path/'train');model,payload=checkpoint_load_context(checkpoint)
    assert payload['training_config']==cfg
    with pytest.raises(ValueError,match='checkpoint_load_context'):checkpoint_load(checkpoint)
    with pytest.raises(FileExistsError):train_context(cfg,tmp_path/'train')
    changed=copy.deepcopy(payload);changed['context_config']['mode']='identity';torch.save(changed,tmp_path/'invalid.pt')
    with pytest.raises(ValueError,match='metadata'):checkpoint_load_context(tmp_path/'invalid.pt')
