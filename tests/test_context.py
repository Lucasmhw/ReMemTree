import numpy as np
import pytest
from rememtree.context import ContextConfig,context_inputs,make_context_frame,fit_context_reference,reference_predict
from rememtree.data import Segment,Scaler

def segment(z,L=4,H=2,mask=None):
    z=np.asarray(z,dtype=float)
    return Segment('train',z/np.sqrt(z.shape[1]),z,np.arange(len(z)),0,L,H,mask)

@pytest.mark.parametrize('mode',['identity','last','mean','revin'])
def test_future_values_do_not_change_present_context(mode):
    rng=np.random.default_rng(1); z=rng.normal(size=(40,3)); modified=z.copy(); modified[23:]+=100
    a=context_inputs(z,7,ContextConfig(mode=mode)); b=context_inputs(modified,7,ContextConfig(mode=mode))
    for left,right in zip(a,b):np.testing.assert_array_equal(left[:23],right[:23])

@pytest.mark.parametrize('mode',['last','mean','revin'])
def test_translation_equivariance_and_padding(mode):
    rng=np.random.default_rng(3); z=rng.normal(size=(20,3)); shift=np.array([2.,-1.,4.])
    a=context_inputs(z,6,ContextConfig(mode=mode)); b=context_inputs(z+shift,6,ContextConfig(mode=mode))
    np.testing.assert_allclose(a[0],b[0],atol=1e-11)
    np.testing.assert_allclose(a[1]+shift,b[1],atol=1e-11)
    np.testing.assert_allclose(a[2],b[2],atol=1e-11)
    assert np.all(a[0][0,3:]==0)

def test_reference_mask_excludes_target_placeholders():
    rng=np.random.default_rng(8); z=rng.normal(size=(30,2)); mask=np.ones_like(z,dtype=bool); mask[10,0]=False
    f=make_context_frame(segment(z,mask=mask),Scaler(np.zeros(2),np.ones(2)),ContextConfig(mode='last'))
    original=f.target.copy()
    for coupling,loss in [('full','mse'),('diagonal','mse'),('diagonal','huber')]:
        w=fit_context_reference(f,.1,coupling,loss)
        f.target[~f.label_mask]=np.nan
        altered=fit_context_reference(f,.1,coupling,loss)
        np.testing.assert_array_equal(w,altered)
        f.target[:]=original

def test_reference_fits_translation_invariant_change_and_target_alignment():
    z=np.arange(60,dtype=float).reshape(30,2)/10
    f=make_context_frame(segment(z),Scaler(np.zeros(2),np.ones(2)),ContextConfig(mode='last'))
    np.testing.assert_allclose(f.truth,z[2:]); np.testing.assert_allclose(f.offset,z[:-2])
    w=fit_context_reference(f,1e-6,'diagonal')
    pred=reference_predict(f,w,ContextConfig(mode='last'))
    np.testing.assert_allclose(pred,z[2:],atol=1e-5)

def test_robust_reference_is_less_sensitive_to_label_outlier():
    rng=np.random.default_rng(11); z=rng.normal(size=(100,2)); cfg=ContextConfig(mode='last')
    f=make_context_frame(segment(z),Scaler(np.zeros(2),np.ones(2)),cfg)
    f.target[:]=0.; f.target[-1]=100.
    mse=reference_predict(f,fit_context_reference(f,1.,'diagonal','mse'),cfg)
    robust=reference_predict(f,fit_context_reference(f,1.,'diagonal','huber'),cfg)
    assert np.mean(np.abs(robust-f.offset)) < np.mean(np.abs(mse-f.offset))
