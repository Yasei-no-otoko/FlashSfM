"""CPU-only projection, covariance and camera/PLY convention checks."""
import json,pathlib,tempfile,unittest
import numpy as np,torch
import train_static_demo as m
m.np,m.torch,m.D=np,torch,"cpu"
class MockRaster:
    @staticmethod
    def apply(p,drawn,h,w):
        assert p.shape[1]==12 and p.is_contiguous() and drawn.device.type=='cpu'
        return p
class TestDemo(unittest.TestCase):
    def params(self):
        xyz=torch.tensor([[0.,0.,2.],[1.,1.,4.]],requires_grad=True)
        ls=torch.log(torch.full((2,3),.1)).requires_grad_()
        q=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]],requires_grad=True)
        rgb=torch.zeros(2,3,requires_grad=True)
        op=torch.zeros(2,1,requires_grad=True)
        return xyz,ls,q,rgb,op
    def test_projection(self):
        params=self.params()
        p=m.render(params,torch.eye(3),torch.zeros(3),torch.tensor([100.,100.,100.,50.]),100,200,MockRaster)
        np.testing.assert_allclose(p[:,:2].detach().numpy(),[[0,0],[.25,-.5]],atol=1e-6)
        assert p[:,2].min()>0 and p[:,4].min()>0 and (p[:,6]==.5).all()
        loss=p[:,:5].sum()+p[:,6:10].sum()
        loss.backward()
        assert all(torch.isfinite(x.grad).all() for x in params)
    def test_cameras_and_ply(self):
        with tempfile.TemporaryDirectory() as temp:
            p=pathlib.Path(temp)
            R=np.array([np.eye(3),[[0,0,1],[0,1,0],[-1,0,0]]])
            c=np.array([[1.,2.,3.],[4.,5.,6.]])
            intr=np.array([[100.,101.,50.,25.],[110.,111.,60.,30.]])
            m.cameras_json(p,['a.jpg','b.jpg'],R,c,intr,np.array([[100,50],[120,60]]),[0],[1],dict())
            a=json.loads((p/'cameras.json').read_text())
            b=json.loads((p/'transforms.json').read_text())['frames']
            for i in range(2):
                np.testing.assert_allclose(a[i]['rotation'],R[i].T)
                np.testing.assert_allclose(np.array(b[i]['transform_matrix'])[:3,:3],R[i].T@np.diag([1,-1,-1]))
                np.testing.assert_allclose(np.array(b[i]['transform_matrix'])[:3,3],c[i])
            m.save_ply(p/'model.ply',self.params())
            header,blob=(p/'model.ply').read_bytes().split(b'end_header\n',1)
            assert b'element vertex 2' in header and b'property float rot_3' in header
            arr=np.frombuffer(blob,dtype='<f4').reshape(2,17)
            np.testing.assert_allclose(arr[:,:3],[[0,0,2],[1,1,4]])
            np.testing.assert_allclose(arr[:,6:10],0)
            np.testing.assert_allclose(np.exp(arr[:,10:13]),.1,atol=1e-6)
            np.testing.assert_allclose(arr[:,13:],[[1,0,0,0],[1,0,0,0]])
if __name__=='__main__':unittest.main()
