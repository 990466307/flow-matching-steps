import unittest
import torch
from bespoke import ScaleTime, dopri_path, auxiliary, fit
from pixel_solver import two_stage


class BespokeTests(unittest.TestCase):
    def test_identity_and_budget(self):
        x = torch.arange(9.).reshape(3,3)/10
        for n in (1,2,4):
            calls = []
            def field(y,t):
                calls.append(float(torch.as_tensor(t).detach()))
                return y.sin()+t
            solver = ScaleTime(n)
            result = solver(field,x)
            self.assertEqual(calls,[j/(2*n) for j in range(2*n)])
            expected = two_stage(field,x,torch.full((n,),1/n),torch.full((n,),.5))
            torch.testing.assert_close(result,expected)

    def test_transformed_coordinates(self):
        def vf(x,t):
            return x.cos()+t
        model = ScaleTime(2)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.linspace(-.15,.19,len(p)))
        t,dt,s,ds = model.grid()
        def v(z,k):
            return ds[k]/s[k]*z+s[k]*dt[k]*vf(z/s[k],t[k])
        x = torch.linspace(-1,1,12).reshape(3,4)
        z = x
        for i in (0,2):
            z = z+.5*v(z+.25*v(z,i),i+1)
        torch.testing.assert_close(z/s[-1],model(vf,x))

    def test_loss_and_grad(self):
        # With two steps and identity, L1 = 1 + h(1+h/2) = 1.625.
        model = ScaleTime(2)
        def vf(x,t):
            return torch.zeros_like(x)
        path = torch.tensor([[[0.]],[[1.]],[[3.]]])
        loss = model.local_loss(vf,path)
        self.assertAlmostEqual(loss.item(),1.625+2)
        loss.backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_dopri_and_auxiliary(self):
        x = torch.ones(2,3)
        def vf(z,t):
            return z
        path = dopri_path(vf,x,32)
        torch.testing.assert_close(path[-1],x*torch.exp(torch.tensor(1.)),atol=2e-5,rtol=1e-5)
        t = torch.tensor(.361,requires_grad=True)
        v = auxiliary(vf,path,t)
        v.sum().backward()
        torch.testing.assert_close(t.grad,v.sum())

    def test_fit(self):
        def vf(z,t):
            return z
        path = torch.linspace(0,1,65).exp().view(-1,1,1)
        models, history = fit(vf,2,path,checkpoints=(8,))
        self.assertLess(min(history),history[0])
        t, dt, s, ds = models[8].grid()
        self.assertTrue((t.diff()>0).all() and (s>0).all() and (dt>0).all())
        self.assertEqual((t[0],t[-1],s[0]),(0.,1.,1.))
