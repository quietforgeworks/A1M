import time, unittest
from types import SimpleNamespace as Ns
from unittest.mock import Mock
import numpy as np
from r1_control.usbc.tasks import Insert
from r1_control.usbc.seating import Contact

def job(stage=0,depth=.5,blocked=False):
    j=Insert.__new__(Insert)
    j.finishing=False
    j.engaged=j.edge_mode=True
    j.contact_goal=None
    j.cfg={'seat_depth_mm':5.5}
    j.stroke_stage=stage
    t=time.monotonic_ns()
    j.seats=Ns(open_stamp=t-300000000,samples=[
        Contact(t-i*30000000,0,0,1,.01,.59,.05,False,blocked) for i in (3,2,1)])
    j.baseline=(np.zeros(3),np.eye(3),np.zeros(3),0.,np.array([0.,0.,1.]))
    j.pose=lambda:(None,np.array([0.,0.,-depth]),np.eye(3))
    j.target=Ns(xyz=np.zeros(3),angle=0.)
    j.arm=Mock()
    j.log=j.status=Mock()
    return j

class FinalStroke(unittest.TestCase):
    def test_direct(self):
        j=job()
        j.advance()
        np.testing.assert_allclose(j.arm.go.call_args.args[0],[0,0,-5.5])
        self.assertEqual(j.stroke_stage,2)
        j.advance()
        j.arm.go.assert_called_once()
    def test_entry(self):
        j=job(depth=.078)
        j.advance()
        self.assertEqual(j.arm.go.call_args.args[0][2],-4.)
    def test_blocked(self):
        j=job(blocked=True)
        j.advance()
        j.arm.go.assert_not_called()
    def test_unverified(self):
        j=job(1)
        j.seats.samples=[]
        j.advance()
        j.arm.go.assert_not_called()
    def test_stale(self):
        j=job()
        j.seats.open_stamp=0
        j.advance()
        self.assertEqual(j.stroke_stage,1)
    def test_press(self):
        j=job(1)
        j.advance()
        self.assertEqual(j.arm.go.call_args.args[2],.25)
        self.assertEqual(j.stroke_stage,2)
    def test_stall(self):
        j=job(2,1.67)
        j.advance()
        j.check_since-=3.1
        with self.assertRaisesRegex(RuntimeError,'停滞'):j.advance()
        j.arm.go.assert_not_called()
if __name__=='__main__': unittest.main()
