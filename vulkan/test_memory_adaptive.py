"""CPU-only tests: no GPU device creation/probe, no torch imports."""
import gc
import unittest
import weakref
import numpy as np
from vulkan import memory_adaptive as A

G=A.GiB
class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.os=A.OsMemory(120*G,68*G,50*G)
        self.gpu=A.DeviceMemory(64*G,8*G,56*G,8*G,2**32-1,65535,65535,65535,1,True)
        self.b=A.budget(self.os,self.gpu,ceiling=32*G)
    def test_budget_is_min_not_sum(self):
        self.assertEqual(self.b.bytes,32*G)
        self.assertEqual(self.b.os_bytes,44*G)
        self.assertEqual(self.b.gpu_bytes,56*G-64*G*5//100)
    def test_low_ram_commit_and_gpu(self):
        self.assertEqual(A.budget(A.OsMemory(120*G,18*G,50*G),self.gpu).bytes,0)
        self.assertEqual(A.budget(A.OsMemory(120*G,68*G,6*G),self.gpu).bytes,0)
        gpu=A.DeviceMemory(64*G,64*G,0,budget_available=True)
        self.assertEqual(A.budget(self.os,gpu).bytes,0)
        self.assertEqual(A.budget(self.os,self.gpu,(2*G,16*G)).bytes,G)
    def test_no_gpu_expansion(self):
        gpu=A.DeviceMemory()
        b=A.budget(self.os,gpu)
        self.assertEqual(A.choose_sift(311,1557,1038,8192,16,64,"vk",b,gpu),16)
        self.assertEqual(A.choose_match(311,512,45000,1,1024,8192,b,gpu,True),1024)
    def test_sift_room_growth_and_limit(self):
        self.assertEqual(A.choose_sift(311,1557,1038,8192,16,64,"hip",self.b),64)
        self.assertEqual(A.choose_sift(311,1557,1038,8192,16,64,"vk",self.b,self.gpu),64)
        gpu=A.DeviceMemory(64*G,8*G,56*G,8*G,G,65535,65535,65535,1,True)
        self.assertEqual(A.choose_sift(311,1557,1038,8192,16,64,"vk",self.b,gpu),16)
        self.assertEqual(A.choose_sift(311,1557,1038,8192,16,32,"vk",self.b,self.gpu),32)
    def test_sift_disallowed_under_pressure(self):
        b=A.budget(A.OsMemory(120*G,19*G,50*G),self.gpu)
        self.assertEqual(A.choose_sift(311,1557,1038,8192,16,64,"vk",b,self.gpu),0)
    def test_match_dispatch_guard(self):
        self.assertEqual(A.choose_match(311,512,48000,1,1024,8192,self.b,self.gpu,True),8192)
        self.assertEqual(A.choose_match(311,2048,5000,1024,512,4096,self.b,self.gpu,True),2048)
        self.assertEqual(A.choose_match(311,4096,5000,1024,512,4096,self.b,self.gpu,True),1024)
        self.assertEqual(A.choose_match(311,4096,5000,1024,32,8192,self.b,self.gpu,False),32)
        self.assertEqual(A.choose_match(311,4096,137,1024,512,4096,self.b,self.gpu,True),137)
    def test_storage_range_guard(self):
        gpu=A.DeviceMemory(64*G,8*G,56*G,64*G,100*A.MiB,65535,65535,65535,1,True)
        # Exact descriptor buffer N*K*128 is larger than the limit.
        self.assertEqual(A.choose_match(311,4096,5000,1024,512,1024,self.b,gpu,True),0)

class Fake:
    def __init__(self,v):self.value=v;self._version=0
class TestCache(unittest.TestCase):
    def setUp(self):self.cache=A.DescriptorCache();self.calls=[]
    def convert(self,d,c,k):
        self.calls.append(k)
        return d.value[:,:k].copy(),c.value.clip(max=k)
    def test_prefix_and_count_match_exact(self):
        d=Fake(np.arange(4*64*2,dtype=np.uint8).reshape(2,64,4))
        c=Fake(np.array([15,60]))
        for k in [8,32,16,32]:
            got=self.cache.get(d,c,k,32,True,self.convert)
            np.testing.assert_array_equal(got[0],d.value[:,:k])
            np.testing.assert_array_equal(got[1],c.value.clip(max=k))
        self.assertEqual(self.calls,[32])
        d._version+=1;d.value[:]=99
        got=self.cache.get(d,c,8,32,True,self.convert)
        np.testing.assert_array_equal(got[0],d.value[:,:8]);self.assertEqual(self.calls,[32,32])
        c._version+=1;c.value[:]=3
        got=self.cache.get(d,c,8,32,True,self.convert)
        np.testing.assert_array_equal(got[1],[3,3]);self.assertEqual(self.calls,[32,32,32])
    def test_drop_on_release(self):
        d=Fake(np.zeros((2,32,4),np.uint8));c=Fake(np.array([8,9]))
        self.cache.get(d,c,8,32,True,self.convert)
        ref=weakref.ref(d);del d;gc.collect()
        self.assertIsNone(ref());self.assertIsNone(self.cache.data)
    def test_disabled_is_exact(self):
        d=Fake(np.zeros((2,32,4),np.uint8));c=Fake(np.array([8,9]))
        for k in [8,16]:self.cache.get(d,c,k,32,False,self.convert)
        self.assertEqual(self.calls,[8,16]);self.assertIsNone(self.cache.data)
if __name__=="__main__":unittest.main()
