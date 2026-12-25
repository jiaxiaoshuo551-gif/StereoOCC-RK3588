"""不需要下载数据集。校验 CPU 前向、板端投影表和测试报告。"""
import json
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from predict import load_model, predict
from occ.joint_b import JointB
from training.objective import shape_positive, objective
from training.hard_negative import penalty


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.net = load_model('weights/best_fp.pt', 'cpu')

    def test_weights(self):
        for name in ['best_fp', 'last']:
            net = load_model(f'weights/{name}.pt', 'cpu')
            result = predict(net, 'examples/left.png', 'examples/right.png')
            self.assertEqual(result['semantic'].shape, (32,64,80))
            np.testing.assert_array_equal(np.minimum(result['semantic'],2),result['occupancy'])
            np.testing.assert_allclose(result['depth_probability'].sum(0),1,atol=1e-5)
            self.assertTrue(np.isfinite(result['disparity_px']).all())

    def test_training(self):
        cfg = yaml.safe_load(Path('configs/occ.yaml').read_text('utf8'))
        camera = json.loads(Path('deploy/rk3588/camera.json').read_text())
        net = JointB(cfg,camera,cfg['checkpoint'])
        y = torch.zeros(1,3,4,8,8,requires_grad=True)
        gt = torch.zeros(1,4,8,8,dtype=torch.long)
        gt[:,0] = 1
        gt[:,1,3,3] = 2
        s = torch.zeros(1,4,4,8,8,requires_grad=True)
        loss = objective(net,y,s,gt,gt) + shape_positive(y,gt,cfg)[0] + penalty(y,gt,cfg['hard'])[0]
        loss.backward()
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_geometry(self):
        pool = self.net.pool
        src,dst = pool.source.numpy(),pool.dest.numpy()
        offsets = np.r_[0,np.cumsum(np.bincount(dst,minlength=32*64*80))]
        expected = np.r_[offsets,src[np.argsort(dst,kind='stable')]]
        np.testing.assert_array_equal(expected,np.fromfile('deploy/rk3588/projection.bin','<i4'))

    def test_report(self):
        for row in json.loads(Path('reports/test_report.json').read_text()).values():
            counts = np.load("reports/test_cells_e%d.npz" % row['epoch'])['counts']
            self.assertEqual(counts.shape,(3299,6))
            self.assertAlmostEqual(counts[:,0].mean()*.0009,row['raw']['mean_area'])
            self.assertEqual(np.percentile(counts[:,4],95,method='inverted_cdf'),row['pure_near']['p95'])


if __name__=='__main__':
    unittest.main()

