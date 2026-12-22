import importlib.util
import unittest
import numpy as np
import experiment as e


class ImageTests(unittest.TestCase):
    def test_confusion(self):
        result=e.metrics([0,0,1,1],[0,1,1,1])
        self.assertEqual(result["confusion_matrix"], [[1,1],[0,2]])
        self.assertAlmostEqual(result["precision"],2/3)

    def test_shape_and_missing_class(self):
        x,y,_,_=e.synthetic()
        e.validate(x,y)
        with self.assertRaises(ValueError):
            e.validate(x[:,:10],y)
        with self.assertRaises(ValueError):
            e.validate(x,np.zeros_like(y))

    def test_no_positive_predictions(self):
        self.assertEqual(e.metrics([0,1],[0,0])["f1"],0)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow required for forward passes")
    def test_architectures_without_network(self):
        for name in e.ARCHITECTURES:
            m=e.build(name,pretrained=False)
            scores=m(np.zeros((2,64,64,3),dtype="float32"),training=False).numpy()
            self.assertEqual(scores.shape,(2,2))
            np.testing.assert_allclose(scores.sum(axis=1),1,atol=1e-5)
