import math
import unittest
import torch
from dcgan import Generator, Discriminator, get_data, train_step, create_generator

class DCGANTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_generator(self):
        out = Generator(hidden_dim=8)(torch.randn(4, 64))
        self.assertEqual(tuple(out.shape), (4, 1, 28, 28))
        self.assertLessEqual(out.abs().max().item(), 1)

    def test_resize_generator_and_checkpoint(self):
        g = create_generator("resize", 64, 8)
        images = g(torch.randn(4,64))
        self.assertEqual(tuple(images.shape), (4,1,28,28))
        self.assertTrue(torch.isfinite(images).all())
        self.assertLessEqual(images.abs().max().item(), 1)
        losses = train_step(g, d := Discriminator(), torch.optim.Adam(g.parameters()),
                            torch.optim.Adam(d.parameters()), get_data("digits",".").tensors[0][:4], 64)
        self.assertTrue(all(math.isfinite(x) for x in losses))
        restored = create_generator("resize", 64, 8)
        restored.load_state_dict(g.state_dict())
        g.eval(); restored.eval()
        x = torch.randn(2,64)
        torch.testing.assert_close(g(x), restored(x))

    def test_discriminator(self):
        out = Discriminator()(torch.randn(4, 1, 28, 28))
        self.assertEqual(tuple(out.shape), (4, 1))
        self.assertTrue(torch.isfinite(out).all())

    def test_real_data(self):
        ds = get_data("digits", ".")
        self.assertEqual(len(ds), 1797)
        self.assertEqual(tuple(ds[0][0].shape), (1, 28, 28))
        self.assertLessEqual(ds.tensors[0].abs().max().item(), 1)

    def test_optimizer_step(self):
        g, d = Generator(hidden_dim=8), Discriminator()
        before = [x.detach().clone() for x in (next(g.parameters()), next(d.parameters()))]
        losses = train_step(g,d,torch.optim.Adam(g.parameters()),torch.optim.Adam(d.parameters()),get_data("digits",".").tensors[0][:4],64)
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertFalse(torch.equal(before[0],next(g.parameters())))
        self.assertFalse(torch.equal(before[1],next(d.parameters())))

if __name__ == '__main__':
    unittest.main()
