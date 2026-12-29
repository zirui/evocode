"""Synthetic right hands, wrist-relative millimetres, 30 Hz. No robot or learned model."""
import numpy as np


def sequences(split):
    for subject in range(*{'dev': (0, 4), 'test': (4, 12)}[split]):
        rng = np.random.default_rng(7300 + subject)
        bases = np.array([[16, 26, 0], [28, 78, 0], [8, 87, 0], [-12, 81, 0], [-31, 70, 0]])
        lengths = np.array([[42, 31, 25], [43, 26, 24], [47, 30, 25], [44, 28, 24], [36, 22, 21]])
        lengths = lengths * rng.uniform(.93, 1.07, (5, 3))
        bases = bases + rng.normal(0, 1, bases.shape)
        for name in ('fist', 'wave', 'spread', 'mixed'):
            t = np.linspace(0, 2*np.pi, 90)[:, None]
            phase = rng.uniform(0, 2*np.pi, 5) if name == 'mixed' else 0
            if name == 'wave':
                phase = np.arange(5) * .85
            curl = (1 - np.cos(t + phase)) / 2 * rng.uniform(.8, 1, 5)
            spread = np.sin(t) * np.array([.21, .04, -.09, -.23])
            if name == 'spread':
                curl *= .15
                spread *= 1.5
            # Long fingers flex in planes turned by the knuckle spread angle.
            a = curl[:, 1:, None] * np.cumsum([1.35, 1.49, .95])
            b = (spread + [.11, .02, -.08, -.16])[:, :, None]
            bones = np.empty((90, 5, 3, 3))
            bones[:, 1:] = np.stack([np.sin(b)*np.cos(a), np.cos(b)*np.cos(a), np.sin(a)], -1)
            # Thumb swings across the palm while its base lifts out of plane.
            c = curl[:, :1]
            a = [1.06, .65, .45] - c * [1.32, 1.97, 2.38]
            b = .12 + c * [.98, .45, -.3]
            bones[:, 0] = np.stack([np.sin(a)*np.cos(b), np.cos(a)*np.cos(b), np.sin(b)], -1)
            points = np.zeros((90, 21, 3))
            fingers = points[:, 1:].reshape(90, 5, 4, 3)
            fingers[:, :, 0] = bases
            fingers[:, :, 1:] = bases[:, None] + np.cumsum(bones * lengths[..., None], axis=2)
            points[:, 1:] += rng.normal(0, .6, (90, 20, 3))
            yield name, points
