"""Piecewise linear service curves on a measured axis."""

from bisect import bisect_left


def curve(points, x):
    points = sorted((float(k), v) for k, v in points.items())
    i = bisect_left([k for k, _ in points], x)
    if i == 0:
        return points[0][1]
    if i == len(points):
        return points[-1][1]
    a, y = points[i - 1]
    b, z = points[i]
    return y + (z - y) * (x - a) / (b - a)
