"""Debug drill D1: a tiny NDArray with strided views.

Setting: `StridedArray` keeps a flat float32 buffer plus (shape, strides,
offset), like needle's NDArray in DLSys HW3. Slicing and permuting change only
the metadata. The element-wise kernels and the reduction, like the C++ ones,
assume a compact input and walk the buffer from index 0; `compact()` makes a
fresh row-major copy whenever a view is not compact.

Symptom: `(x[2:4] + y[2:4]).numpy()` returns the sums for rows 0-1, not rows
2-3, while `x[2:4].numpy()` prints the right rows. `x[3].sum()` sums row 0.
Column slices, transposes and `x[0:2]` all give the right answers. Nothing
crashes. Find the one silent bug and fix it. Run
`python weeks/h3/debug_strided_view.py`.
"""
import numpy as np


def compact_strides(shape):
    strides, acc = [], 1
    for n in reversed(shape):
        strides.append(acc)
        acc *= n
    return tuple(reversed(strides))


class StridedArray:
    def __init__(self, handle, shape, strides=None, offset=0):
        self.handle = handle  # flat float32 buffer: the "device memory"
        self.shape = tuple(shape)
        self.strides = tuple(strides) if strides is not None else compact_strides(self.shape)
        self.offset = offset

    @classmethod
    def from_numpy(cls, a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return cls(a.ravel().copy(), a.shape)

    @property
    def size(self):
        return int(np.prod(self.shape))

    def is_compact(self):
        return self.strides == compact_strides(self.shape)

    def _offsets(self):
        idx = np.full(self.shape, self.offset, dtype=np.int64)
        for d, (n, s) in enumerate(zip(self.shape, self.strides)):
            bshape = [1] * len(self.shape)
            bshape[d] = n
            idx = idx + (np.arange(n) * s).reshape(bshape)
        return idx

    def numpy(self):
        return self.handle[self._offsets()].copy()

    def compact(self):
        if self.is_compact():
            return self
        return StridedArray(self.handle[self._offsets()].ravel(), self.shape)

    def __getitem__(self, idx):
        """Basic indexing with ints and step-1 slices; ints drop the axis."""
        idx = idx if isinstance(idx, tuple) else (idx,)
        shape, strides, offset = [], [], self.offset
        for d, (n, s) in enumerate(zip(self.shape, self.strides)):
            it = idx[d] if d < len(idx) else slice(None)
            if isinstance(it, int):
                offset += (it % n) * s
                continue
            start, stop, _ = it.indices(n)
            shape.append(max(stop - start, 0))
            strides.append(s)
            offset += start * s
        return StridedArray(self.handle, shape, strides, offset)

    def permute(self, axes):
        return StridedArray(self.handle, [self.shape[a] for a in axes],
                            [self.strides[a] for a in axes], self.offset)

    def ewise(self, other, fn):
        a, b = self.compact(), other.compact()
        # The "kernel": out[i] = fn(a[i], b[i]) for i in 0..size-1, on compact memory.
        return StridedArray(fn(a.handle[: self.size], b.handle[: self.size]), self.shape)

    def __add__(self, other):
        return self.ewise(other, np.add)

    def __mul__(self, other):
        return self.ewise(other, np.multiply)

    def sum(self):
        return float(self.compact().handle[: self.size].sum())


if __name__ == "__main__":
    x = StridedArray.from_numpy(np.arange(20).reshape(5, 4))
    y = StridedArray.from_numpy(np.ones((5, 4)))
    print("x[2:4]          :\n", x[2:4].numpy())
    print("x[2:4] + y[2:4] :\n", (x[2:4] + y[2:4]).numpy())
    print("x[:, 1:3].T sum :", x[:, 1:3].permute((1, 0)).sum(), "expected", np.arange(20).reshape(5, 4)[:, 1:3].sum())
    print("x[3].sum()      :", x[3].sum(), "expected", np.arange(12, 16).sum())
