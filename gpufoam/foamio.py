"""Read / write OpenFOAM files (binary or ASCII, label 32-bit, scalar 64-bit) with numpy."""
import os, re, numpy as np

NCOMP = {'scalar': 1, 'vector': 3, 'symmTensor': 6, 'tensor': 9, 'label': 1}

def _header(buf):
    """Return (dict of header entries, offset just after the FoamFile block)."""
    m = re.search(rb'FoamFile\s*\{(.*?)\}', buf[:4000], re.S)
    if not m:
        raise ValueError('no FoamFile header')
    hdr = dict((k.decode(), v.decode().strip().strip('"')) for k, v in re.findall(rb'(\w+)\s+([^;]+);', m.group(1)))
    return hdr, m.end()

class _Tok:
    """Tiny tokenizer over a bytes buffer that can also pull raw binary lists."""
    def __init__(self, buf, pos, binary):
        self.b, self.p, self.binary = buf, pos, binary
    def skip(self):
        b, p, n = self.b, self.p, len(self.b)
        while p < n:
            c = b[p]
            if c in b' \t\r\n':
                p += 1
            elif b[p:p+2] == b'//':
                q = b.find(b'\n', p); p = n if q < 0 else q + 1
            elif b[p:p+2] == b'/*':
                q = b.find(b'*/', p); p = n if q < 0 else q + 2
            else:
                break
        self.p = p
    def peek(self):
        self.skip()
        return self.b[self.p:self.p+1]
    def next(self):
        self.skip()
        b, p = self.b, self.p
        if p >= len(b):
            return None
        c = b[p:p+1]
        if c in b'{}();':
            self.p = p + 1
            return c.decode()
        if c == b'"':
            q = b.find(b'"', p + 1); self.p = q + 1
            return b[p:q+1].decode()
        m = re.compile(rb'[^\s{}();]+').match(b, p)
        self.p = m.end()
        return m.group().decode()
    def numlist(self, n, ncomp, dtype='<f8'):
        """A list of n items that starts at '(' ; binary: raw bytes, ASCII: text."""
        self.skip()
        assert self.b[self.p:self.p+1] == b'(', self.b[self.p:self.p+20]
        if self.binary:
            nb = n * ncomp * np.dtype(dtype).itemsize
            a = np.frombuffer(self.b, dtype=dtype, count=n*ncomp, offset=self.p+1)
            self.p += 1 + nb
            self.skip(); assert self.b[self.p:self.p+1] == b')'; self.p += 1
        else:
            # find the matching close of the outer list: ncomp>1 items are "(a b c)"
            q = self.p + 1
            if ncomp == 1:
                e = self.b.find(b')', q)
                txt = self.b[q:e]
            else:
                # outer ')' is the first ')' that follows another ')' (or the list is empty)
                e = q
                depth = 1
                m = re.compile(rb'\)\s*\)').search(self.b, q)
                e = m.end() - 1 if n > 0 else self.b.find(b')', q)
                txt = self.b[q:e].replace(b'(', b' ').replace(b')', b' ')
            a = np.array(txt.split(), dtype=np.float64).astype(dtype) if n else np.zeros(0, dtype)
            self.p = e + 1
        a = a.reshape(n, ncomp) if ncomp > 1 else a
        return a
    def value(self):
        """uniform value: number or (a b c)."""
        if self.peek() == b'(':
            self.next(); v = []
            while self.peek() != b')':
                v.append(float(self.next()))
            self.next()
            return np.array(v)
        return float(self.next())

def read_list(path, ncomp=1, dtype='<f8'):
    """points (vectorField), owner / neighbour (labelList)."""
    buf = open(path, 'rb').read()
    hdr, pos = _header(buf)
    t = _Tok(buf, pos, hdr.get('format') == 'binary')
    n = int(t.next())
    return np.array(t.numlist(n, ncomp, dtype)), hdr

def read_faces(path):
    """faces as (offsets[nF+1], labels) from faceCompactList (binary) or faceList (ASCII)."""
    buf = open(path, 'rb').read()
    hdr, pos = _header(buf)
    binary = hdr.get('format') == 'binary'
    t = _Tok(buf, pos, binary)
    if binary and 'Compact' in hdr.get('class', ''):
        n = int(t.next()); off = np.array(t.numlist(n, 1, '<i4'))
        m = int(t.next()); lab = np.array(t.numlist(m, 1, '<i4'))
        return off, lab
    n = int(t.next()); t.next()             # '('
    txt = buf[t.p:buf.rfind(b')')]
    toks = np.array(txt.replace(b'(', b' ').replace(b')', b' ').split(), dtype=np.int64)
    off = np.zeros(n + 1, np.int64); lab = np.empty(len(toks) - n, np.int32)
    i = 0; k = 0
    for f in range(n):
        c = toks[i]; lab[k:k+c] = toks[i+1:i+1+c]; i += 1 + c; k += c; off[f+1] = k
    return off.astype(np.int32), lab

def read_boundary(path):
    buf = open(path, 'rb').read()
    hdr, pos = _header(buf)
    t = _Tok(buf, pos, False)
    n = int(t.next()); t.next()
    patches = []
    for _ in range(n):
        name = t.next(); t.next()
        d = {'name': name}
        while True:
            k = t.next()
            if k == '}':
                break
            v = []
            while True:
                x = t.next()
                if x == ';':
                    break
                v.append(x)
            d[k] = ' '.join(v)
        d['nFaces'] = int(d['nFaces']); d['startFace'] = int(d['startFace'])
        patches.append(d)
    return patches

def read_field(path):
    """Return dict(cls, dims, internal (array or uniform value), boundary {patch: dict}).  Patch dicts hold raw
    entries; list-valued entries (value, gradient, ...) are numpy arrays or uniform values."""
    buf = open(path, 'rb').read()
    hdr, pos = _header(buf)
    binary = hdr.get('format') == 'binary'
    t = _Tok(buf, pos, binary)
    cls = hdr['class']
    base = {'volScalarField': 'scalar', 'volVectorField': 'vector', 'surfaceScalarField': 'scalar',
            'volSymmTensorField': 'symmTensor', 'volTensorField': 'tensor'}[cls]
    out = {'cls': cls, 'base': base, 'hdr': hdr}
    def entry():
        """value of 'key ...;' that may be uniform / nonuniform list / plain words"""
        w = t.next()
        if w == '(':                             # bare vector, e.g.  origin (0 0 0);
            v = []
            while t.peek() != b')':
                v.append(float(t.next()))
            t.next(); t.next()
            return ('raw', np.array(v))
        if w == 'uniform':
            v = t.value(); t.next(); return ('uniform', v)
        if w == 'nonuniform':
            typ = t.next()                      # List<scalar>
            m = re.match(r'List<(\w+)>', typ)
            nxt = t.next()
            if nxt == ';':                     # "nonuniform List<scalar> 0()" style handled below
                return ('list', np.zeros((0,)))
            n = int(nxt)
            if n == 0:
                if t.peek() == b'(':
                    t.next(); t.next()
                t.next(); return ('list', np.zeros((0, NCOMP[m.group(1)])) if NCOMP[m.group(1)] > 1 else np.zeros(0))
            a = t.numlist(n, NCOMP[m.group(1)]); t.next(); return ('list', np.array(a))
        vals = [w]
        while True:
            x = t.next()
            if x == ';':
                break
            if x == '(':                         # inline vector e.g. origin (0 0 0)
                v = []
                while t.peek() != b')':
                    v.append(float(t.next()))
                t.next(); vals.append(np.array(v)); continue
            vals.append(x)
        return ('raw', vals[0] if len(vals) == 1 else vals)
    while True:
        k = t.next()
        if k is None:
            break
        if k == 'dimensions':
            d = []
            while True:
                x = t.next()
                if x == ';':
                    break
                d.append(x)
            out['dims'] = ' '.join(d)
        elif k == 'internalField':
            out['internal'] = entry()
        elif k == 'boundaryField':
            t.next(); bf = {}
            while True:
                name = t.next()
                if name == '}':
                    break
                t.next(); d = {}
                while True:
                    kk = t.next()
                    if kk == '}':
                        break
                    if kk.startswith('#'):       # #include etc: skip to end of line
                        t.p = buf.find(b'\n', t.p); continue
                    d[kk] = entry()
                bf[name] = d
            out['boundary'] = bf
        else:                                    # unknown top-level entry: skip to ';'
            while t.next() not in (';', None):
                pass
    return out

def _hdr(cls, obj, location, binary=True):
    return ('FoamFile\n{\n    version     2.0;\n    format      %s;\n    arch        "LSB;label=32;scalar=64";\n'
            '    class       %s;\n    location    "%s";\n    object      %s;\n}\n\n'
            % ('binary' if binary else 'ascii', cls, location, obj)).encode()

def write_field(path, cls, dims, internal, boundary, location='0'):
    """boundary: {patch: [(key, text or ndarray), ...]} written in order; ndarrays are written as binary lists."""
    base = 'vector' if internal.ndim == 2 else 'scalar'
    with open(path, 'wb') as f:
        f.write(_hdr(cls, os.path.basename(path), location))
        f.write(('dimensions      %s;\n\ninternalField   nonuniform List<%s> \n%d\n(' % (dims, base, len(internal))).encode())
        f.write(np.ascontiguousarray(internal, '<f8').tobytes()); f.write(b')\n;\n\nboundaryField\n{\n')
        for name, entries in boundary.items():
            f.write(('    %s\n    {\n' % name).encode())
            for k, v in entries:
                if isinstance(v, np.ndarray):
                    b = 'vector' if v.ndim == 2 else 'scalar'
                    if len(v) == 0:
                        f.write(('        %-15s nonuniform List<%s> 0();\n' % (k, b)).encode())
                    else:
                        f.write(('        %-15s nonuniform List<%s> \n%d\n(' % (k, b, len(v))).encode())
                        f.write(np.ascontiguousarray(v, '<f8').tobytes()); f.write(b');\n')
                else:
                    f.write(('        %-15s %s;\n' % (k, v)).encode())
            f.write(b'    }\n')
        f.write(b'}\n')
