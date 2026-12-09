#!/usr/bin/env python3
"""Split bridge inventory: unixlib selector -> PE export(s) -> production callers.

Builds the map from the PE exports (src/*_thunks.c), not from unix symbol
names (r-opus-split-bridge-spec P1-1), and checks split_classes.h against it:
every selector a production caller reaches (Rust outside sys.rs, unix_calls.rs,
tests and bin/, plus test/smoke.c) must be an implemented split entry with a
class and an ownership column.

usage: split_inventory.py [--tsv out.tsv] [--check]   (exit 1 on a check failure)
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
VM = os.path.dirname(HERE)
SRC = os.path.join(VM, 'src')
REPO = os.path.dirname(os.path.dirname(VM))


def read(p):
    with open(p, encoding='utf-8', errors='replace') as f:
        return f.read()


def defines():
    d = {}
    for root, _, files in os.walk(SRC):
        for fn in files:
            if fn.endswith('.h'):
                for m in re.finditer(r'^#define\s+(\w+)\s+(\d+)\b', read(os.path.join(root, fn)), re.M):
                    d[m.group(1)] = int(m.group(2))
    # airconv enum (sm50_* codes) from airconv_thunks.h
    t = read(os.path.join(SRC, 'airconv_thunks.h'))
    m = re.search(r'enum\s+unix_funcs\s*\{(.*?)\}', t, re.S)
    if m:
        i = 0
        for name in re.findall(r'(\w+)\s*(?:=\s*(\d+))?\s*,', m.group(1) + ','):
            pass
        i = 0
        for item in [x.strip() for x in m.group(1).split(',') if x.strip()]:
            if '=' in item:
                n, v = [y.strip() for y in item.split('=')]
                i = int(v)
            else:
                n = item
            d[n] = i
            i += 1
    return d


def unix_table(defs):
    s = read(os.path.join(SRC, 'unix', 'winemetal_unix.c'))
    body = re.search(r'const void \*__wine_unix_call_funcs\[\] = \{(.*?)\n\};', s, re.S).group(1)
    body = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
    table, idx = {}, 0
    for item in [x.strip() for x in body.split(',') if x.strip()]:
        m = re.match(r'\[(\w+)\]\s*=\s*&?(\w+)', item)
        if m:
            idx = defs[m.group(1)] if not m.group(1).isdigit() else int(m.group(1))
            table[idx] = m.group(2)
        else:
            table[idx] = None if item == 'NULL' else item.lstrip('&')
        idx += 1
    return table


def pe_exports(defs):
    """export name -> set of selectors its body reaches (directly or via another export)."""
    direct, calls = {}, {}
    for fn in sorted(os.listdir(SRC)):
        if not fn.endswith('_thunks.c'):
            continue
        s = read(os.path.join(SRC, fn))
        for m in re.finditer(r'^(?:WINEMETAL_API\s+|VM_FX_API\s+|static\s+)?[\w \*]+?\n?\s*\b(\w+)\(([^;{]*)\)\s*\{', s, re.M):
            name = m.group(1)
            if name in ('if', 'for', 'while', 'switch', 'return', 'sizeof'):
                continue
            # body: up to the matching closing brace at column 0
            start = m.end()
            end = s.find('\n}', start)
            body = s[start:end]
            sels = set()
            for c in re.finditer(r'(?:(?:WINE_)?UNIX_CALL\(|forward\(\s*__wine_unixlib_handle\s*,)\s*(\w+)\s*,', body):
                tok = c.group(1)
                if tok.isdigit():
                    sels.add(int(tok))
                elif tok in defs:
                    sels.add(defs[tok])
                elif tok == 'code':
                    sels.add('code')
            direct[name] = sels
            calls[name] = set(re.findall(r'\b(\w+)\s*\(', body))
    # encode_pass(code, ...) helper and VM_NativeSyncPools -> VM_NewCommandBuffer
    out = {}
    for name, sels in direct.items():
        acc = set(x for x in sels if x != 'code')
        for callee in calls[name]:
            if callee in direct and callee != name:
                acc |= set(x for x in direct[callee] if x != 'code')
        out[name] = acc
    s = read(os.path.join(SRC, 'pass_thunks.c'))
    for m in re.finditer(r'^(\w+)\(struct vm_encode_pass_params \*params\) \{\s*return encode_pass\((\w+),', s, re.M):
        out[m.group(1)] = {defs[m.group(2)]}
    return {k: v for k, v in out.items() if v and not k.startswith('_')}


def production_rust():
    files = []
    for root, dirs, fs in os.walk(os.path.join(REPO, 'crates')):
        dirs[:] = [d for d in dirs if d not in ('tests', 'bin', 'benches', 'examples', 'target')]
        for f in fs:
            if f.endswith('.rs') and f not in ('sys.rs', 'unix_calls.rs'):
                files.append(os.path.join(root, f))
    out = {}
    for p in files:
        s = read(p)
        # drop #[cfg(test)] modules at the end of a file
        m = re.search(r'\n#\[cfg\(test\)\]\s*\nmod \w+', s)
        if m:
            s = s[:m.start()]
        out[os.path.relpath(p, REPO)] = s
    smoke = os.path.join(VM, 'test', 'smoke.c')
    out[os.path.relpath(smoke, REPO)] = read(smoke)
    return out


def callers(exports, sources):
    res = {}
    for name in exports:
        pat = re.compile(r'(?:\b%s\s*\(|b"%s\\0"|c"%s")' % (re.escape(name), re.escape(name), re.escape(name)))
        hits = []
        for p, s in sources.items():
            for m in pat.finditer(s):
                line = s.count('\n', 0, m.start()) + 1
                hits.append('%s:%d' % (p, line))
        res[name] = hits
    return res


CLASSES = {'ASYNC_RING', 'SYNC_BYPASS', 'SYNC_FENCED', 'SHM_NOCOPY', 'WINDOW_PRESENT', 'PROXY_LOCAL', 'UNSUPPORTED'}
OWNS = {'NONE', 'PLUS1', 'AUTORELEASED', 'BORROWED', 'MIXED'}


def split_classes():
    s = read(os.path.join(HERE, 'split_classes.h'))
    rows = {}
    for m in re.finditer(r'^\s*SB_SEL\(\s*(\d+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)', s, re.M):
        rows[int(m.group(1))] = dict(name=m.group(2), cls=m.group(3), own=m.group(4), impl=m.group(5))
    return rows


def main():
    defs = defines()
    table = unix_table(defs)
    ex = pe_exports(defs)
    src = production_rust()
    who = callers(ex, src)
    by_sel = {}
    for name, sels in ex.items():
        for s_ in sels:
            by_sel.setdefault(s_, []).append(name)
    rows = []
    for sel in sorted(table):
        if table[sel] is None:
            continue
        exps = sorted(by_sel.get(sel, []))
        hits = sorted(set(h for e in exps for h in who[e]))
        rows.append((sel, table[sel], exps, hits))
    if '--tsv' in sys.argv:
        with open(sys.argv[sys.argv.index('--tsv') + 1], 'w') as f:
            f.write('sel\tunix\tpe_exports\tcalled\tfirst_callers\n')
            for sel, u, exps, hits in rows:
                f.write('%d\t%s\t%s\t%s\t%s\n' % (sel, u, ','.join(exps) or '-', 'yes' if hits else 'no', ' '.join(hits[:4])))
    called = [r for r in rows if r[3]]
    print('unix entries: %d (slots 0..%d); PE exports mapped: %d; selectors with production callers: %d'
          % (len(rows), max(table), len(ex), len(called)))
    if '--check' not in sys.argv:
        for sel, u, exps, hits in rows:
            print('%3d %-48s %-3s %s' % (sel, u, 'yes' if hits else 'no', ','.join(exps)))
        return 0
    cls = split_classes()
    bad = []
    for sel, u, exps, hits in rows:
        r = cls.get(sel)
        if r is None:
            bad.append('sel %d %s: no SB_SEL row' % (sel, u))
            continue
        if r['name'] != u.lstrip('_').replace('thunk_', ''):
            bad.append('sel %d: SB_SEL name %s != unix %s' % (sel, r['name'], u))
        if r['cls'] not in CLASSES:
            bad.append('sel %d: class %s' % (sel, r['cls']))
        if r['own'] not in OWNS:
            bad.append('sel %d: ownership %s' % (sel, r['own']))
        if hits and r['impl'] not in ('IMPL', 'REFUSE'):
            bad.append('sel %d %s: production caller %s but split status %s' % (sel, u, hits[0], r['impl']))
    # P1-4: an implemented selector whose unix function stores an object in
    # a ret field must declare how that object is owned
    unix_src = ''.join(read(os.path.join(SRC, 'unix', f)) for f in sorted(os.listdir(os.path.join(SRC, 'unix')))
                       if f.endswith(('.c', '.m')))
    for sel, u, exps, hits in rows:
        r = cls.get(sel)
        if not r or r['impl'] != 'IMPL' or r['cls'] == 'PROXY_LOCAL':
            continue
        m = re.search(r'\n%s\(void \*\w+\) \{(.*?)\n\}' % re.escape(u), unix_src, re.S)
        if not m:
            continue
        body = m.group(1)
        obj = re.search(r'->(?:\w+\.)?(?:ret|ret_\w+|texture|encoder)\s*=\s*\(obj_handle_t\)', body) or \
            re.search(r'->(?:\w+\.)?(?:ret|ret_\w+|texture|encoder)\s*=\s*\(uint64_t\)\s*\[[^;]*\b(?:new\w*|retain|alloc)\b', body)
        if obj and r['own'] == 'NONE':
            bad.append('sel %d %s: unix side returns an object but ownership is NONE' % (sel, u))
    for sel in cls:
        if sel not in table or table[sel] is None:
            bad.append('sel %d: SB_SEL row for an empty unix slot' % sel)
    for b in bad:
        print('CHECK FAIL', b)
    print('split_classes.h: %d rows, %d production-called, %d failures' % (len(cls), len(called), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
