#!/usr/bin/env python3
"""kaliplar.txt + egitim_temel.txt -> egitim.txt ve dev_secim_v4.txt"""
import collections, itertools, os, random, re, sys

TEMEL = 'egitim_temel.txt'
YASAK = ('altin_test_v2.txt', 'dev_secim_v3.txt', 'dev_secim.txt', 'debug_set.txt')

def split(s):
    for a, b in (("İ", "i"), ("’", "'"), ("‘", "'")):
        s = s.replace(a, b)
    return [t.lower() for t in re.findall(r"[A-Za-z0-9'\u0080-\U0010ffff]+|[!-/:-@\[-`{-~]", s)]

def key(q):
    return ' '.join(w for w in split(q) if not (len(w) == 1 and not w.isalnum()))

def rd(p):
    with open(p, encoding='utf-8') as f:
        return [l for l in f.read().split('\n') if l.startswith('user:') and ' ai:' in l]

def qa(l):
    i = l.index(' ai:')
    return l[6:i], l[i + 5:]

def end(t):
    if t[-1] in '.?!':
        return t
    return t + ('?' if t.split()[0] in "what where how can do does is are may could who".split() else '.')

def bloklar(yol):
    out = []
    for no, l in enumerate(open(yol, encoding='utf-8'), 1):
        l = l.rstrip('\n').strip()
        if not l or l.startswith('#'):
            continue
        if l.startswith('['):
            out.append((l[1:-1], []))
        elif out:
            out[-1][1].append((no, l))
        else:
            sys.exit(f'{yol}:{no}: once [grup] gerekli')
    return out

def degerler(metin):
    return ['' if v.strip() == '-' else v.strip() for v in metin.split(';')]

def atamalar(loops):
    for secim in itertools.product(*[v for _, v in loops]):
        env = {}
        for x in secim:
            env.update(x)
        yield env

def main():
    temel = rd(TEMEL)
    yasak = {key(qa(l)[0]) for f in YASAK for l in rd(f)}
    seen = {key(qa(l)[0]) for l in temel} | yasak
    fam = collections.defaultdict(list)
    zor = collections.defaultdict(list)   # '~' kaliplari: yalniz dev
    acilis, kota, fallback = {}, {}, None
    carpan = 1.0   # tum egitim kotalarini birlikte buyutur

    for grup, satirlar in bloklar('kaliplar.txt'):
        if grup == 'ayar':
            for no, l in satirlar:
                p = l.split()
                if p[0] == 'tohum':
                    random.seed(int(p[1]))
                elif p[0] == 'carpan':
                    carpan = float(p[1])
                elif p[0] == 'kota':
                    kota[p[1]] = (int(p[2]), int(p[3]))
                elif p[0] == 'acilis':
                    ad, v = l[7:].split('=')
                    acilis[ad.strip()] = ['' if x == '-' else x + ', ' for x in v.strip().split('/')]
                else:
                    sys.exit(f'kaliplar.txt:{no}: bilinmeyen ayar')
            continue
        if grup == 'fallback':
            fallback = dict(l.split(' ', 1) for _, l in satirlar)
            continue

        dis, ic, kalip, sec, noktalama, gruplar = [], [], [], 'tum', None, []
        ayri = []
        for no, l in satirlar:
            tur, _, rest = l.partition(' ')
            if tur in ('degisken', 'ic'):
                ad, v = rest.split(' = ', 1)
                adlar = ad.split('|')
                liste = [dict(zip(adlar, x.split('|') if len(adlar) > 1 else [x])) for x in degerler(v)]
                if tur == 'degisken':
                    dis.append((ad, liste))
                else:
                    ic = [(ad, liste)]
            elif tur == 'cift':
                ad, v = rest.split(' = ', 1)
                a, b = ad.split(',')
                dis.append((ad, [{a: x, b: y} for x, y in itertools.permutations(degerler(v), 2)]))
            elif tur == 'haric':
                x, y = rest.split('|')
                ad, liste = dis[-1]
                dis[-1] = (ad, [e for e in liste if list(e.values()) != [x, y]])
            elif tur == 'acilis_sec':
                sec = rest
            elif tur == 'noktalama':
                noktalama = rest
            elif tur == 'temelden':
                for satir in temel:
                    q, a = qa(satir)
                    if a != rest:
                        fam[grup].extend((o + q, a) for o in acilis['tum'][1:])
            elif tur == '-':
                kalip.append(rest)
            elif tur == '~':
                ayri.append(rest)
            elif tur == '>':
                gruplar.append((ic, kalip, rest, sec, ayri))
                kalip, ayri = [], []
            else:
                sys.exit(f'kaliplar.txt:{no}: anlasilmadi: {l}')
        # once dis donguler; her turda bloktaki kalip gruplari sirayla
        for env in (atamalar(dis) if gruplar else []):
            for ic_, kaliplar, cvp, sec_, ayri_ in gruplar:
                for env2 in atamalar(ic_):
                    e = {**env, **env2}
                    zor[grup].extend((end(t).format(**e), cvp.format(**e)) for t in ayri_)
                    for t in kaliplar:
                        if noktalama == 'selam':
                            q = t.format(**e)
                            q += '?' if q.startswith(('how', 'are')) else '!'
                        else:
                            q = end(t).format(**e)
                        a = cvp.format(**e)
                        fam[grup].extend((o + q, a) for o in acilis[sec_])
    havuz = fallback['havuz'].split()
    boy = [int(x) for x in fallback['uzunluk'].split()]
    cevap = next(v for k, v in fallback.items() if k == '>')
    for _ in range(int(fallback['adet'])):
        fam['fallback'].append((' '.join(random.sample(havuz, random.choice(boy))) + '.', cevap))

    train, dev = [], []
    # once zor dev satirlari ayrilir, egitime girmez
    ayrilan = {}
    for f, adaylar in zor.items():
        random.shuffle(adaylar)
        got = []
        for q, a in adaylar:
            k = key(q)
            if k not in seen and len(got) < 8:
                seen.add(k)
                got.append(f'user: {q} ai: {a}')
        # ayrilanlarin disinda kalan zor cumleler de egitime girmez
        seen |= {key(q) for q, _ in adaylar}
        ayrilan[f] = got
    for f, adaylar in fam.items():
        if f not in kota:
            sys.exit(f'[ayar] altinda "kota {f} ..." satiri yok')
        n, nd = kota[f]
        n = round(n * carpan)
        random.shuffle(adaylar)
        got = []
        for q, a in adaylar:
            k = key(q)
            if k in seen:
                continue
            seen.add(k)
            got.append(f'user: {q} ai: {a}')
            if len(got) >= n + nd:
                break
        if len(got) < n + nd:
            print(f'UYARI: {f} icin {n + nd} satir istendi, {len(got)} uretilebildi')
        dev.append((f, ayrilan.get(f, []) + got[:nd]))
        train += got[nd:]
    # istege bagli: elle yazilan cumleler (her satir 'user: ... ai: ...')
    if os.path.exists('ek_cumleler.txt'):
        ayrik = {key(qa(l)[0]) for _, ls in dev for l in ls}
        alinan = 0
        for l in rd('ek_cumleler.txt'):
            k = key(qa(l)[0])
            if k not in seen and k not in ayrik:
                seen.add(k)
                train.append(l)
                alinan += 1
        print(f'ek_cumleler.txt: {alinan} satir eklendi')
    # sohbet programi noktalamasiz cumlenin sonuna '.' ya da '?' ekler;
    # egitimdeki her soru icin o bicim de uretilir (main_gpt closeSentence ile ayni kural)
    def sohbet_bicimi(q):
        w = split(q.rstrip('.?!'))
        i = len(w) - 1
        while i > 0 and w[i - 1] not in ('.', '?', '!'):
            i -= 1
        sorular = ('what', 'where', 'when', 'how', 'who', 'why', 'can', 'do', 'does', 'did', 'is', 'am', 'are')
        return q.rstrip('.?!') + ('?' if w and w[i] in sorular else '.')
    mevcut = {qa(l)[0] for l in temel + train}
    ek = []
    for l in temel + train:
        q, a = qa(l)
        v_ = sohbet_bicimi(q)
        if v_ not in mevcut:
            mevcut.add(v_)
            ek.append(f'user: {v_} ai: {a}')
    print(f'sohbet noktalamasi icin eklenen: {len(ek)}')
    train += ek
    random.shuffle(train)

    with open(TEMEL, encoding='utf-8') as f:
        bas = f.read().rstrip('\n')
    with open('egitim.txt', 'w', encoding='utf-8') as f:
        f.write(bas + '\n# genisletme\n' + '\n'.join(train) + '\n')
    with open('dev_secim_v4.txt', 'w', encoding='utf-8') as f:
        for i, (ad, ls) in enumerate(dev):
            f.write(f'# {chr(65 + i)} {ad}\n' + '\n'.join(ls) + '\n')

    tum, d = rd('egitim.txt'), rd('dev_secim_v4.txt')
    egitim_k = {key(qa(l)[0]) for l in tum}
    hata = {
        'dev-egitim cakismasi': sum(key(qa(l)[0]) in egitim_k for l in d),
        'yeni satirda test sizintisi': sum(key(qa(l)[0]) in yasak for l in tum[len(temel):]),
        'cok uzun satir': sum(len(split(l)) > 62 for l in tum),
    }
    sozluk = {w for l in tum for w in split(l)}
    hata['dev sozluk disi'] = sum(bool(set(split(l)) - sozluk) for l in d)
    print(f'egitim {len(tum)} | dev {len(d)} | sozluk {len(sozluk)}')
    for ad, n in hata.items():
        print(f'{ad}: {n}')
    if any(hata.values()):
        sys.exit('KONTROL BASARISIZ')

if __name__ == '__main__':
    try:
        main()
    except KeyError as e:
        sys.exit(f'HATA: kaliplar.txt icinde {e} adli degisken ya da ayar tanimli degil')
    except (ValueError, IndexError) as e:
        sys.exit(f'HATA: kaliplar.txt bicim hatasi: {e}')
