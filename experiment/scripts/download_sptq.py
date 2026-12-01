# -*- coding: utf-8 -*-
"""Download S_PTQ train2017 images (coco_url) to <DATA_ROOT>\\train2017 (not committed). Records sha256 per file."""
import concurrent.futures as cf, hashlib, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DST = r"<DATA_ROOT>\train2017"
LST = os.path.join(HERE, "..", "splits", "s_ptq_urls.tsv")


def get(row):
    iid, fn, url = row
    p = os.path.join(DST, fn)
    for _ in range(4):
        try:
            if not os.path.exists(p) or os.path.getsize(p) < 1000:
                req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"})
                data = urllib.request.urlopen(req, timeout=60).read()
                open(p, "wb").write(data)
            return iid, fn, hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.getsize(p)
        except Exception as e:
            err = e
    return iid, fn, "ERROR:" + repr(err), 0


def main():
    os.makedirs(DST, exist_ok=True)
    rows = [l.rstrip("\n").split("\t") for l in open(LST)]
    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(get, rows))
    with open(os.path.join(HERE, "..", "splits", "s_ptq_sha256.tsv"), "w") as f:
        for r in sorted(res):
            f.write("%s\t%s\t%s\t%d\n" % r)
    bad = [r for r in res if r[2].startswith("ERROR")]
    print("downloaded", len(res) - len(bad), "errors", len(bad), "bytes", sum(r[3] for r in res))


if __name__ == "__main__":
    sys.exit(main())
