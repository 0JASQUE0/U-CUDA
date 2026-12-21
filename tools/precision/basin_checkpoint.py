"""Atomic, numeric-only recovery of completed sections of a basin grid."""
import hashlib
import json
import os
import time
import gmpy2 as g


class BasinCheckpoint:
    def __init__(self, pb):
        self.pb = pb
        digest = hashlib.sha256(b"basins-v1\0")
        for name in ("job.txt", "body.cpp", "adaptive_source.cpp"):
            path = pb.folder/name
            if path.is_file():
                digest.update(name.encode()+hashlib.sha256(path.read_bytes()).digest())
        self.root = pb.folder.parent/"checkpoints"/digest.hexdigest()
        self.marker = pb.folder/"checkpoint.txt"
        self.start = 0
        self.last = time.monotonic()
        self.stats = []
        self.saved = []

    def restore(self):
        pb = self.pb
        features = []
        while self.start < pb.count:
            pb._check()
            path = self.root/str(self.start)
            try:
                if path.stat().st_size > 8*1024*1024:
                    break
                data = path.read_bytes()
                if hashlib.sha256(data[32:]).digest()!=data[:32]:
                    break
                rows,stats = json.loads(data[32:])
                if not 1<=len(rows)<=min(pb.count-self.start,4096) or len(stats)>len(rows):
                    break
                block = [(g.mpfr(x),g.mpfr(y),int(flag)) for x,y,flag in rows]
                if not all(g.is_finite(x) and g.is_finite(y) and flag in (-1,0,1) for x,y,flag in block):
                    break
                if any(len(row)!=7 or not all(g.is_finite(g.mpfr(x)) for x in row) for row in stats):
                    break
            except (OSError,ValueError,TypeError,OverflowError):
                break
            if pb._stats:
                pb._stats.writerows(stats)
            features.extend(block)
            self.saved.append(path)
            self.start += len(block)
        if self.start:
            self.marker.write_text(str(self.start),encoding="ascii")
            pb._report(90*self.start/pb.count,"restored")
        return features

    def save(self, features):
        stop = len(features)
        if stop==self.start or (stop-self.start<4096 and stop<self.pb.count and time.monotonic()-self.last<5):
            return
        rows = [(str(x),str(y),flag) for x,y,flag in features[self.start:]]
        data = json.dumps([rows,self.stats],separators=(",",":")).encode()
        self.root.mkdir(parents=True,exist_ok=True)
        path = self.root/str(self.start)
        tmp = self.pb.folder/"batch.tmp"
        with tmp.open("wb") as stream:
            stream.write(hashlib.sha256(data).digest()+data)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
        self.marker.write_text(str(stop),encoding="ascii")
        self.saved.append(path)
        self.stats.clear()
        self.start = stop
        self.last = time.monotonic()

    def finish(self):
        # Remove only the numeric chunks consumed by this successful job.
        for path in [*self.saved,self.marker]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            self.root.rmdir()
        except OSError:
            pass
