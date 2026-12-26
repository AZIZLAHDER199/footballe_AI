"""Durable detector results. Replay lightweight downstream state in order on restart."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def digest(path):
    with open(path, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class DetectionCache:
    def __init__(self, directory, video, config, step):
        directory = Path(directory)
        directory.mkdir(exist_ok=True, parents=True)
        identity = dict(version=1, video=digest(video), weights=digest(config["file"]),
                        model=config, step=step)
        self.key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.db = sqlite3.connect(directory / "detections.sqlite3")
        self.db.execute("""CREATE TABLE IF NOT EXISTS samples (
            run TEXT, frame INTEGER, results TEXT, seconds REAL, PRIMARY KEY(run,frame))""")
        self.hits = 0
        self.saved_seconds = 0.

    def get(self, index, frame, predict):
        row = self.db.execute("SELECT results,seconds FROM samples WHERE run=? AND frame=?",
                              (self.key, index)).fetchone()
        if row:
            self.hits += 1
            self.saved_seconds += row[1]
            return json.loads(row[0])
        start = time.perf_counter()
        result = predict(frame)
        elapsed = time.perf_counter() - start
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO samples VALUES(?,?,?,?)",
                            (self.key, index, json.dumps(result), elapsed))
        return result

    def close(self):
        self.db.close()
