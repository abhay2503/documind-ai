"""
Temporary per-job cache in the existing S3 bucket, under  cache/{job_id}/

    cache/{job_id}/chunks.json             the chunk texts (Docling + chunking result)
    cache/{job_id}/map/r{round}_{n}.json   the notes of one map call, with a hash of the text it read

Why: if a job is picked up again (stuck-job takeover, redelivery after a crash), the stages that already
finished are not repeated. Nothing here is required for correctness:
    - every read/write problem is logged and ignored (the job just does the work again),
    - a cached map result is used ONLY if the hash of its input text matches,
    - nothing is deleted when a job fails (so the next try can reuse it),
    - cleanup() runs after the job is saved as completed; an S3 lifecycle rule (7 days, see deploy.sh)
      removes whatever is left over from abandoned jobs.
Final summaries (PostgreSQL) and the uploaded documents (documents/...) are never touched here.
"""

import hashlib
import json

from botocore.exceptions import BotoCoreError, ClientError

PREFIX = "cache"
DELETE_BATCH = 1000   # S3 delete_objects accepts at most 1000 keys per request


def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JobCache:
    def __init__(self, s3, bucket, job_id):
        self.s3, self.bucket, self.job_id = s3, bucket, job_id
        self.prefix = f"{PREFIX}/{job_id}/"

    # ---- low level (never raises) -----------------------------------
    def _read(self, key):
        try:
            body = self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
            return json.loads(body)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in ("NoSuchKey", "404"):
                print(f"cache: could not read {key} ({type(error).__name__})")
        except (BotoCoreError, ValueError) as error:   # includes a broken JSON file
            print(f"cache: could not read {key} ({type(error).__name__})")
        return None

    def _write(self, key, data):
        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=json.dumps(data).encode("utf-8"),
                               ContentType="application/json")
            return True
        except (ClientError, BotoCoreError) as error:
            print(f"cache: could not write {key} ({type(error).__name__})")
            return False

    # ---- extracted content ------------------------------------------
    def get_chunks(self, version=None):
        """Cached chunks, or None. With a version: only chunks saved with that same version (for example the
        extraction mode), so chunks made by a different extractor are never reused."""
        data = self._read(self.prefix + "chunks.json")
        if version is not None and (not isinstance(data, dict) or data.get("version") != version):
            return None
        chunks = data.get("chunks") if isinstance(data, dict) else None
        return chunks if isinstance(chunks, list) and all(isinstance(c, str) for c in chunks) else None

    def put_chunks(self, chunks, version=None):
        body = {"chunks": list(chunks)}
        if version is not None:
            body["version"] = version
        self._write(self.prefix + "chunks.json", body)

    # ---- map notes (the note_cache used by mapreduce.summarize_large) ----
    def _note_key(self, round_number, number):
        return f"{self.prefix}map/r{round_number}_{number}.json"

    def get(self, round_number, number, text):
        data = self._read(self._note_key(round_number, number))
        if isinstance(data, dict) and data.get("input_sha256") == _hash(text) and isinstance(data.get("notes"), str):
            return data["notes"]
        return None

    def put(self, round_number, number, text, notes):
        self._write(self._note_key(round_number, number), {"input_sha256": _hash(text), "notes": notes})

    # ---- cleanup -----------------------------------------------------
    def cleanup(self):
        """Delete every cache object of this job. Safe to call twice, never raises.
        Returns True when nothing is left (or nothing was there)."""
        try:
            keys = self._list()
            for _ in range(2):                              # one retry for keys S3 failed to delete
                keys = self._delete(keys)
                if not keys:
                    break
            if keys:
                print(f"cache: {len(keys)} objects of {self.job_id} could not be deleted (the lifecycle rule will)")
            return not keys
        except Exception as error:   # cleanup must never turn a finished job into a failed one
            print(f"cache: cleanup of {self.job_id} failed ({type(error).__name__}); the lifecycle rule will remove it")
            return False

    def _list(self):
        keys, token = [], None
        while True:
            args = {"Bucket": self.bucket, "Prefix": self.prefix}
            if token:
                args["ContinuationToken"] = token
            page = self.s3.list_objects_v2(**args)
            keys += [item["Key"] for item in page.get("Contents", [])]
            if not page.get("IsTruncated"):
                return keys
            token = page.get("NextContinuationToken")

    def _delete(self, keys):
        """Delete keys in batches. Returns the keys that could NOT be deleted."""
        left = []
        for start in range(0, len(keys), DELETE_BATCH):
            batch = keys[start:start + DELETE_BATCH]
            try:
                response = self.s3.delete_objects(Bucket=self.bucket,
                                                  Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True})
                left += [e["Key"] for e in response.get("Errors", []) if "Key" in e]
            except (ClientError, BotoCoreError):
                left += batch
        return left
